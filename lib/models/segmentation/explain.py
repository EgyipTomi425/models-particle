"""Grad-CAM and Shap-CAM."""

import numpy as np
import torch
import torch.nn.functional as F

from ...common.shapcam import normalize_signed, spearman
from . import config as cfg


@torch.no_grad()
def _shapcam_fraction_exact(model, act, energy, occ, query_delta=None):
    """Exact Shapley values over the voxels of the refine features: every voxel's logit
    depends only on its own features (model.voxel_head, the particle queries fixed per event),
    so the energy-weighted target is additive over the voxels."""
    act = act.float()
    baseline = act.mean(dim=(2, 3, 4), keepdim=True)
    qd = None if query_delta is None else query_delta.float()
    p = torch.sigmoid(model.voxel_head(act, qd))
    p0 = torch.sigmoid(model.voxel_head(baseline, qd))
    if cfg.GRADCAM_TARGET == "split_decisiveness":
        s = (p - 0.5).abs()
        s0 = (p0 - 0.5).abs()
    elif cfg.GRADCAM_TARGET == "mean_fraction":
        s = p
        s0 = p0
    else:
        raise ValueError(f"Unknown GRADCAM_TARGET: {cfg.GRADCAM_TARGET}")
    w = energy.float().clamp_min(0.0) * occ.float()
    w_sum = w.flatten(1).sum(dim=1)
    denom = w_sum.clamp_min(1e-08)
    phi = (w * (s - s0))[:, 0] / denom.view(-1, 1, 1, 1)
    s_full = (w * s).flatten(1).sum(dim=1) / denom
    s_empty = s0.flatten(1)[:, 0] * w_sum / denom
    energy3 = energy[:, 0].float().clamp_min(0.0)
    e_rel = energy3 / energy3.flatten(1).amax(dim=1).clamp_min(1e-12).view(-1, 1, 1, 1)
    if cfg.GRADCAM_ENERGY_WEIGHT_MODE == "sqrt":
        e_rel = torch.sqrt(e_rel)
    to_np = lambda t: t.cpu().numpy().astype(np.float32, copy=False)
    return dict(
        shap=to_np(normalize_signed(phi)),
        shap_energy=to_np(normalize_signed(phi * e_rel)),
        phi=to_np(phi),
        s_full=to_np(s_full),
        s_empty=to_np(s_empty),
    )


def gradcam_batch(model, x, energy, occ):
    model.zero_grad(set_to_none=True)
    activation = {}

    def hook_fn(_module, _inputs, output):
        activation["value"] = output
        output.retain_grad()

    hooks = [model.refine.register_forward_hook(hook_fn)]
    if model.query_head is not None:
        hooks.append(
            model.query_head.register_forward_hook(
                lambda _m, _i, out: activation.__setitem__("query_delta", out.detach())
            )
        )
    try:
        with torch.enable_grad():
            logits, _ = model(x)
            pred = torch.sigmoid(logits)
            w = energy.clamp_min(0.0) * occ
            denom = w.flatten(1).sum(dim=1).clamp_min(1e-08)
            if cfg.GRADCAM_TARGET == "split_decisiveness":
                signal = (pred - 0.5).abs()
            elif cfg.GRADCAM_TARGET == "mean_fraction":
                signal = pred
            else:
                raise ValueError(f"Unknown GRADCAM_TARGET: {cfg.GRADCAM_TARGET}")
            scalar = (w * signal).flatten(1).sum(dim=1) / denom
            scalar.sum().backward()
            act = activation["value"]
            grad = act.grad
            if cfg.GRADCAM_MODE == "classic_relu":
                alpha = grad.mean(dim=(2, 3, 4), keepdim=True)
                cam = F.relu((alpha * act).sum(dim=1))
            elif cfg.GRADCAM_MODE == "abs_alpha_act":
                alpha = grad.mean(dim=(2, 3, 4), keepdim=True)
                cam = (alpha * act).abs().sum(dim=1)
            elif cfg.GRADCAM_MODE == "abs_grad_act":
                cam = (grad * act).abs().sum(dim=1)
            else:
                raise ValueError(f"Unknown GRADCAM_MODE: {cfg.GRADCAM_MODE}")
            occ3 = occ[:, 0]
            energy3 = energy[:, 0].clamp_min(0.0)
            cam = cam * occ3
            cam = cam.detach()
            pred = pred.detach()[:, 0]
            shap = _shapcam_fraction_exact(
                model, act.detach(), energy, occ, activation.get("query_delta")
            )
    finally:
        for hook in hooks:
            hook.remove()
        model.zero_grad(set_to_none=True)

    def _normalize_per_event(volume):
        flat = volume.flatten(1)
        vmax = flat.amax(dim=1, keepdim=True).clamp_min(1e-12)
        return (flat / vmax).reshape_as(volume)

    cam = _normalize_per_event(cam)
    e_max = energy3.flatten(1).amax(dim=1, keepdim=True).clamp_min(1e-12).reshape(-1, 1, 1, 1)
    e_rel = energy3 / e_max
    if cfg.GRADCAM_ENERGY_WEIGHT_MODE == "sqrt":
        e_rel = torch.sqrt(e_rel)
    elif cfg.GRADCAM_ENERGY_WEIGHT_MODE != "linear":
        raise ValueError(f"Unknown GRADCAM_ENERGY_WEIGHT_MODE: {cfg.GRADCAM_ENERGY_WEIGHT_MODE}")
    cam_energy = _normalize_per_event(cam * e_rel)
    to_np = lambda t: t.cpu().numpy().astype(np.float32, copy=False)
    return (to_np(cam), to_np(cam_energy), to_np(pred), shap)


def collect_detector_saliency(
    model, table, voxels, event_ids, device, coord_grids, energy_mean, energy_std, batch_size=32
):
    model.eval()
    event_ids = np.asarray(event_ids, dtype=np.int64)
    n_hits = table.energy.shape[0]
    out = {
        name: np.full(n_hits, np.nan, dtype=np.float32)
        for name in (
            "cam",
            "cam_energy",
            "shap",
            "shap_energy",
            "voxel_fA_pred",
            "voxel_fA_true",
            "voxel_energy",
        )
    }
    n_swapped = 0
    n_done_events = 0
    vox_cam = []
    vox_shap = []
    vox_phi = []
    vox_e = []
    efficiency_dev = 0.0
    for start in range(0, len(event_ids), batch_size):
        ids_chunk = event_ids[start : start + batch_size]
        gpu_x, target_t, gpu_e, gpu_o, _ = voxels.batch(ids_chunk).dense(
            coord_grids, energy_mean, energy_std
        )
        cam_np, cam_e_np, pred_np, shap = gradcam_batch(model, gpu_x, gpu_e, gpu_o)
        efficiency_dev = max(
            efficiency_dev,
            float(
                np.abs(
                    shap["phi"].reshape(len(shap["phi"]), -1).sum(axis=1)
                    - (shap["s_full"] - shap["s_empty"])
                ).max()
            ),
        )
        target_np = target_t.cpu().numpy()[:, 0]
        occ_np = gpu_o.cpu().numpy()[:, 0]
        dense_e_np = gpu_e.cpu().numpy()[:, 0]
        for b in range(len(ids_chunk)):
            local_id = int(ids_chunk[b])
            sl = table.slice_for(local_id)
            if sl.start == sl.stop:
                continue
            ix = table.ix[sl]
            iy = table.iy[sl]
            iz = table.iz[sl]
            occupied = occ_np[b] > 0.5
            p_grid = pred_np[b]
            t_grid = target_np[b]
            e_grid = dense_e_np[b]
            p_occ = p_grid[occupied]
            t_occ = t_grid[occupied]
            w_occ = np.clip(e_grid[occupied], 0.0, None)
            denom = max(float(w_occ.sum()), 1e-08)
            err0 = float((w_occ * (p_occ - t_occ) ** 2).sum()) / denom
            err1 = float((w_occ * (1.0 - p_occ - t_occ) ** 2).sum()) / denom
            swapped = err1 < err0
            if swapped:
                p_grid = 1.0 - p_grid
                n_swapped += 1
            n_done_events += 1
            out["cam"][sl] = cam_np[b, ix, iy, iz]
            out["cam_energy"][sl] = cam_e_np[b, ix, iy, iz]
            out["shap"][sl] = shap["shap"][b, ix, iy, iz]
            out["shap_energy"][sl] = shap["shap_energy"][b, ix, iy, iz]
            vox_cam.append(cam_np[b][occupied])
            vox_shap.append(shap["shap"][b][occupied])
            vox_phi.append(shap["phi"][b][occupied])
            vox_e.append(e_grid[occupied])
            out["voxel_fA_pred"][sl] = p_grid[ix, iy, iz]
            out["voxel_fA_true"][sl] = t_grid[ix, iy, iz]
            out["voxel_energy"][sl] = e_grid[ix, iy, iz]
        del gpu_x, gpu_e, gpu_o, target_t, cam_np, cam_e_np, pred_np, shap
        done = min(start + batch_size, len(event_ids))
        if start == 0 or done == len(event_ids) or start % (batch_size * 100) == 0:
            print(f"Detector saliency progress: {done:,}/{len(event_ids):,} events")
    if n_done_events:
        print(
            f"A/B orientation aligned on {n_swapped:,}/{n_done_events:,} events ({n_swapped / n_done_events:.3f} swapped)"
        )
    vox_cam = np.concatenate(vox_cam)
    vox_shap = np.concatenate(vox_shap)
    vox_phi = np.concatenate(vox_phi)
    vox_e = np.concatenate(vox_e)
    diagnostics = dict(
        method="exact (additive game: per-voxel head behind refine, particle queries fixed per event)",
        layer="refine",
        baseline="feature_map_mean",
        target=cfg.GRADCAM_TARGET,
        efficiency_max_dev=float(efficiency_dev),
        negative_share_of_abs_phi=float(
            np.abs(vox_phi[vox_phi < 0]).sum() / max(np.abs(vox_phi).sum(), 1e-30)
        ),
        negative_voxel_fraction=float((vox_phi < 0).mean()),
        spearman_abs_shapcam_vs_voxel_energy=spearman(np.abs(vox_shap), vox_e),
        spearman_gradcam_vs_voxel_energy=spearman(vox_cam, vox_e),
        spearman_abs_shapcam_vs_gradcam=spearman(np.abs(vox_shap), vox_cam),
    )
    print(
        f"Shap-CAM (exact): efficiency max|sum phi - (S - S_baseline)| = {diagnostics['efficiency_max_dev']:.2e}; {100 * diagnostics['negative_voxel_fraction']:.1f}% of the occupied voxels are LESS decided than the baseline voxel, carrying {100 * diagnostics['negative_share_of_abs_phi']:.1f}% of sum |phi|"
    )
    print(
        f"Rank correlation with voxel energy: |shapcam| {diagnostics['spearman_abs_shapcam_vs_voxel_energy']:+.3f}, gradcam {diagnostics['spearman_gradcam_vs_voxel_energy']:+.3f}; |shapcam| vs gradcam {diagnostics['spearman_abs_shapcam_vs_gradcam']:+.3f}"
    )
    return (out, diagnostics)
