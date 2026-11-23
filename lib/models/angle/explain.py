"""Grad-CAM and Shap-CAM."""

import time

import numpy as np
import torch
import torch.nn.functional as F

from ...common.shapcam import (
    normalize_signed,
    occupied_players,
    budgeted_permutations,
    shapley_permutation_sampling,
    spearman,
)
from . import config as cfg


def gradcam_batch(model, x, stats):
    model.zero_grad(set_to_none=True)
    activation = {}

    def hook_fn(_m, _i, output):
        activation["value"] = output
        output.retain_grad()

    hook = model.refine.register_forward_hook(hook_fn)
    try:
        with torch.enable_grad():
            out = model(x)
            out["theta"].sum().backward()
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
            occ = x[:, 1]
            cam = (cam * occ).detach().float()
            theta = out["theta"].detach().float()
    finally:
        hook.remove()
        model.zero_grad(set_to_none=True)

    def norm(v):
        flat = v.flatten(1)
        vmax = flat.amax(dim=1, keepdim=True).clamp_min(1e-12)
        return (flat / vmax).reshape_as(v)

    cam = norm(cam)
    energy = (
        (x[:, 0].float() * float(stats["energy_std"]) + float(stats["energy_mean"]))
        * x[:, 1].float()
    ).clamp_min(0.0)
    e_rel = energy / energy.flatten(1).amax(dim=1).clamp_min(1e-12).view(-1, 1, 1, 1)
    if cfg.GRADCAM_ENERGY_WEIGHT_MODE == "sqrt":
        e_rel = torch.sqrt(e_rel)
    elif cfg.GRADCAM_ENERGY_WEIGHT_MODE != "linear":
        raise ValueError(f"Unknown GRADCAM_ENERGY_WEIGHT_MODE: {cfg.GRADCAM_ENERGY_WEIGHT_MODE}")
    cam_energy = norm(cam * e_rel)
    return (cam.cpu().numpy(), cam_energy.cpu().numpy(), theta.cpu().numpy())


def _angle_head_on_players(model, h, theta_v, valid, ctx):
    score = (h @ model.weight_head.weight.view(-1) + model.weight_head.bias).masked_fill(
        ~valid, -1000000000.0
    )
    w = torch.softmax(score, dim=1)
    theta_geo = model.prior_theta(w, theta_v)
    validf = valid.float()
    n_occ = validf.sum(dim=1).clamp_min(1.0)
    pooled = torch.cat(
        ((h * validf[..., None]).sum(dim=1) / n_occ[:, None], (h * w[..., None]).sum(dim=1)), dim=1
    )
    geo_feat = ((theta_geo - model.theta_v_mean) / model.theta_v_std)[:, None]
    delta = model.residual(torch.cat((ctx, pooled, geo_feat), dim=1))[:, 0]
    return theta_geo + model.residual_scale * delta


@torch.no_grad()
def shapcam_batch(model, x, stats, generator):
    captured = {}
    hooks = [
        model.refine.register_forward_hook(lambda _m, _i, o: captured.__setitem__("h", o)),
        model.context.register_forward_hook(lambda _m, _i, o: captured.__setitem__("ctx", o)),
    ]
    try:
        out = model(x)
    finally:
        for hook in hooks:
            hook.remove()
    h = captured["h"].float()
    ctx = captured["ctx"].float()
    bsz, ch = h.shape[:2]
    hf = h.flatten(2)
    vox, valid, n_players = occupied_players(x[:, 1].flatten(1) > 0.5)
    n_max = vox.shape[1]
    h_players = hf.gather(2, vox[:, None, :].expand(bsz, ch, n_max)).transpose(1, 2).contiguous()
    baseline = hf.mean(dim=2)
    theta_v = (
        x[:, model.geo_offset].flatten(1).float().gather(1, vox) * model.theta_v_std
        + model.theta_v_mean
    )

    def value_fn(b, coalition):
        hs = torch.where(coalition[..., None], h_players[b], baseline[b][:, None, :])
        return _angle_head_on_players(model, hs, theta_v[b], valid[b], ctx[b])

    grand = value_fn(torch.arange(bsz, device=x.device), valid)
    dev = float((grand - out["theta"].float()).abs().max())
    if not dev < 1e-05:
        raise RuntimeError(
            f"Shap-CAM player head does not reproduce the dense forward (max deviation {dev:.3e} rad)."
        )
    n_orders = budgeted_permutations(
        n_players, cfg.SHAPCAM_N_PERMUTATIONS, cfg.SHAPCAM_EVAL_BUDGET
    )
    phi, f_empty, f_full, rel_mc_err = shapley_permutation_sampling(
        value_fn, n_players, n_orders, generator, cfg.SHAPCAM_EVAL_CHUNK
    )
    efficiency_dev = float((phi.sum(dim=1) - (f_full - f_empty)).abs().max())
    phi_grid = torch.zeros((bsz, hf.shape[2]), dtype=torch.float64, device=x.device)
    phi_grid.scatter_(1, vox, phi)
    phi_grid = phi_grid.view(bsz, *h.shape[2:])
    energy = (
        (x[:, 0].double() * float(stats["energy_std"]) + float(stats["energy_mean"]))
        * x[:, 1].double()
    ).clamp_min(0.0)
    e_rel = energy / energy.flatten(1).amax(dim=1).clamp_min(1e-12).view(-1, 1, 1, 1)
    if cfg.GRADCAM_ENERGY_WEIGHT_MODE == "sqrt":
        e_rel = torch.sqrt(e_rel)
    to_np = lambda t: t.float().cpu().numpy()
    return dict(
        shap=to_np(normalize_signed(phi_grid)),
        shap_energy=to_np(normalize_signed(phi_grid * e_rel)),
        phi=phi_grid.cpu().numpy(),
        theta=to_np(f_full),
        theta_empty=to_np(f_empty),
        rel_mc_err=to_np(rel_mc_err),
        efficiency_dev=efficiency_dev,
        n_orders=n_orders,
    )


def collect_detector_saliency(model, all_batches, table, store, device, stats):
    model.eval()
    n_hits = table.energy.shape[0]
    out = {
        name: np.full(n_hits, np.nan, dtype=np.float32)
        for name in ("cam", "cam_energy", "shap", "shap_energy", "angle_pred", "angle_true")
    }
    theta_pred_event = np.full(table.n_events(), np.nan)
    theta_empty_event = np.full(table.n_events(), np.nan)
    rel_err_event = np.full(table.n_events(), np.nan)
    vox_cam, vox_shap, vox_phi, vox_e = ([], [], [], [])
    efficiency_dev = 0.0
    orders_used = []
    generator = torch.Generator(device=device)
    generator.manual_seed(cfg.SEED)
    g3 = store.grid_size**3
    n_done = 0
    t_start = time.time()
    for bi, batch in enumerate(all_batches):
        x = batch["x"].to(device, non_blocking=True)
        cam, cam_e, theta = gradcam_batch(model, x, stats)
        shap = shapcam_batch(model, x, stats, generator)
        ids = batch["ids"]
        theta_pred_event[ids] = theta
        theta_empty_event[ids] = shap["theta_empty"]
        rel_err_event[ids] = shap["rel_mc_err"]
        efficiency_dev = max(efficiency_dev, shap["efficiency_dev"])
        orders_used.append(shap["n_orders"])
        h0 = table.start_idx[ids[0]]
        h1 = table.end_idx[ids[-1]]
        local = table.hit_particle[h0:h1] - ids[0]
        vox = store.hit_voxel[h0:h1]
        out["cam"][h0:h1] = cam.reshape(len(ids), g3)[local, vox]
        out["cam_energy"][h0:h1] = cam_e.reshape(len(ids), g3)[local, vox]
        out["shap"][h0:h1] = shap["shap"].reshape(len(ids), g3)[local, vox]
        out["shap_energy"][h0:h1] = shap["shap_energy"].reshape(len(ids), g3)[local, vox]
        out["angle_pred"][h0:h1] = theta[local]
        out["angle_true"][h0:h1] = table.theta[ids][local]
        rows, owner = store.rows(ids)
        occupied = (owner, store.voxel_idx[rows])
        vox_cam.append(cam.reshape(len(ids), g3)[occupied])
        vox_shap.append(shap["shap"].reshape(len(ids), g3)[occupied])
        vox_phi.append(shap["phi"].reshape(len(ids), g3)[occupied])
        vox_e.append(store.channels["energy"][rows, 0])
        n_done += len(ids)
        if bi == 0 or bi == len(all_batches) - 1 or bi % 100 == 0:
            print(
                f"Detector saliency progress (Grad-CAM + Shap-CAM): {n_done:,}/{table.n_events():,} events ({time.time() - t_start:.0f}s)"
            )
    vox_cam = np.concatenate(vox_cam)
    vox_shap = np.concatenate(vox_shap)
    vox_phi = np.concatenate(vox_phi)
    vox_e = np.concatenate(vox_e)
    shift = (theta_pred_event - theta_empty_event) * cfg.MRAD
    diagnostics = dict(
        n_permutations=int(cfg.SHAPCAM_N_PERMUTATIONS),
        eval_budget=cfg.SHAPCAM_EVAL_BUDGET,
        n_permutations_used=dict(min=int(min(orders_used)), mean=float(np.mean(orders_used))),
        layer="refine",
        baseline="feature_map_mean",
        target="predicted_theta",
        efficiency_max_dev_mrad=float(efficiency_dev * cfg.MRAD),
        mean_abs_prediction_minus_baseline_mrad=float(np.nanmean(np.abs(shift))),
        median_rel_mc_err=float(np.nanmedian(rel_err_event)),
        q90_rel_mc_err=float(np.nanquantile(rel_err_event, 0.9)),
        negative_share_of_abs_phi=float(
            np.abs(vox_phi[vox_phi < 0]).sum() / max(np.abs(vox_phi).sum(), 1e-30)
        ),
        negative_voxel_fraction=float((vox_phi < 0).mean()),
        spearman_abs_shapcam_vs_voxel_energy=spearman(np.abs(vox_shap), vox_e),
        spearman_gradcam_vs_voxel_energy=spearman(vox_cam, vox_e),
        spearman_abs_shapcam_vs_gradcam=spearman(np.abs(vox_shap), vox_cam),
    )
    print(
        f"Shap-CAM: {np.mean(orders_used):.0f} orders/event (at most {cfg.SHAPCAM_N_PERMUTATIONS}, budget {cfg.SHAPCAM_EVAL_BUDGET} evaluations/event), efficiency max|sum phi - (θ - θ_baseline)| = {diagnostics['efficiency_max_dev_mrad']:.2e} mrad, mean |θ - θ_baseline| = {diagnostics['mean_abs_prediction_minus_baseline_mrad']:.3f} mrad"
    )
    print(
        f"Shap-CAM Monte-Carlo error (split-half, relative to |phi|): median {diagnostics['median_rel_mc_err']:.3f}, 90% {diagnostics['q90_rel_mc_err']:.3f}"
    )
    print(
        f"Shap-CAM sign: {100 * diagnostics['negative_voxel_fraction']:.1f}% of the occupied voxels push θ DOWN, carrying {100 * diagnostics['negative_share_of_abs_phi']:.1f}% of sum |phi|"
    )
    print(
        f"Rank correlation with voxel energy: |shapcam| {diagnostics['spearman_abs_shapcam_vs_voxel_energy']:+.3f}, gradcam {diagnostics['spearman_gradcam_vs_voxel_energy']:+.3f}; |shapcam| vs gradcam {diagnostics['spearman_abs_shapcam_vs_gradcam']:+.3f}"
    )
    return (out, theta_pred_event, diagnostics)
