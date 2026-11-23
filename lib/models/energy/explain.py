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


def _resolve_gradcam_layer(model):
    module = model
    for part in cfg.GRADCAM_LAYER.split("."):
        module = getattr(module, part)
    return module


def gradcam_batch(model, x):
    model.zero_grad(set_to_none=True)
    activation = {}

    def hook_fn(_m, _i, output):
        activation["value"] = output
        output.retain_grad()

    hook = _resolve_gradcam_layer(model).register_forward_hook(hook_fn)
    try:
        with torch.enable_grad():
            out = model(x)
            out.sum().backward()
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
            energy = (x[:, 0].float() / float(cfg.ENERGY_INPUT_SCALE)).clamp_min(0.0)
            occ = (energy > 0).float()
            cam = (cam * occ).detach().float()
            pred = out.detach().float().view(-1)
    finally:
        hook.remove()
        model.zero_grad(set_to_none=True)

    def norm(v):
        flat = v.flatten(1)
        vmax = flat.amax(dim=1, keepdim=True).clamp_min(1e-12)
        return (flat / vmax).reshape_as(v)

    cam = norm(cam)
    e_rel = energy / energy.flatten(1).amax(dim=1).clamp_min(1e-12).view(-1, 1, 1, 1)
    if cfg.GRADCAM_ENERGY_WEIGHT_MODE == "sqrt":
        e_rel = torch.sqrt(e_rel)
    elif cfg.GRADCAM_ENERGY_WEIGHT_MODE != "linear":
        raise ValueError(f"Unknown GRADCAM_ENERGY_WEIGHT_MODE: {cfg.GRADCAM_ENERGY_WEIGHT_MODE}")
    cam_energy = norm(cam * e_rel)
    return (cam.cpu().numpy(), cam_energy.cpu().numpy(), pred.cpu().numpy())


@torch.no_grad()
def shapcam_batch(model, x, generator):
    """Shap-CAM on the first CNN block (cnn.l0) with k x k x k voxel blocks as players.

    A player's features are replaced by the feature-map mean when it is not in the
    coalition; every coalition runs only the rest of the network (from_first_block). The
    blocks bound the number of players, and so the cost; a block's phi is shared among its
    voxels in proportion to their energy, so the voxel values still add up to
    p - p_baseline. The coalitions run in the AMP precision the model is validated with;
    sum(phi) = f_full - f_empty holds exactly for any precision.
    """
    k = cfg.SHAPCAM_BLOCK
    amp_dtype = torch.bfloat16 if cfg.AMP_DTYPE == "bfloat16" else torch.float16
    use_amp = bool(cfg.USE_AMP and x.device.type == "cuda")

    def rest(features, energy_grid):
        with torch.autocast(device_type=x.device.type, dtype=amp_dtype, enabled=use_amp):
            return model.from_first_block(features, energy_grid).float().view(-1)

    energy_in = x[:, :1].float()
    act = model.first_block(x).float()
    pred = rest(act, energy_in)
    bsz = act.shape[0]
    g = act.shape[2]
    gb = g // k
    energy = (energy_in[:, 0] / float(cfg.ENERGY_INPUT_SCALE)).clamp_min(0.0)
    occ = energy > 0
    block_energy = F.avg_pool3d(energy[:, None], k)[:, 0] * k**3
    vox, valid, n_players = occupied_players(block_energy.flatten(1) > 0)
    baseline = act.mean(dim=(2, 3, 4), keepdim=True)

    def value_fn(b, coalition):
        t = b.numel()
        drop = (block_energy[b] > 0).flatten(1)
        rows = torch.arange(t, device=x.device)[:, None].expand_as(coalition)
        drop[rows[coalition], vox[b][coalition]] = False
        drop = drop.view(t, 1, gb, 1, gb, 1, gb, 1).expand(t, 1, gb, k, gb, k, gb, k)
        drop = drop.reshape(t, 1, g, g, g) & occ[b][:, None]
        return rest(torch.where(drop, baseline[b], act[b]), energy_in[b])

    grand = value_fn(torch.arange(bsz, device=x.device), valid)
    dev = float((grand - pred).abs().max())
    # the same forward in chunks of another size: bf16 kernels may differ in the last bits
    if not dev < 0.02:
        raise RuntimeError(
            f"Shap-CAM coalition forward does not reproduce the prediction (max deviation {dev:.3e} GeV)."
        )
    n_orders = budgeted_permutations(n_players, cfg.SHAPCAM_N_PERMUTATIONS, cfg.SHAPCAM_EVAL_BUDGET)
    phi, f_empty, f_full, rel_mc_err = shapley_permutation_sampling(
        value_fn, n_players, n_orders, generator, cfg.SHAPCAM_EVAL_CHUNK
    )
    efficiency_dev = float((phi.sum(dim=1) - (f_full - f_empty)).abs().max())
    phi_block = torch.zeros((bsz, gb**3), dtype=torch.float64, device=x.device)
    phi_block.scatter_(1, vox, phi)
    phi_block = phi_block.view(bsz, gb, 1, gb, 1, gb, 1).expand(bsz, gb, k, gb, k, gb, k)
    e_block = block_energy.double().view(bsz, gb, 1, gb, 1, gb, 1).expand_as(phi_block)
    share = energy.double() / e_block.reshape(bsz, g, g, g).clamp_min(1e-30)
    phi_grid = phi_block.reshape(bsz, g, g, g) * share
    e = energy.double()
    e_rel = e / e.flatten(1).amax(dim=1).clamp_min(1e-12).view(-1, 1, 1, 1)
    if cfg.GRADCAM_ENERGY_WEIGHT_MODE == "sqrt":
        e_rel = torch.sqrt(e_rel)
    to_np = lambda t: t.float().cpu().numpy()
    return dict(
        shap=to_np(normalize_signed(phi_grid)),
        shap_energy=to_np(normalize_signed(phi_grid * e_rel)),
        phi=phi_grid.cpu().numpy(),
        pred=to_np(f_full),
        pred_empty=to_np(f_empty),
        rel_mc_err=to_np(rel_mc_err),
        efficiency_dev=efficiency_dev,
        n_orders=n_orders,
    )


def collect_detector_saliency(model, all_batches, table, store, device):
    model.eval()
    n_hits = table.energy.shape[0]
    out = {
        name: np.full(n_hits, np.nan, dtype=np.float32)
        for name in ("cam", "cam_energy", "shap", "shap_energy", "energy_pred", "energy_true")
    }
    pred_event = np.full(table.n_events(), np.nan)
    pred_empty_event = np.full(table.n_events(), np.nan)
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
        cam, cam_e, pred = gradcam_batch(model, x)
        shap = shapcam_batch(model, x, generator)
        ids = batch["ids"]
        pred_event[ids] = pred
        pred_empty_event[ids] = shap["pred_empty"]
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
        out["energy_pred"][h0:h1] = pred[local]
        out["energy_true"][h0:h1] = table.momentum[ids][local]
        rows, owner = store.rows(ids)
        occupied = (owner, store.voxel_idx[rows])
        vox_cam.append(cam.reshape(len(ids), g3)[occupied])
        vox_shap.append(shap["shap"].reshape(len(ids), g3)[occupied])
        vox_phi.append(shap["phi"].reshape(len(ids), g3)[occupied])
        vox_e.append(store.channels["energy"][rows, 0])
        n_done += len(ids)
        if bi == 0 or bi == len(all_batches) - 1 or bi % 50 == 0:
            print(
                f"Detector saliency progress (Grad-CAM + Shap-CAM): {n_done:,}/{table.n_events():,} events ({time.time() - t_start:.0f}s)"
            )
    vox_cam = np.concatenate(vox_cam)
    vox_shap = np.concatenate(vox_shap)
    vox_phi = np.concatenate(vox_phi)
    vox_e = np.concatenate(vox_e)
    shift = pred_event - pred_empty_event
    diagnostics = dict(
        n_permutations=int(cfg.SHAPCAM_N_PERMUTATIONS),
        eval_budget=cfg.SHAPCAM_EVAL_BUDGET,
        n_permutations_used=dict(min=int(min(orders_used)), mean=float(np.mean(orders_used))),
        layer=cfg.GRADCAM_LAYER,
        players=f"{cfg.SHAPCAM_BLOCK}x{cfg.SHAPCAM_BLOCK}x{cfg.SHAPCAM_BLOCK} voxel blocks; phi shared by voxel energy",
        baseline="feature_map_mean",
        target="predicted_momentum",
        precision=f"coalitions in {cfg.AMP_DTYPE} autocast" if cfg.USE_AMP else "fp32",
        efficiency_max_dev_gev=float(efficiency_dev),
        mean_abs_prediction_minus_baseline_gev=float(np.nanmean(np.abs(shift))),
        mean_prediction_minus_baseline_gev=float(np.nanmean(shift)),
        median_rel_mc_err=float(np.nanmedian(rel_err_event)),
        q90_rel_mc_err=float(np.nanquantile(rel_err_event, 0.9)),
        negative_share_of_abs_phi=float(
            np.abs(vox_phi[vox_phi < 0]).sum() / max(np.abs(vox_phi).sum(), 1e-30)
        ),
        negative_voxel_fraction=float((vox_phi < 0).mean()),
        spearman_abs_shapcam_vs_voxel_energy=spearman(np.abs(vox_shap), vox_e),
        spearman_gradcam_vs_voxel_energy=spearman(vox_cam, vox_e),
        spearman_abs_shapcam_vs_gradcam=spearman(np.abs(vox_shap), vox_cam),
        seconds=float(time.time() - t_start),
    )
    print(
        f"Shap-CAM: {np.mean(orders_used):.0f} orders/event (at most {cfg.SHAPCAM_N_PERMUTATIONS}, budget {cfg.SHAPCAM_EVAL_BUDGET} evaluations/event), efficiency max|sum phi - (p - p_baseline)| = {diagnostics['efficiency_max_dev_gev']:.2e} GeV, mean p - p_baseline = {diagnostics['mean_prediction_minus_baseline_gev']:+.3f} GeV (mean |.| {diagnostics['mean_abs_prediction_minus_baseline_gev']:.3f})"
    )
    print(
        f"Shap-CAM Monte-Carlo error (split-half, relative to |phi|): median {diagnostics['median_rel_mc_err']:.3f}, 90% {diagnostics['q90_rel_mc_err']:.3f}"
    )
    print(
        f"Shap-CAM sign: {100 * diagnostics['negative_voxel_fraction']:.1f}% of the occupied voxels push the momentum DOWN, carrying {100 * diagnostics['negative_share_of_abs_phi']:.1f}% of sum |phi|"
    )
    print(
        f"Rank correlation with voxel energy: |shapcam| {diagnostics['spearman_abs_shapcam_vs_voxel_energy']:+.3f}, gradcam {diagnostics['spearman_gradcam_vs_voxel_energy']:+.3f}; |shapcam| vs gradcam {diagnostics['spearman_abs_shapcam_vs_gradcam']:+.3f}"
    )
    return (out, pred_event, diagnostics)
