"""Validation metrics, analytic baselines and prediction."""

import numpy as np
import torch

from ...common.coords import D4
from . import config as cfg
from .data import (
    align_orientation_to_reference,
    build_features_from_dense,
    coordinate_grids_to_device,
    d4_forward,
    d4_forward_extra,
    d4_inverse,
)
from .loss import (
    aux_fraction_loss,
    choose_event_orientation,
    combined_voxel_loss,
    pool_fraction_targets_half,
)


@torch.no_grad()
def tta_predict_d4(
    model,
    dense_energy,
    dense_occ,
    coord_grids_device,
    energy_mean,
    energy_std,
    amp_enabled,
    device,
    dense_extra=None,
    symmetry=D4,
    dense_slots=None,
):
    model.eval()
    views = []
    for k, flip in symmetry:
        energy_t = d4_forward(dense_energy, k, flip)
        occ_t = d4_forward(dense_occ, k, flip)
        extra_t = d4_forward_extra(dense_extra, k, flip) if dense_extra is not None else None
        slots_t = d4_forward(dense_slots, k, flip) if dense_slots is not None else None
        x_t = build_features_from_dense(
            energy_t, occ_t, coord_grids_device, energy_mean, energy_std, extra_t, slots_t
        )
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            logits_t, _ = model(x_t)
        pred_t = torch.sigmoid(logits_t.float())
        views.append(d4_inverse(pred_t, k, flip))
    weight = dense_energy.clamp_min(0.0) * dense_occ
    reference = views[0]
    aligned = [reference]
    for view in views[1:]:
        aligned.append(align_orientation_to_reference(view, reference, weight))
    return torch.stack(aligned, dim=0).mean(dim=0)


def compute_metrics(pred, target, energy, occ):
    all_mae = []
    all_rmse = []
    all_e_mae = []
    overlap_mae = []
    overlap_rmse = []
    overlap_core_mae = []
    overlap_core_rmse = []
    event_response = []
    leading_migration = []
    swaps = []
    overlap_count = 0
    for b in range(pred.shape[0]):
        valid = occ[b, 0] > 0.5
        if not bool(valid.any().item()):
            continue
        p = pred[b, 0][valid]
        t = target[b, 0][valid]
        e = energy[b, 0][valid]
        p, swapped = choose_event_orientation(p, t, e)
        err = p - t
        mae = err.abs().mean()
        rmse = torch.sqrt(err.pow(2).mean())
        total_e = e.sum().clamp_min(1e-08)
        e_mae = (e * err.abs()).sum() / total_e
        all_mae.append(float(mae.item()))
        all_rmse.append(float(rmse.item()))
        all_e_mae.append(float(e_mae.item()))
        ov = (t >= cfg.OVERLAP_LO) & (t <= cfg.OVERLAP_HI)
        if bool(ov.any().item()):
            ov_err = err[ov]
            overlap_mae.append(float(ov_err.abs().mean().item()))
            overlap_rmse.append(float(torch.sqrt(ov_err.pow(2).mean()).item()))
            overlap_count += int(ov.sum().item())
        core = (t >= 0.35) & (t <= 0.65)
        if bool(core.any().item()):
            core_err = err[core]
            overlap_core_mae.append(float(core_err.abs().mean().item()))
            overlap_core_rmse.append(float(torch.sqrt(core_err.pow(2).mean()).item()))
        true_a = (e * t).sum().item()
        pred_a = (e * p).sum().item()
        true_b = e.sum().item() - true_a
        pred_b = e.sum().item() - pred_a
        if true_a >= true_b:
            lead_true, lead_pred = (true_a, pred_a)
            sub_true = true_b
        else:
            lead_true, lead_pred = (true_b, pred_b)
            sub_true = true_a
        event_response.append(lead_pred / max(lead_true, 1e-10))
        total_e = max(lead_true + sub_true, 1e-10)
        leading_migration.append((lead_pred - lead_true) / total_e)
        swaps.append(1.0 if swapped else 0.0)
    return dict(
        voxel_mae=float(np.mean(all_mae)) if all_mae else float("nan"),
        voxel_rmse=float(np.mean(all_rmse)) if all_rmse else float("nan"),
        energy_weighted_mae=float(np.mean(all_e_mae)) if all_e_mae else float("nan"),
        overlap_mae=float(np.mean(overlap_mae)) if overlap_mae else float("nan"),
        overlap_rmse=float(np.mean(overlap_rmse)) if overlap_rmse else float("nan"),
        overlap_core_mae=float(np.mean(overlap_core_mae)) if overlap_core_mae else float("nan"),
        overlap_core_rmse=float(np.mean(overlap_core_rmse)) if overlap_core_rmse else float("nan"),
        overlap_n=int(overlap_count),
        response_mean=float(np.mean(event_response)) if event_response else float("nan"),
        response_abs_err=(
            float(np.mean(np.abs(np.asarray(event_response) - 1.0)))
            if event_response
            else float("nan")
        ),
        leading_migration=float(np.mean(leading_migration)) if leading_migration else float("nan"),
        swap_fraction=float(np.mean(swaps)) if swaps else float("nan"),
    )


@torch.no_grad()
def evaluate(model, batches, device, coord_grids, energy_mean, energy_std, amp_enabled):
    model.eval()
    losses = []
    metrics_list = []
    for batch in batches:
        x, target, energy, occ, _meta = batch.dense(coord_grids, energy_mean, energy_std)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            logits, aux_logits = model(x)
            pred = torch.sigmoid(logits)
            aux_pred = torch.sigmoid(aux_logits)
            voxel_loss, chosen = combined_voxel_loss(pred, target, energy, occ, None, logits)
            target_half, energy_half, occ_half = pool_fraction_targets_half(target, energy, occ)
            aux_loss = aux_fraction_loss(aux_pred, target_half, energy_half, occ_half, chosen)
            loss = voxel_loss + cfg.AUX_LOSS_WEIGHT * aux_loss
        losses.append(float(loss.item()))
        metrics_list.append(compute_metrics(pred.cpu(), target.cpu(), energy.cpu(), occ.cpu()))

    def mean_key(key):
        vals = [m[key] for m in metrics_list if key in m and np.isfinite(m[key])]
        return float(np.mean(vals)) if vals else float("nan")

    return dict(
        val_loss=float(np.mean(losses)) if losses else float("nan"),
        voxel_mae=mean_key("voxel_mae"),
        voxel_rmse=mean_key("voxel_rmse"),
        energy_weighted_mae=mean_key("energy_weighted_mae"),
        overlap_mae=mean_key("overlap_mae"),
        overlap_rmse=mean_key("overlap_rmse"),
        overlap_core_mae=mean_key("overlap_core_mae"),
        overlap_core_rmse=mean_key("overlap_core_rmse"),
        overlap_n=int(sum((m["overlap_n"] for m in metrics_list))),
        response_mean=mean_key("response_mean"),
        response_abs_err=mean_key("response_abs_err"),
        leading_migration=mean_key("leading_migration"),
        swap_fraction=mean_key("swap_fraction"),
    )


@torch.no_grad()
def evaluate_with_tta(
    model, batches, device, coord_grids, energy_mean, energy_std, amp_enabled, symmetry=D4
):
    model.eval()
    coord_grids_device = coordinate_grids_to_device(coord_grids, device)
    metrics_list = []
    for batch in batches:
        _x, target, energy, occ, meta = batch.dense(coord_grids, energy_mean, energy_std)
        pred = tta_predict_d4(
            model,
            energy,
            occ,
            coord_grids_device,
            energy_mean,
            energy_std,
            amp_enabled,
            device,
            meta["dense_extra"] if cfg.USE_SUBVOXEL_CHANNELS else None,
            symmetry,
            meta["dense_slots"],
        )
        metrics_list.append(compute_metrics(pred.cpu(), target.cpu(), energy.cpu(), occ.cpu()))

    def mean_key(key):
        vals = [m[key] for m in metrics_list if key in m and np.isfinite(m[key])]
        return float(np.mean(vals)) if vals else float("nan")

    return dict(
        voxel_mae=mean_key("voxel_mae"),
        voxel_rmse=mean_key("voxel_rmse"),
        energy_weighted_mae=mean_key("energy_weighted_mae"),
        overlap_mae=mean_key("overlap_mae"),
        overlap_rmse=mean_key("overlap_rmse"),
        overlap_core_mae=mean_key("overlap_core_mae"),
        overlap_core_rmse=mean_key("overlap_core_rmse"),
        overlap_n=int(sum((m["overlap_n"] for m in metrics_list))),
        response_mean=mean_key("response_mean"),
        response_abs_err=mean_key("response_abs_err"),
        leading_migration=mean_key("leading_migration"),
        swap_fraction=mean_key("swap_fraction"),
    )


def selection_score(metrics):
    """Energy-weighted MAE plus the overlap-core term; a set without overlap voxels (NaN core
    MAE, e.g. a small subset) is scored by the energy-weighted MAE alone."""
    core = metrics["overlap_core_mae"]
    return metrics["energy_weighted_mae"] + (0.35 * core if np.isfinite(core) else 0.0)
