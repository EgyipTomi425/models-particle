"""Validation metrics, analytic baselines and prediction."""

import numpy as np
import torch

from ...common.coords import D4
from . import config as cfg
from .data import d4_forward_features, hit_polar_angle
from .loss import angle_loss


def compute_angle_metrics(pred, true):
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    ok = np.isfinite(pred) & np.isfinite(true)
    pred = pred[ok]
    true = true[ok]
    if pred.size == 0:
        return dict(n=0)
    r = pred - true
    a = np.abs(r)
    ss_res = float((r**2).sum())
    ss_tot = float(((true - true.mean()) ** 2).sum())
    return dict(
        n=int(pred.size),
        mae_mrad=float(a.mean() * cfg.MRAD),
        rmse_mrad=float(np.sqrt((r**2).mean()) * cfg.MRAD),
        bias_mrad=float(r.mean() * cfg.MRAD),
        median_abs_mrad=float(np.median(a) * cfg.MRAD),
        q68_abs_mrad=float(np.quantile(a, 0.68) * cfg.MRAD),
        q95_abs_mrad=float(np.quantile(a, 0.95) * cfg.MRAD),
        mae_deg=float(np.degrees(a.mean())),
        rmse_deg=float(np.degrees(np.sqrt((r**2).mean()))),
        r2=float(1.0 - ss_res / max(ss_tot, 1e-30)),
        within_5mrad=float((a < 0.005).mean()),
        within_10mrad=float((a < 0.01).mean()),
    )


def geometric_baselines(table, store, coord_stats):
    n = table.n_events()
    hp = table.hit_particle
    e = table.energy.astype(np.float64)
    e_tot = np.maximum(np.bincount(hp, weights=e, minlength=n), 1e-30)
    cx = np.bincount(hp, weights=e * table.x, minlength=n) / e_tot
    cy = np.bincount(hp, weights=e * table.y, minlength=n) / e_tot
    cz = np.bincount(hp, weights=e * table.z, minlength=n) / e_tot
    centroid_hits = hit_polar_angle(cx, cy, cz)
    centroid_phi = np.arctan2(cy, cx)
    bin_size = store.bin_size

    def raw_centre(idx, axis):
        std_pos = (idx.astype(np.float64) + 0.5) * bin_size - cfg.LIMIT
        return std_pos * coord_stats[f"{axis}_std"] + coord_stats[f"{axis}_mean"]

    vx = np.bincount(hp, weights=e * raw_centre(table.ix, "x"), minlength=n) / e_tot
    vy = np.bincount(hp, weights=e * raw_centre(table.iy, "y"), minlength=n) / e_tot
    vz = np.bincount(hp, weights=e * raw_centre(table.iz, "z"), minlength=n) / e_tot
    centroid_voxels = hit_polar_angle(vx, vy, vz)
    mean_theta_v = np.bincount(hp, weights=e * store.hit_theta, minlength=n) / e_tot
    return dict(
        centroid_hits=centroid_hits,
        centroid_voxels=centroid_voxels,
        mean_theta_v=mean_theta_v,
        centroid_phi=centroid_phi,
    )


@torch.no_grad()
def predict_batches(model, batches, device, amp_enabled, tta_grids=None, symmetry=D4):
    model.eval()
    all_ids = []
    all_pred = []
    all_geo = []
    losses = []
    elements = list(symmetry) if tta_grids is not None else [(0, False)]
    for batch in batches:
        x = batch["x"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        preds = []
        geos = []
        for k, f in elements:
            xv = d4_forward_features(x, k, f, tta_grids) if tta_grids is not None else x
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                out = model(xv)
            preds.append(out["theta"].float())
            geos.append(out["theta_geo"].float())
        theta = torch.stack(preds).mean(dim=0)
        theta_geo = torch.stack(geos).mean(dim=0)
        losses.append(float(angle_loss(dict(theta=theta, theta_geo=theta_geo), y)))
        all_ids.append(batch["ids"])
        all_pred.append(theta.cpu().numpy())
        all_geo.append(theta_geo.cpu().numpy())
    return (
        np.concatenate(all_ids),
        np.concatenate(all_pred).astype(np.float64),
        np.concatenate(all_geo).astype(np.float64),
        float(np.mean(losses)) if losses else float("nan"),
    )


def evaluate(model, batches, device, amp_enabled, table, tta_grids=None, symmetry=D4):
    ids, pred, geo, loss = predict_batches(model, batches, device, amp_enabled, tta_grids, symmetry)
    metrics = compute_angle_metrics(pred, table.theta[ids])
    metrics["val_loss"] = loss
    metrics["geo_head_mae_mrad"] = compute_angle_metrics(geo, table.theta[ids])["mae_mrad"]
    return (metrics, ids, pred)
