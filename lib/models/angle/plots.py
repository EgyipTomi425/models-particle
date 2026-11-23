"""Model-specific figures."""

import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ...common.plots import save_cam_comparison_figure, save_regression_summary_figure
from ...common.utils import show_png
from ...common.coords import local_from_translated
from . import config as cfg
from .metrics import compute_angle_metrics
from .explain import gradcam_batch, shapcam_batch


def _direction_line_std(theta, phi, coord_stats, n=400, frame=None):
    """The incident direction from the frame origin; frame=(theta, phi) rotates it into a
    local frame (the true direction then is the z' axis)."""
    t = np.linspace(0.0, 8000.0, n)
    d = np.array(
        [math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta)]
    )
    if frame is not None:
        d = np.array(local_from_translated(*d, *frame))
    pts = t[:, None] * d[None, :]
    std = np.stack(
        [
            (pts[:, 0] - coord_stats["x_mean"]) / coord_stats["x_std"],
            (pts[:, 1] - coord_stats["y_mean"]) / coord_stats["y_std"],
            (pts[:, 2] - coord_stats["z_mean"]) / coord_stats["z_std"],
        ],
        axis=1,
    )
    inside = np.all(np.abs(std) <= cfg.LIMIT, axis=1)
    return std[inside]


@torch.no_grad()
def save_angle_maps_3d(
    model,
    val_batches,
    device,
    table,
    store,
    baselines,
    coord_stats,
    out_dir,
    coord_system="absolute",
):
    model.eval()
    batch = val_batches[0]
    x = batch["x"][:10].to(device)
    out = model(x)
    w = out["weights"][:, 0].float().cpu().numpy()
    pred = out["theta"].float().cpu().numpy()
    ids = batch["ids"][:10]
    bin_size = store.bin_size
    weight_cmap = plt.get_cmap("turbo")
    diff_cmap = plt.get_cmap("coolwarm")
    diff_lim = 50.0
    fig = plt.figure(figsize=(20, 22))
    axes_pred = []
    axes_true = []
    for r, pid in enumerate(ids):
        ijk, voxel = store.voxels_of(pid, ("energy", "geo"))
        ii, jj, kk = ijk.T
        xs = (ii + 0.5) * bin_size - cfg.LIMIT
        ys = (jj + 0.5) * bin_size - cfg.LIMIT
        zs = (kk + 0.5) * bin_size - cfg.LIMIT
        e = voxel["energy"]
        theta_v = voxel["geo"][:, 0]
        wv = w[r][ii, jj, kk]
        wv = wv / max(wv.max(), 1e-12)
        q90 = max(float(np.percentile(e, 90)), 1e-12)
        sizes = 6.0 + 45.0 * np.sqrt(np.clip(e / q90, 0.0, 4.0))
        th_true = float(table.theta[pid])
        th_pred = float(pred[r])
        phi_true = float(table.phi[pid])
        # the model predicts theta only; the drawn azimuth is the centroid's, except in the
        # local frame where the centroid azimuth means nothing
        phi_c = phi_true if coord_system == "local" else float(baselines["centroid_phi"][pid])
        ax_p = fig.add_subplot(5, 4, 2 * r + 1, projection="3d")
        ax_t = fig.add_subplot(5, 4, 2 * r + 2, projection="3d")
        axes_pred.append(ax_p)
        axes_true.append(ax_t)
        ax_p.scatter(
            xs,
            ys,
            zs,
            c=wv,
            cmap=weight_cmap,
            vmin=0.0,
            vmax=1.0,
            s=sizes,
            alpha=0.9,
            depthshade=True,
        )
        ax_t.scatter(
            xs,
            ys,
            zs,
            c=np.clip((theta_v - th_true) * cfg.MRAD, -diff_lim, diff_lim),
            cmap=diff_cmap,
            vmin=-diff_lim,
            vmax=diff_lim,
            s=sizes,
            alpha=0.9,
            depthshade=True,
        )
        for ax, th, ph, colour in (
            (ax_p, th_pred, phi_c, "black"),
            (ax_t, th_true, phi_true, "black"),
        ):
            frame = (th_true, phi_true) if coord_system == "local" else None
            line = _direction_line_std(th, ph, coord_stats, frame=frame)
            if line.shape[0] > 1:
                ax.plot(line[:, 0], line[:, 1], line[:, 2], color=colour, lw=1.6)
        err = (th_pred - th_true) * cfg.MRAD
        ax_p.set_title(
            f"E{r + 1} pred θ={np.degrees(th_pred):.2f}°  (Δ={err:+.1f} mrad)", fontsize=9
        )
        ax_t.set_title(
            f"E{r + 1} true θ={np.degrees(th_true):.2f}°  p={table.momentum[pid]:.1f} GeV",
            fontsize=9,
        )
        for ax in (ax_p, ax_t):
            ax.set_xlim(-cfg.LIMIT, cfg.LIMIT)
            ax.set_ylim(-cfg.LIMIT, cfg.LIMIT)
            ax.set_zlim(-cfg.LIMIT, cfg.LIMIT)
            ax.set_box_aspect((1.0, 1.0, 1.0))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_zticks([])
            try:
                ax.set_proj_type("ortho")
            except Exception:
                pass
            ax.view_init(elev=20, azim=-55)
    sm_w = plt.cm.ScalarMappable(cmap=weight_cmap, norm=plt.Normalize(0, 1))
    sm_w.set_array([])
    sm_d = plt.cm.ScalarMappable(cmap=diff_cmap, norm=plt.Normalize(-diff_lim, diff_lim))
    sm_d.set_array([])
    fig.suptitle(
        f"{store.grid_size}³ occupied voxelek — 10 validációs esemény — predikált / valódi beesési szög (fekete vonal = irány az origóból)",
        fontsize=14,
    )
    fig.subplots_adjust(left=0.01, right=0.88, top=0.96, bottom=0.01, hspace=0.1, wspace=0.02)
    cax1 = fig.add_axes([0.9, 0.53, 0.012, 0.4])
    cax2 = fig.add_axes([0.9, 0.05, 0.012, 0.4])
    cb1 = fig.colorbar(sm_w, cax=cax1)
    cb1.set_label("hálózat voxel-súlya w_v / max (pred panelek)")
    cb2 = fig.colorbar(sm_d, cax=cax2)
    cb2.set_label("θ_v − θ_true [mrad] (true panelek)")
    output = os.path.join(out_dir, "angle_maps_3d.png")
    fig.savefig(output, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Visualization saved: {output}")
    show_png(output)


def save_regression_summary(ids, pred, table, baselines, history, out_dir, tta_pred=None):
    true = table.theta[ids]
    series = [("CNN", pred, "tab:red")]
    if tta_pred is not None:
        series.append(("CNN + TTA", tta_pred, "tab:purple"))
    series += [
        ("centroid (hit-szintű)", baselines["centroid_hits"][ids], "tab:blue"),
        ("centroid (voxelközép)", baselines["centroid_voxels"][ids], "tab:gray"),
        ("E-súlyozott θ_v átlag", baselines["mean_theta_v"][ids], "tab:green"),
    ]
    save_regression_summary_figure(
        true,
        pred,
        series,
        history,
        os.path.join(out_dir, "regression_summary.png"),
        display=np.degrees,
        residual_scale=cfg.MRAD,
        value_short="θ",
        value_axis_label="θ [°]",
        residual_axis_label="θ_pred − θ_true [mrad]",
        error_axis_label="MAE [mrad]",
        residual_bins=np.linspace(-40, 40, 161),
        residual_fmt="{:.2f} mrad",
        target_edges=np.linspace(true.min(), true.max() + 1e-09, 13),
        target_axis_label="valódi θ [°]",
        target_title="MAE a beesési szög függvényében",
        dist_bins=np.linspace(np.degrees(true.min()) - 1, np.degrees(true.max()) + 1, 41),
        secondary=(
            "beérkező impulzus [GeV]",
            table.momentum[ids],
            np.linspace(0.0, 20.0, 11),
            "MAE az impulzus függvényében",
        ),
        history_keys=("mae_mrad", "ema_mae_mrad"),
        baseline_ref=(
            compute_angle_metrics(baselines["centroid_hits"][ids], true)["mae_mrad"],
            "centroid baseline",
        ),
        pred_title="CNN predikció vs valódi (validáció)",
    )


def save_cam_comparison_3d(model, val_batches, device, table, store, stats, out_dir):
    batch = val_batches[0]
    n_show = min(10, batch["x"].shape[0])
    x = batch["x"][:n_show].to(device)
    ids = batch["ids"][:n_show]
    cam, _cam_e, theta = gradcam_batch(model, x, stats)
    generator = torch.Generator(device=device)
    generator.manual_seed(cfg.SEED)
    shap = shapcam_batch(model, x, stats, generator)
    events = []
    for r, pid in enumerate(ids):
        ijk, voxel = store.voxels_of(pid)
        ii, jj, kk = ijk.T
        coords = (ijk + 0.5) * store.bin_size - cfg.LIMIT
        th_true = float(table.theta[pid])
        th_pred = float(theta[r])
        shift = (th_pred - float(shap["theta_empty"][r])) * cfg.MRAD
        events.append(
            dict(
                coords=coords,
                energy=voxel["energy"],
                cam=cam[r][ii, jj, kk],
                shap=shap["shap"][r][ii, jj, kk],
                cam_title=f"E{r + 1} Grad-CAM  pred θ={np.degrees(th_pred):.2f}°  (Δ={(th_pred - th_true) * cfg.MRAD:+.1f} mrad)",
                shap_title=f"E{r + 1} Shap-CAM  Σφ = θ − θ_base = {shift:+.1f} mrad",
            )
        )
    save_cam_comparison_figure(
        events,
        f"{store.grid_size}³ occupied voxelek — 10 validációs esemény — Grad-CAM ({cfg.GRADCAM_MODE}) / Shap-CAM (előjeles, {cfg.SHAPCAM_N_PERMUTATIONS} sorrend), cél: predikált θ",
        os.path.join(out_dir, "gradcam_vs_shapcam_3d.png"),
        "Shap-CAM φ / max|φ| (+ θ-t növeli, − csökkenti) — jobb panelek",
        limit=cfg.LIMIT,
    )
