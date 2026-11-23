"""Model-specific figures."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import torch

from ...common.plots import save_cam_comparison_figure, save_regression_summary_figure
from ...common.utils import show_png
from . import config as cfg
from .metrics import compute_energy_metrics
from .explain import gradcam_batch, shapcam_batch


def save_energy_maps_3d(model, val_batches, device, table, store, out_dir):
    batch = val_batches[0]
    n_show = min(10, batch["x"].shape[0])
    x = batch["x"][:n_show].to(device)
    cam, _cam_e, pred = gradcam_batch(model, x)
    ids = batch["ids"][:n_show]
    bin_size = store.bin_size
    cam_cmap = plt.get_cmap("turbo")
    energy_cmap = plt.get_cmap("viridis")
    fig = plt.figure(figsize=(20, 22))
    for r, pid in enumerate(ids):
        ijk, voxel = store.voxels_of(pid)
        ii, jj, kk = ijk.T
        xs = (ii + 0.5) * bin_size - cfg.LIMIT
        ys = (jj + 0.5) * bin_size - cfg.LIMIT
        zs = (kk + 0.5) * bin_size - cfg.LIMIT
        e = voxel["energy"]
        share = e / max(float(e.sum()), 1e-30)
        share_rel = share / max(float(share.max()), 1e-30)
        cv = cam[r][ii, jj, kk]
        cv = cv / max(float(cv.max()), 1e-12)
        q90 = max(float(np.percentile(e, 90)), 1e-12)
        sizes = 6.0 + 45.0 * np.sqrt(np.clip(e / q90, 0.0, 4.0))
        p_true = float(table.momentum[pid])
        p_pred = float(pred[r])
        ax_c = fig.add_subplot(5, 4, 2 * r + 1, projection="3d")
        ax_e = fig.add_subplot(5, 4, 2 * r + 2, projection="3d")
        ax_c.scatter(
            xs, ys, zs, c=cv, cmap=cam_cmap, vmin=0.0, vmax=1.0, s=sizes, alpha=0.9, depthshade=True
        )
        ax_e.scatter(
            xs,
            ys,
            zs,
            c=share_rel,
            cmap=energy_cmap,
            vmin=0.0,
            vmax=1.0,
            s=sizes,
            alpha=0.9,
            depthshade=True,
        )
        ax_c.set_title(f"E{r + 1} pred p={p_pred:.2f} GeV  (Δ={p_pred - p_true:+.2f})", fontsize=9)
        ax_e.set_title(
            f"E{r + 1} true p={p_true:.2f} GeV  E_dep={table.energy_sum[pid]:.4g}", fontsize=9
        )
        for ax in (ax_c, ax_e):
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
    sm_c = plt.cm.ScalarMappable(cmap=cam_cmap, norm=plt.Normalize(0, 1))
    sm_c.set_array([])
    sm_e = plt.cm.ScalarMappable(cmap=energy_cmap, norm=plt.Normalize(0, 1))
    sm_e.set_array([])
    fig.suptitle(
        f"{store.grid_size}³ occupied voxelek — 10 validációs esemény — Grad-CAM relevancia / energiarészesedés",
        fontsize=14,
    )
    fig.subplots_adjust(left=0.01, right=0.88, top=0.96, bottom=0.01, hspace=0.1, wspace=0.02)
    cax1 = fig.add_axes([0.9, 0.53, 0.012, 0.4])
    cax2 = fig.add_axes([0.9, 0.05, 0.012, 0.4])
    cb1 = fig.colorbar(sm_c, cax=cax1)
    cb1.set_label(f"Grad-CAM relevancia / max ({cfg.GRADCAM_MODE}) — bal panelek")
    cb2 = fig.colorbar(sm_e, cax=cax2)
    cb2.set_label("voxel energiarészesedés / max — jobb panelek")
    output = os.path.join(out_dir, "energy_maps_3d.png")
    fig.savefig(output, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Visualization saved: {output}")
    show_png(output)


def save_momentum_density_plot(y_true, y_pred, out_dir):
    fig = plt.figure(figsize=(10, 8))
    hb = plt.hexbin(y_true, y_pred, gridsize=50, cmap="inferno", norm=LogNorm(), mincnt=1)
    plt.colorbar(hb, label="Event density (log scale)")
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], "r--", lw=2, label="ideal")
    plt.xlabel("True Momentum [GeV]")
    plt.ylabel("Predicted Momentum [GeV]")
    plt.title("True vs. Predicted Momentum Distribution – CNN+Transformer")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    output = os.path.join(out_dir, "momentum_density.png")
    fig.savefig(output, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Momentum density plot saved: {output}")
    show_png(output, width=800)


def save_rmse_per_bin(y_true, y_pred, out_dir):
    y_true_rounded = np.round(y_true).astype(int)
    unique_gevs = np.unique(y_true_rounded)
    bin_rmse = []
    for gev in unique_gevs:
        m = y_true_rounded == gev
        if np.any(m):
            errors = y_pred[m] - y_true[m]
            bin_rmse.append(np.sqrt(np.mean(errors**2)))
        else:
            bin_rmse.append(np.nan)
    fig = plt.figure(figsize=(10, 6))
    plt.plot(unique_gevs, bin_rmse, "o-", linewidth=2, markersize=8, label="RMSE [GeV]")
    plt.xlabel("True Momentum [GeV]")
    plt.ylabel("RMSE [GeV]")
    plt.title("Model RMSE Error per Momentum Bin – CNN+Transformer")
    plt.xticks(unique_gevs)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    output = os.path.join(out_dir, "rmse_per_bin.png")
    fig.savefig(output, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"RMSE-per-bin plot saved: {output}")
    show_png(output, width=800)
    return {int(g): float(r) for g, r in zip(unique_gevs, bin_rmse)}


def save_mape_per_bin(y_true, y_pred, out_dir):
    y_true_rounded = np.round(y_true).astype(int)
    mask_not_zero = y_true_rounded != 0
    unique_gevs = np.unique(y_true_rounded[mask_not_zero])
    bin_mape = []
    for gev in unique_gevs:
        mask = y_true_rounded == gev
        abs_rel = np.abs((y_pred[mask] - y_true[mask]) / (y_true[mask] + 1e-10)) * 100.0
        bin_mape.append(np.mean(abs_rel))
    fig = plt.figure(figsize=(10, 6))
    plt.plot(
        unique_gevs, bin_mape, "o-", color="green", linewidth=2, markersize=8, label="MAPE [%]"
    )
    plt.xlabel("Valós momentum [GeV]")
    plt.ylabel("Átlagos abszolút relatív hiba [%]")
    plt.title("Modell %-os abszolút hibája")
    plt.ylim(bottom=0)
    plt.xticks(unique_gevs)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    output = os.path.join(out_dir, "mape_per_bin.png")
    fig.savefig(output, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"MAPE-per-bin plot saved: {output}")
    show_png(output, width=800)
    return {int(g): float(m) for g, m in zip(unique_gevs, bin_mape)}


def save_regression_summary(ids, pred, table, baselines, history, out_dir, tta_pred=None):
    true = table.momentum[ids]
    e_dep = table.energy_sum[ids]
    series = [("CNN+Transformer", pred, "tab:red")]
    if tta_pred is not None:
        series.append(("CNN + TTA", tta_pred, "tab:purple"))
    series += [
        ("lineáris E_dep", baselines["linear_Etot"][ids], "tab:blue"),
        ("kvadratikus E_dep", baselines["quadratic_Etot"][ids], "tab:gray"),
        ("lineáris E_dep + n_hit", baselines["linear_Etot_nhits"][ids], "tab:green"),
    ]
    save_regression_summary_figure(
        true,
        pred,
        series,
        history,
        os.path.join(out_dir, "regression_summary.png"),
        display=lambda v: v,
        residual_scale=1.0,
        value_short="p",
        value_axis_label="impulzus [GeV]",
        residual_axis_label="p_pred − p_true [GeV]",
        error_axis_label="MAE [GeV]",
        residual_bins=np.linspace(-10, 10, 161),
        residual_fmt="{:.3f} GeV",
        target_edges=np.linspace(0.0, 20.0, 21),
        target_axis_label="valódi impulzus [GeV]",
        target_title="MAE az impulzus függvényében",
        dist_bins=np.linspace(0.0, 20.0, 41),
        secondary=(
            "leadott energia E_dep [GeV]",
            e_dep,
            np.unique(np.quantile(e_dep, np.linspace(0.0, 1.0, 13))),
            "MAE a leadott energia függvényében",
        ),
        history_keys=("mae_gev", "ema_mae_gev"),
        baseline_ref=(
            compute_energy_metrics(baselines["linear_Etot"][ids], true)["mae_gev"],
            "lineáris E_dep baseline",
        ),
        pred_title="Predikció vs valódi (validáció)",
    )


def save_cam_comparison_3d(model, val_batches, device, table, store, out_dir):
    batch = val_batches[0]
    n_show = min(10, batch["x"].shape[0])
    x = batch["x"][:n_show].to(device)
    ids = batch["ids"][:n_show]
    cam, _cam_e, pred = gradcam_batch(model, x)
    generator = torch.Generator(device=device)
    generator.manual_seed(cfg.SEED)
    shap = shapcam_batch(model, x, generator)
    events = []
    for r, pid in enumerate(ids):
        ijk, voxel = store.voxels_of(pid)
        ii, jj, kk = ijk.T
        coords = (ijk + 0.5) * store.bin_size - cfg.LIMIT
        p_true = float(table.momentum[pid])
        p_pred = float(pred[r])
        shift = p_pred - float(shap["pred_empty"][r])
        events.append(
            dict(
                coords=coords,
                energy=voxel["energy"],
                cam=cam[r][ii, jj, kk],
                shap=shap["shap"][r][ii, jj, kk],
                cam_title=f"E{r + 1} Grad-CAM  pred p={p_pred:.2f} GeV  (Δ={p_pred - p_true:+.2f})",
                shap_title=f"E{r + 1} Shap-CAM  Σφ = p − p_base = {shift:+.2f} GeV",
            )
        )
    save_cam_comparison_figure(
        events,
        f"{store.grid_size}³ occupied voxelek — 10 validációs esemény — Grad-CAM ({cfg.GRADCAM_MODE}) / Shap-CAM ({cfg.SHAPCAM_BLOCK}³-es voxelblokkok, előjeles), cél: predikált impulzus",
        os.path.join(out_dir, "gradcam_vs_shapcam_3d.png"),
        "Shap-CAM φ / max|φ| (+ növeli, − csökkenti p-t) — jobb panelek",
        limit=cfg.LIMIT,
    )
