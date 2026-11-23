"""Model-specific figures."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import torch

from ...common.plots import save_cam_comparison_figure
from . import config as cfg
from .loss import choose_event_orientation
from .explain import gradcam_batch


@torch.no_grad()
def save_fraction_maps_3d(model, batches, device, coord_grids, energy_mean, energy_std, out_dir):
    model.eval()
    events = []
    for batch in batches:
        x, _t, _e, _o, meta = batch.dense(coord_grids, energy_mean, energy_std, meta=True)
        logits, _ = model(x)
        pred = torch.sigmoid(logits).detach().cpu().numpy()[:, 0]
        for b in range(pred.shape[0]):
            valid = meta["mask"][b]
            if not np.any(valid):
                continue
            ijk = meta["ijk"][b][valid]
            coords = meta["coords"][b][valid]
            energy = meta["energy"][b][valid]
            true = meta["frac"][b][valid]
            p = pred[b, ijk[:, 0], ijk[:, 1], ijk[:, 2]]
            p_best, swapped = choose_event_orientation(
                torch.from_numpy(p).float(),
                torch.from_numpy(true).float(),
                torch.from_numpy(energy).float(),
            )
            events.append(
                dict(coords=coords, energy=energy, pred=p_best.numpy(), true=true, swapped=swapped)
            )
            if len(events) >= 10:
                break
        if len(events) >= 10:
            break
    if not events:
        print("No occupied events to visualize.")
        return
    events = events[:10]
    cmap = LinearSegmentedColormap.from_list(
        "B_green_A", [(0.0, "blue"), (0.5, "green"), (1.0, "red")]
    )
    n_rows = 5
    n_cols = 4
    fig = plt.figure(figsize=(20, 22))
    axes = []
    for r, ev in enumerate(events):
        xyz = ev["coords"]
        xs = xyz[:, 0]
        ys = xyz[:, 1]
        zs = xyz[:, 2]
        e = ev["energy"]
        q90 = max(float(np.percentile(e, 90)), 1e-08)
        sizes = 6.0 + 45.0 * np.sqrt(np.clip(e / q90, 0.0, 4.0))
        ax_pred = fig.add_subplot(n_rows, n_cols, 2 * r + 1, projection="3d")
        ax_true = fig.add_subplot(n_rows, n_cols, 2 * r + 2, projection="3d")
        axes.extend([ax_pred, ax_true])
        ax_pred.scatter(
            xs,
            ys,
            zs,
            c=ev["pred"],
            cmap=cmap,
            vmin=0.0,
            vmax=1.0,
            s=sizes,
            alpha=0.92,
            depthshade=True,
        )
        ax_true.scatter(
            xs,
            ys,
            zs,
            c=ev["true"],
            cmap=cmap,
            vmin=0.0,
            vmax=1.0,
            s=sizes,
            alpha=0.92,
            depthshade=True,
        )
        ax_pred.set_title(f"E{r + 1} pred" + (" (swap)" if ev["swapped"] else ""), fontsize=9)
        ax_true.set_title(f"E{r + 1} true", fontsize=9)
        for ax in (ax_pred, ax_true):
            ax.set_xlim(-cfg.LIMIT, cfg.LIMIT)
            ax.set_ylim(-cfg.LIMIT, cfg.LIMIT)
            ax.set_zlim(-cfg.LIMIT, cfg.LIMIT)
            ax.set_box_aspect((1.0, 1.0, 1.0))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_zticks([])
            ax.set_xlabel("")
            ax.set_ylabel("")
            ax.set_zlabel("")
            try:
                ax.set_proj_type("ortho")
            except Exception:
                pass
            ax.view_init(elev=20, azim=-55)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0.0, 1.0))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, fraction=0.015, pad=0.01, ticks=[0.0, 0.25, 0.5, 0.75, 1.0])
    cbar.set_label("A energiafrakció $f_A$")
    cbar.set_ticklabels(["B", "25% A", "50/50", "75% A", "A"])
    fig.suptitle(
        f"{coord_grids[0].shape[2]}³ occupied voxelek — 10 esemény — predikció / valódi A energiafrakció", fontsize=14
    )
    fig.subplots_adjust(left=0.01, right=0.93, top=0.96, bottom=0.01, hspace=0.1, wspace=0.02)
    output = os.path.join(out_dir, "fraction_maps_3d.png")
    fig.savefig(output, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Visualization saved: {output}")


def save_cam_comparison_3d(model, batches, device, coord_grids, energy_mean, energy_std, out_dir):
    model.eval()
    events = []
    for batch in batches:
        x, _target, energy, occ, meta = batch.dense(coord_grids, energy_mean, energy_std, meta=True)
        cam_np, _cam_e, _pred, shap = gradcam_batch(model, x, energy, occ)
        for b in range(cam_np.shape[0]):
            valid = meta["mask"][b]
            if not np.any(valid):
                continue
            ijk = meta["ijk"][b][valid]
            r = len(events)
            shift = float(shap["s_full"][b] - shap["s_empty"][b])
            events.append(
                dict(
                    coords=meta["coords"][b][valid],
                    energy=meta["energy"][b][valid],
                    cam=cam_np[b, ijk[:, 0], ijk[:, 1], ijk[:, 2]],
                    shap=shap["shap"][b, ijk[:, 0], ijk[:, 1], ijk[:, 2]],
                    cam_title=f"E{r + 1} Grad-CAM  S={float(shap['s_full'][b]):.3f}",
                    shap_title=f"E{r + 1} Shap-CAM  Σφ = S − S_base = {shift:+.3f}",
                )
            )
            if len(events) >= 10:
                break
        if len(events) >= 10:
            break
    if not events:
        print("No occupied events to visualize.")
        return
    save_cam_comparison_figure(
        events,
        f"{coord_grids[0].shape[2]}³ occupied voxelek — 10 validációs esemény — Grad-CAM ({cfg.GRADCAM_MODE}) / egzakt Shap-CAM (előjeles), cél: {cfg.GRADCAM_TARGET}",
        os.path.join(out_dir, "gradcam_vs_shapcam_3d.png"),
        "Shap-CAM φ / max|φ| (+ döntöttebb, − kevésbé döntött) — jobb panelek",
        limit=cfg.LIMIT,
    )
