import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .utils import show_png


def save_cam_comparison_figure(events, suptitle, out_path, shap_label, limit=3.0):
    """5x4 grid of [Grad-CAM, Shap-CAM] panels; events carry coords, energy and both maps."""
    cam_cmap = plt.get_cmap("turbo")
    shap_cmap = plt.get_cmap("RdBu_r")
    fig = plt.figure(figsize=(20, 22))

    for r, ev in enumerate(events):
        xyz = ev["coords"]
        e = ev["energy"]
        q90 = max(float(np.percentile(e, 90)), 1e-12)
        sizes = 6.0 + 45.0 * np.sqrt(np.clip(e / q90, 0.0, 4.0))

        ax_c = fig.add_subplot(5, 4, 2 * r + 1, projection="3d")
        ax_s = fig.add_subplot(5, 4, 2 * r + 2, projection="3d")
        ax_c.scatter(
            xyz[:, 0],
            xyz[:, 1],
            xyz[:, 2],
            c=ev["cam"],
            cmap=cam_cmap,
            vmin=0.0,
            vmax=1.0,
            s=sizes,
            alpha=0.9,
            depthshade=True,
        )
        ax_s.scatter(
            xyz[:, 0],
            xyz[:, 1],
            xyz[:, 2],
            c=ev["shap"],
            cmap=shap_cmap,
            vmin=-1.0,
            vmax=1.0,
            s=sizes,
            alpha=0.9,
            depthshade=True,
            edgecolors="0.6",
            linewidths=0.3,
        )
        ax_c.set_title(ev["cam_title"], fontsize=9)
        ax_s.set_title(ev["shap_title"], fontsize=9)

        for ax in (ax_c, ax_s):
            ax.set_xlim(-limit, limit)
            ax.set_ylim(-limit, limit)
            ax.set_zlim(-limit, limit)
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
    sm_s = plt.cm.ScalarMappable(cmap=shap_cmap, norm=plt.Normalize(-1, 1))
    sm_s.set_array([])

    fig.suptitle(suptitle, fontsize=14)
    fig.subplots_adjust(left=0.01, right=0.88, top=0.96, bottom=0.01, hspace=0.10, wspace=0.02)
    cb1 = fig.colorbar(sm_c, cax=fig.add_axes([0.90, 0.53, 0.012, 0.40]))
    cb1.set_label("Grad-CAM relevancia / max — bal panelek")
    cb2 = fig.colorbar(sm_s, cax=fig.add_axes([0.90, 0.05, 0.012, 0.40]))
    cb2.set_label(shap_label)

    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Visualization saved: {out_path}")
    show_png(out_path)


def _binned_mae(values_x, residual, edges):
    centres = 0.5 * (edges[1:] + edges[:-1])
    out = np.full(len(centres), np.nan)
    for i in range(len(centres)):
        sel = (values_x >= edges[i]) & (values_x < edges[i + 1])
        if sel.sum() >= 20:
            out[i] = np.abs(residual[sel]).mean()
    return centres, out


def save_regression_summary_figure(
    true,
    pred,
    series,
    history,
    out_path,
    *,
    display,
    residual_scale,
    value_short,
    value_axis_label,
    residual_axis_label,
    error_axis_label,
    residual_bins,
    residual_fmt,
    target_edges,
    target_axis_label,
    target_title,
    dist_bins,
    secondary,
    history_keys,
    baseline_ref,
    pred_title,
):
    """The six-panel validation summary shared by the two regression models."""
    fig, axs = plt.subplots(2, 3, figsize=(20, 11))

    ax = axs[0, 0]
    h = ax.hist2d(display(true), display(pred), bins=120, cmap="viridis", cmin=1)
    lo, hi = float(display(true).min()), float(display(true).max())
    ax.plot([lo, hi], [lo, hi], "r--", lw=1)
    ax.set_xlabel(f"valódi {value_axis_label}")
    ax.set_ylabel(f"predikált {value_axis_label}")
    ax.set_title(pred_title)
    fig.colorbar(h[3], ax=ax, label="események")

    ax = axs[0, 1]
    for name, p, colour in series:
        r = (p - true) * residual_scale
        ax.hist(
            r,
            bins=residual_bins,
            histtype="step",
            lw=1.6,
            color=colour,
            label=f"{name}: MAE={residual_fmt.format(np.abs(r).mean())}",
        )
    ax.set_xlabel(residual_axis_label)
    ax.set_ylabel("események")
    ax.set_yscale("log")
    ax.set_title("Reziduum-eloszlás")
    ax.legend(fontsize=8)

    ax = axs[0, 2]
    for name, p, colour in series:
        c, m = _binned_mae(true, p - true, target_edges)
        ax.plot(display(c), m * residual_scale, "o-", color=colour, label=name)
    ax.set_xlabel(target_axis_label)
    ax.set_ylabel(error_axis_label)
    ax.set_title(target_title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axs[1, 0]
    secondary_label, secondary_values, secondary_edges, secondary_title = secondary
    for name, p, colour in series:
        c, m = _binned_mae(secondary_values, p - true, secondary_edges)
        ax.plot(c, m * residual_scale, "o-", color=colour, label=name)
    ax.set_xlabel(secondary_label)
    ax.set_ylabel(error_axis_label)
    ax.set_title(secondary_title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axs[1, 1]
    ax.hist(display(pred), bins=dist_bins, alpha=0.65, label=f"{value_short} pred")
    ax.hist(display(true), bins=dist_bins, alpha=0.65, label=f"{value_short} true")
    ax.set_xlabel(value_axis_label)
    ax.set_ylabel("események")
    ax.set_title(f"{value_short} pred vs {value_short} true — {len(true)} esemény")
    ax.legend()

    ax = axs[1, 2]
    if history:
        raw_key, ema_key = history_keys
        ep = [hh["epoch"] for hh in history]
        ax.plot(ep, [hh[raw_key] for hh in history], "o-", label="val MAE (raw)")
        ax.plot(ep, [hh[ema_key] for hh in history], "s-", label="val MAE (EMA)")
        ax.axhline(baseline_ref[0], color="tab:blue", ls="--", label=baseline_ref[1])
        ax.set_yscale("log")
        ax2 = ax.twinx()
        ax2.plot(ep, [hh["train_loss"] for hh in history], "k:", label="train loss")
        ax2.set_ylabel("train loss")
        ax.set_xlabel("epoch")
        ax.set_ylabel(error_axis_label)
        ax.set_title("Tanulási görbe")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(alpha=0.3)
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "betöltött checkpoint — nincs tanítási görbe", ha="center", va="center")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Regression summary saved: {out_path}")
    show_png(out_path)
