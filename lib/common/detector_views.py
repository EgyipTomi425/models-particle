"""All-event views of the explanations, drawn from per-hit values in any coordinate system.

detector_<view>_<system>.png: six depth slices in 3D. Every panel spans the whole detector
(the same x, y, z box, in mm) and a slice fills only its own depth, so nothing is stretched.

A point holds the mean of the per-hit values of all events that fall into it (energy views:
the summed energy): a detector cell in absolute coordinates, a regular grid cell in the
translated and local frames, where hit positions differ from event to event. The slices split
the occupied depth range evenly.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from . import coords
from .utils import show_png

N_SLICES = 6
GRID_3D = 40
MIN_HITS_3D = 20
VIEWS = (
    ("gradcam", "Grad-CAM relevancia", False, "detector_gradcam"),
    ("gradcam_energy", "energiával súlyozott Grad-CAM", False, "detector_gradcam_energy"),
    ("shapcam", "Shap-CAM (előjeles)", True, "detector_shapcam"),
    ("shapcam_energy", "energiával súlyozott Shap-CAM (előjeles)", True, "detector_shapcam_energy"),
)


def _ranges(x, y, z, coord_system):
    """Plot ranges in mm: the full detector for absolute, the central 99 % otherwise."""
    q = (0.0, 100.0) if coord_system == "absolute" else (0.5, 99.5)
    return [tuple(np.percentile(a, q)) for a in (x, y, z)]


def aggregate(x, y, z, coord_system):
    """Point of every hit: detector cells (absolute) or a regular 3D grid (trans/local).

    Returns (centres (P, 3), point index per hit (-1: outside the plotted range), hits per
    point); points with too few hits are left out.
    """
    if coord_system == "absolute":
        uniq, inv = np.unique(np.round(np.stack((x, y, z), axis=1), 1), axis=0, return_inverse=True)
        inv = inv.ravel()
        centres, min_hits = uniq, 1
    else:
        ranges = _ranges(x, y, z, coord_system)
        inside = np.ones(len(x), dtype=bool)
        idx, centres_axes = [], []
        for a, (lo, hi) in zip((x, y, z), ranges):
            inside &= (a >= lo) & (a <= hi)
            edges = np.linspace(lo, hi, GRID_3D + 1)
            idx.append(np.clip(np.searchsorted(edges, a) - 1, 0, GRID_3D - 1))
            centres_axes.append(0.5 * (edges[1:] + edges[:-1]))
        flat = np.where(inside, (idx[0] * GRID_3D + idx[1]) * GRID_3D + idx[2], -1)
        uniq_flat, inv = np.unique(flat[inside], return_inverse=True)
        full = np.full(len(x), -1, dtype=np.int64)
        full[inside] = inv
        inv = full
        i, rest = np.divmod(uniq_flat, GRID_3D * GRID_3D)
        j, k = np.divmod(rest, GRID_3D)
        centres = np.stack((centres_axes[0][i], centres_axes[1][j], centres_axes[2][k]), axis=1)
        min_hits = MIN_HITS_3D
    ok = inv >= 0
    count = np.bincount(inv[ok], minlength=len(centres))
    keep = count >= min_hits
    remap = np.full(len(centres), -1, dtype=np.int64)
    remap[keep] = np.arange(int(keep.sum()))
    inv = np.where(ok, remap[np.where(ok, inv, 0)], -1)
    return centres[keep], inv, count[keep]


def save_slices_3d(
    agg, values, energy_per_hit, title, label, out_path, coord_system, signed, summed=False
):
    """Six depth slices; every panel is the whole detector box, a slice fills its own depth.

    agg: aggregate() of the hit positions; values, energy_per_hit: one value per hit (NaN:
    left out). summed: the points show the sum of the values (log colours), not their mean.
    """
    names = coords.get(coord_system).columns
    centres, inv, _ = agg
    ok = (inv >= 0) & np.isfinite(values)
    n = len(centres)
    count = np.bincount(inv[ok], minlength=n)
    value = np.bincount(inv[ok], weights=values[ok], minlength=n)
    point_energy = np.bincount(inv[ok], weights=energy_per_hit[ok], minlength=n)
    keep = count > 0
    if not summed:
        value = value / np.maximum(count, 1)
    value, point_energy = value[keep], point_energy[keep]
    px, py, pz = centres[keep, 0], centres[keep, 1], centres[keep, 2]
    if summed:
        positive = np.maximum(value, 1e-30)
        lo, hi = np.percentile(positive, [1.0, 99.9])
        norm = matplotlib.colors.LogNorm(lo, max(hi, lo * 10))
        shown = np.clip(norm(positive), 0.0, 1.0)
        cmap = plt.get_cmap("turbo")
        colours = cmap(shown)
        alpha = 0.05 + 0.95 * shown
    elif signed:
        lim = max(float(np.percentile(np.abs(value), 99.5)), 1e-12)
        shown = np.clip(value / lim, -1.0, 1.0)
        cmap = plt.get_cmap("RdBu_r")
        colours = cmap(0.5 + 0.5 * shown)
        alpha = 0.03 + 0.97 * np.abs(shown) ** 0.65
        norm = plt.Normalize(-lim, lim)
    else:
        lo, hi = np.percentile(value, [0.5, 99.5])
        hi = hi if hi > lo else lo + 1.0
        shown = np.clip((value - lo) / (hi - lo), 0.0, 1.0)
        cmap = plt.get_cmap("turbo")
        colours = cmap(shown)
        alpha = 0.03 + 0.97 * shown**0.65
        norm = plt.Normalize(lo, hi)
    colours[:, 3] = alpha
    e90 = max(float(np.percentile(point_energy, 90)), 1e-12)
    sizes = 3.0 + 18.0 * np.sqrt(np.clip(point_energy / e90, 0.0, 4.0))
    box = [(float(a.min()), float(a.max())) for a in (px, py, pz)]
    edges = np.linspace(box[2][0], box[2][1], N_SLICES + 1)
    fig = plt.figure(figsize=(16, 10))
    for i in range(N_SLICES):
        ax = fig.add_subplot(2, 3, i + 1, projection="3d")
        last = i == N_SLICES - 1
        sel = (pz >= edges[i]) & ((pz <= edges[i + 1]) if last else (pz < edges[i + 1]))
        order = np.argsort(alpha[sel])
        ax.scatter(
            px[sel][order],
            py[sel][order],
            pz[sel][order],
            c=colours[sel][order],
            s=sizes[sel][order],
            depthshade=False,
            linewidths=0.0,
        )
        ax.set_xlim(*box[0])
        ax.set_ylim(*box[1])
        ax.set_zlim(*box[2])
        ax.set_box_aspect((1, 1, 1))
        try:
            ax.set_proj_type("ortho")
        except Exception:
            pass
        ax.view_init(elev=22, azim=-58)
        ax.set_xlabel(f"{names[0]} (mm)", fontsize=8, labelpad=-2)
        ax.set_ylabel(f"{names[1]} (mm)", fontsize=8, labelpad=-2)
        ax.set_zlabel(f"{names[2]} (mm)", fontsize=8, labelpad=-2)
        ax.tick_params(labelsize=6, pad=-2)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.set_title(
            f"{i + 1}. szelet: {names[2]} = {edges[i]:.0f} – {edges[i + 1]:.0f} mm "
            f"({int(sel.sum()):,} pont)",
            fontsize=9,
        )
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, ax=fig.axes, fraction=0.02, pad=0.03, label=label)
    fig.suptitle(title, fontsize=13)
    fig.subplots_adjust(left=0.01, right=0.88, top=0.9, bottom=0.03, wspace=0.05, hspace=0.12)
    fig.savefig(out_path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Detector view saved: {out_path}")
    show_png(out_path, width=1000)


def save_detector_views(
    xyz_mm, per_hit, model_label, target, out_dir, coord_system, energy=None, agg=None
):
    """The four all-event explanation views of a model in one coordinate system.

    xyz_mm: (x, y, z) arrays in mm of coord_system; per_hit: {gradcam, gradcam_energy,
    shapcam, shapcam_energy} arrays aligned with xyz_mm; energy: per-hit energy for the
    marker sizes; agg: aggregate() of xyz_mm when it is already at hand.
    """
    x, y, z = (np.asarray(a, dtype=np.float64) for a in xyz_mm)
    energy = np.ones_like(x) if energy is None else np.asarray(energy, dtype=np.float64)
    agg = agg if agg is not None else aggregate(x, y, z, coord_system)
    system = coords.get(coord_system)
    for key, name, signed, stem in VIEWS:
        save_slices_3d(
            agg,
            np.asarray(per_hit[key], dtype=np.float64),
            energy,
            f"{model_label} — {name}, cél: {target}\nösszes esemény, {system.label}",
            f"{name}, átlag",
            os.path.join(out_dir, f"{stem}_{coord_system}.png"),
            coord_system,
            signed,
        )


def save_energy_views(xyz_mm, energy, out_dir, coord_system, label, agg=None):
    """Deposited energy summed over all events, in the same 3D slice view."""
    x, y, z = (np.asarray(a, dtype=np.float64) for a in xyz_mm)
    energy = np.asarray(energy, dtype=np.float64)
    save_slices_3d(
        agg if agg is not None else aggregate(x, y, z, coord_system),
        energy,
        energy,
        f"Leadott energia — {label}\n{coords.get(coord_system).label}",
        "leadott energia összege (GeV, log)",
        os.path.join(out_dir, f"energy_map_{coord_system}.png"),
        coord_system,
        signed=False,
        summed=True,
    )
