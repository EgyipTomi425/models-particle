"""The three coordinate systems side by side (after /home/user/robi/analysis/local-coords.ipynb).

save_coordinate_overview      energy-weighted projections of the whole dataset,
                              one row per coordinate system
save_event_coordinate_views   a few combined events, A and B coloured, one column group per
                              system, with each particle's shower origin and incident direction
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D

from . import coords
from .utils import show_png

PROJECTIONS = ((0, 1, "X – Y"), (2, 0, "Z – X"), (2, 1, "Z – Y"))
AXIS_NAMES = {
    "absolute": ("X", "Y", "Z"),
    "trans": ("X−x₀", "Y−y₀", "Z−z₀"),
    "local": ("X'", "Y'", "Z'"),
}
COLOURS = {"A": "tab:red", "B": "tab:blue"}


def _available(df):
    return [n for n, s in coords.SYSTEMS.items() if all(c in df.columns for c in s.columns)]


def save_coordinate_overview(df, out_path, max_radius=1000.0, max_length=1500.0, bins=100):
    """Rows: coordinate systems; columns: X–Y, Z–X, Z–Y; colour: summed deposited energy."""
    systems = _available(df)
    energy = df["energy"].to_numpy(np.float64)
    fig, axes = plt.subplots(len(systems), 3, figsize=(18, 5 * len(systems)), squeeze=False)
    for r, name in enumerate(systems):
        xyz = [df[c].to_numpy(np.float64) for c in coords.get(name).columns]
        labels = AXIS_NAMES[name]
        for col, (h, v, title) in enumerate(PROJECTIONS):
            ax = axes[r, col]
            if name == "absolute":
                rng = None
            else:
                span = lambda a: (-100.0, max_length) if a == 2 else (-max_radius, max_radius)
                rng = [span(h), span(v)]
            counts, xe, ye = np.histogram2d(xyz[h], xyz[v], bins=bins, range=rng, weights=energy)
            vmax = max(float(counts.max()), 1e-12)
            hist = ax.pcolormesh(
                xe,
                ye,
                np.ma.masked_less_equal(counts.T, vmax * 1e-5),
                cmap="plasma",
                norm=LogNorm(vmin=vmax * 1e-5, vmax=vmax),
            )
            if col == 0:
                ax.set_aspect("equal")
            ax.set_title(f"{coords.get(name).label}\n{title}", fontweight="bold")
            ax.set_xlabel(f"{labels[h]} (mm)")
            ax.set_ylabel(f"{labels[v]} (mm)")
            fig.colorbar(hist, ax=ax, label="leadott energia (GeV, log)")
    fig.suptitle(
        "Koordináta-rendszerek — az összes esemény energiával súlyozott vetületei", fontsize=15
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Coordinate overview saved: {out_path}")
    show_png(out_path)


def _shower_origin(x, y, z, e):
    """Energy-weighted centroid of the particle's first (lowest-z) layer, absolute frame."""
    first = z == z.min()
    w = e[first] if e[first].sum() > 0 else None
    return np.array(
        [np.average(x[first], weights=w), np.average(y[first], weights=w), float(z.min())]
    )


def pick_events(df, n_events=4, seed=0):
    """Overlapping combined events (overlap >= 20 %) with many hits, reproducibly."""
    counts = df.groupby("event_number").size()
    pool = counts[counts > counts.median()].index.to_numpy()
    if "overlap" in df.columns:
        overlap = df.groupby("event_number")["overlap"].first()
        rich = overlap.index[overlap >= 20].intersection(pool)
        pool = rich.to_numpy() if len(rich) >= n_events else pool
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(pool, size=min(n_events, len(pool)), replace=False).tolist())


def save_event_coordinate_views(df, out_path, events=None, n_events=4, seed=0):
    """One row per combined event; 3 projections for each available coordinate system."""
    systems = _available(df)
    events = list(events) if events is not None else pick_events(df, n_events, seed)
    sub = df[df["event_number"].isin(events)]
    groups = dict(tuple(sub.groupby("event_number")))
    n = len(events)
    fig, axes = plt.subplots(
        n, 3 * len(systems), figsize=(6.2 * len(systems) * 1.6, 4.4 * n), squeeze=False
    )
    for r, ev in enumerate(events):
        g = groups[ev]
        origin = g["particle_origin"].to_numpy()
        e = g["energy"].to_numpy(np.float64)
        q90 = max(float(np.percentile(e, 90)), 1e-12)
        sizes = 4.0 + 40.0 * np.sqrt(np.clip(e / q90, 0.0, 4.0))
        angles = {
            p: (float(g[f"incoming_theta_{p}"].iloc[0]), float(g[f"incoming_phi_{p}"].iloc[0]))
            for p in ("A", "B")
        }
        abs_xyz = [g[c].to_numpy(np.float64) for c in ("x", "y", "z")]
        for s, name in enumerate(systems):
            xyz = [g[c].to_numpy(np.float64) for c in coords.get(name).columns]
            labels = AXIS_NAMES[name]
            for col, (h, v, title) in enumerate(PROJECTIONS):
                ax = axes[r, 3 * s + col]
                for p, colour in COLOURS.items():
                    sel = (origin == p) | (origin == "A+B")
                    order = np.argsort(e[sel])
                    ax.scatter(
                        xyz[h][sel][order],
                        xyz[v][sel][order],
                        s=sizes[sel][order],
                        c=colour,
                        alpha=0.45,
                        linewidths=0,
                    )
                    theta, phi = angles[p]
                    d = np.array(
                        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
                    )
                    if name == "absolute":
                        mask = origin == p
                        o = _shower_origin(*(a[mask] for a in abs_xyz), e[mask])
                    else:
                        o = np.zeros(3)
                        if name == "local":
                            d = np.array(coords.local_from_translated(*d, theta, phi))
                    length = 2000.0
                    ax.plot(
                        [o[h], o[h] + length * d[h]],
                        [o[v], o[v] + length * d[v]],
                        color=colour,
                        ls="--",
                        lw=1.3,
                    )
                    ax.plot(o[h], o[v], marker="X", color=colour, mec="black", ms=10, ls="none")
                ax.set_xlim(*_limits(xyz[h]))
                ax.set_ylim(*_limits(xyz[v]))
                ax.set_xlabel(labels[h], fontsize=9)
                ax.set_ylabel(labels[v], fontsize=9)
                ax.tick_params(labelsize=8)
                ax.grid(True, ls="--", alpha=0.35)
                if r == 0:
                    ax.set_title(f"{coords.get(name).label.split(' (')[0]}: {title}", fontsize=10)
        overlap = g["overlap"].iloc[0] if "overlap" in g.columns else "?"
        angle_text = "\n".join(
            f"θ_{p}={np.degrees(t):.1f}° φ_{p}={np.degrees(f):.0f}°" for p, (t, f) in angles.items()
        )
        axes[r, 0].annotate(
            f"esemény {ev}\nátfedés {overlap}%\n{angle_text}",
            xy=(-0.42, 0.5),
            xycoords="axes fraction",
            ha="right",
            va="center",
            fontsize=9,
            fontweight="bold",
        )
    handles = [
        Line2D([], [], marker="o", color=COLOURS["A"], ls="none", label="A részecske hitjei"),
        Line2D([], [], marker="o", color=COLOURS["B"], ls="none", label="B részecske hitjei"),
        Line2D([], [], color="0.3", ls="--", label="beesési irány"),
        Line2D(
            [], [], marker="X", color="0.5", mec="black", ls="none", label="zápor kezdőpontja"
        ),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=11, frameon=False)
    fig.suptitle(
        "Kombinált események három koordináta-rendszerben (transzverzális és lokális: "
        "minden hit a saját részecskéje keretében)",
        fontsize=14,
    )
    fig.tight_layout(rect=(0.04, 0.03, 1.0, 0.97))
    fig.savefig(out_path, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Event coordinate views saved: {out_path}")
    show_png(out_path)
    return events


def _limits(values, pad=0.12, min_half=150.0):
    lo, hi = float(np.min(values)), float(np.max(values))
    mid, half = 0.5 * (lo + hi), max(0.5 * (hi - lo) * (1 + pad), min_half)
    return mid - half, mid + half


def save_coordinate_views(df, out_dir, events=None):
    os.makedirs(out_dir, exist_ok=True)
    save_coordinate_overview(df, os.path.join(out_dir, "coordinate_systems_overview.png"))
    return save_event_coordinate_views(
        df, os.path.join(out_dir, "coordinate_systems_events.png"), events=events
    )
