"""Predictions per second of the v3 networks for the three ways of running them (particle issue #6).

One row per network (species x readout), three panels: momentum and polar angle (showers per second) and segmentation
(pairs per second). The dots on a row: the v3 code (batches of 512 showers / 64 pairs), + the inference changes of
net3.py (2,048 / 256; three for momentum and angle, four for the segmentation), + torch.compile (the same batches); the
label: + torch.compile over the v3 code. Log scale; the second line of a tick is the time per shower (pair). One H200,
BF16, the random 32,768 test showers (8,192 pairs) of v3_speed_opt.py, whose speed_opt_<species>.json this reads.
    python lib/scripts/v3_speed_fig.py
Output: lib/readout/results/v3/figures/speed_methods.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                 # noqa: E402
from matplotlib.lines import Line2D                             # noqa: E402

RES = Path(__file__).resolve().parents[1] / "readout" / "results" / "v3"
SPECIES = ("proton", "pion", "electron")
READOUTS = (("60", "60 layers"), ("hw1", "13 ch (hw#1)"), ("epic7", "7 ch (ePIC 7)"), ("f7", "7 ch (5/10/15)"))
TASKS = (("energy", "Momentum", "showers"), ("angle", "Polar angle", "showers"), ("seg", "Segmentation", "pairs"))
# an ordinal one-hue ramp (light -> dark = later way), validated with the dataviz palette checks (--ordinal)
WAYS = (("original", "v3 code (batches of 512 showers / 64 pairs)", "#86b6ef"),
        ("fast", "+ code changes (2,048 showers / 256 pairs)", "#2a78d6"),
        ("compiled", "+ torch.compile (same batches)", "#104281"))
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
TICKS = (1e3, 2e3, 5e3, 1e4, 2e4, 5e4, 1e5, 2e5, 5e5, 1e6)


def rate_label(r):
    us = 1e6 / r
    t = f"{us:.0f} µs" if us >= 1 else f"{1e3 * us:.0f} ns"
    return f"{r / 1e3:.0f}k\n{t}" if r >= 1e3 else f"{r:.0f}\n{t}"


def main():
    data = {sp: json.loads((RES / f"speed_opt_{sp}.json").read_text()) for sp in SPECIES}
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED,
                         "ytick.color": INK2, "text.color": INK})
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 5.05), sharey=True, facecolor=SURFACE)
    rows, ylabels, heads = [], [], []
    for i, sp in enumerate(SPECIES):
        heads.append((sp, -5 * i))
        for j, (ro, name) in enumerate(READOUTS):
            rows.append((sp, ro, -5 * i - 1 - j))
            ylabels.append((-5 * i - 1 - j, name))
    for ax, (task, title, unit) in zip(axes, TASKS):
        ax.set_facecolor(SURFACE)
        lo, hi = 1e30, 0.0
        for sp, ro, y in rows:
            r = data[sp][f"{task}|{ro}"]
            vals = [r[w]["per_s"] for w, _, _ in WAYS]
            lo, hi = min(lo, *vals), max(hi, *vals)
            ax.plot([vals[0], vals[-1]], [y, y], color=AXIS, lw=1.5, solid_capstyle="round", zorder=1)
            for (w, _, col), x in zip(WAYS, vals):
                ax.plot(x, y, "o", ms=8, color=col, mec=SURFACE, mew=1.5, zorder=3)
            ax.annotate(f"{vals[-1] / vals[0]:.1f}×", (vals[-1], y), xytext=(8, 0), textcoords="offset points",
                        va="center", ha="left", fontsize=9, color=INK2)
        ax.set_xscale("log")
        ax.set_xlim(lo / 1.3, hi * 1.9)
        ticks = [t for t in TICKS if lo / 1.3 <= t <= hi * 1.9]
        ax.set_xticks(ticks, [rate_label(t) for t in ticks])
        ax.minorticks_off()
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0, labelsize=8.5)
        ax.tick_params(axis="y", length=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.set_title(f"{title}, per {unit[:-1]}", fontsize=11, loc="left", color=INK)
        ax.set_xlabel(f"{unit} per second (k = 1,000) · time per {unit[:-1]}", fontsize=9)
    axes[0].set_yticks([y for y, _ in ylabels], [n for _, n in ylabels])
    axes[0].set_ylim(-15, 0.6)
    for sp, y in heads:
        axes[0].text(-0.02, y, sp, transform=axes[0].get_yaxis_transform(), ha="right", va="center",
                     fontsize=10, fontweight="bold", color=INK)
    handles = [Line2D([], [], ls="", marker="o", ms=8, color=col, mec=SURFACE, mew=1.5, label=lab)
               for _, lab, col in WAYS]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.12, 1.0), ncol=3, frameon=False, fontsize=9.5,
               handletextpad=0.3, columnspacing=1.8)
    fig.text(0.12, 0.925, "Label: the + torch.compile rate over the v3 code. One H200, BF16; the same random 32,768 test "
             "showers (8,192 pairs); median of 3 passes.", ha="left", va="top", fontsize=9, color=INK2)
    fig.subplots_adjust(left=0.12, right=0.985, top=0.82, bottom=0.18, wspace=0.12)
    out = RES / "figures" / "speed_methods.png"
    fig.savefig(out, dpi=220, facecolor=SURFACE)   # 2,860 x 1,111 pixels: sharp on a full slide too
    print("written to", out)


if __name__ == "__main__":
    main()
