"""Layer-profile figures of the v3 Shap-CAM (lib/readout/results/v3/shapcam/*.npz, v3_shapcam.py).

profiles_<task>.png: per species one panel, the share of sum |phi| per layer for the four readouts (step lines; a
channel's share spread evenly over its layers) and the energy share of the same events (dashed).
signed_<task>.png: rows = species, columns = readouts; positive share up (red), negative down (blue).
momentum_<task>_<species>.png (seg, energy; end of the report): a panel per 10-GeV/c momentum bin with the |phi| share
per layer of the 60-layer network and the energy share of the same events, and the shares of layers 40-59. For pairs
the momentum is the mean of the two showers.
back_<task>.png (seg, energy): the share of layers 40-59 in sum |phi| per 10-GeV/c momentum bin for the four readouts,
with the energy share of these layers (dashed).

    python lib/scripts/v3_figures.py
Output: lib/readout/results/v3/figures/
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LIB = Path(__file__).resolve().parents[1]
SRC = LIB / "readout" / "results" / "v3" / "shapcam"
OUT = LIB / "readout" / "results" / "v3" / "figures"
READOUTS = [("60", "60 layers", "#2a78d6"), ("hw1", "hw#1 (13)", "#eb6834"), ("epic7", "ePIC 7", "#1baf7a"), ("f7", "5/10/15 (7)", "#6250d6")]
SPECIES = ("proton", "pion", "electron")
TASK = {"seg": "Segmentation (cells as players, exact)", "energy": "Momentum (channels as players)", "angle": "Polar angle (channels as players)"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#ecebe6"
MIN_EVENTS = 200


def style(ax, title=None):
    ax.set_facecolor("#fcfcfb")
    for s in ax.spines.values():
        s.set_color("#c3c2b7")
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    if title:
        ax.set_title(title, fontsize=9, color=INK, loc="left")


def momentum_figure(task, src, out):
    """Per species one figure: a panel per 10-GeV/c momentum bin with the |phi| share per layer of the 60-layer network
    and the energy share of the same events (dashed)."""
    L = np.arange(60)
    for sp in SPECIES:
        f = src / f"{sp}_{task}_60.npz"
        if not f.exists():
            continue
        d = np.load(f)
        if "abs_by_momentum" not in d.files:
            continue
        nb = d["bin_events"]
        top = 100 * max(d["abs_by_momentum"][nb >= MIN_EVENTS].max(), d["energy_by_momentum"][nb >= MIN_EVENTS].max())
        fig, axes = plt.subplots(2, 4, figsize=(11, 5.6), sharex=True, sharey=True, layout="constrained")
        for k, ax in enumerate(axes.ravel()):
            what = "pairs" if task == "seg" else "showers"
            if nb[k] < MIN_EVENTS:
                style(ax, f"{10 * k}–{10 * k + 10} GeV/c: –")
                continue
            ax.plot(L, 100 * d["energy_by_momentum"][k], color="#a3a29b", lw=1.4, ls="--", label="energy share")
            ax.step(L, 100 * d["abs_by_momentum"][k], where="mid", color="#2a78d6", lw=1.7, label="|φ| share, 60 layers")
            back = 100 * d["abs_by_momentum"][k, 40:].sum()
            eback = 100 * d["energy_by_momentum"][k, 40:].sum()
            style(ax, f"{10 * k}–{10 * k + 10} GeV/c ({int(nb[k]):,} {what})")
            ax.text(0.97, 0.95, f"layers 40–59:\n|φ| {back:.1f} %, energy {eback:.1f} %", transform=ax.transAxes, ha="right", va="top",
                    fontsize=7.5, color=INK2)
            ax.set_ylim(0, 1.08 * top)
            ax.set_xlim(-0.5, 59.5)
        for ax in axes[-1]:
            ax.set_xlabel("layer (z)", fontsize=9, color=INK2)
        for ax in axes[:, 0]:
            ax.set_ylabel("share per layer (%)", fontsize=9, color=INK2)
        h, lab = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, lab, loc="outside lower center", ncol=2, fontsize=9, frameon=False)
        mom = "mean momentum of the pair" if task == "seg" else "momentum"
        fig.suptitle(f"{TASK[task]}, {sp}: Shap-CAM per layer by {mom}, 60-layer network (test)", fontsize=10, color=INK, x=0.01, ha="left")
        fig.savefig(out / f"momentum_{task}_{sp}.png", dpi=110, facecolor="#fcfcfb")
        plt.close(fig)


def back_figure(task, src, out):
    x = np.arange(8) * 10 + 5
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5), sharey=True, layout="constrained")   # one scale: tiny shares stay tiny
    found = False
    top = 0.0
    for j, sp in enumerate(SPECIES):
        ax = axes[j]
        e_drawn = False
        for ro, lab, col in READOUTS:
            f = src / f"{sp}_{task}_{ro}.npz"
            if not f.exists():
                continue
            d = np.load(f)
            if "abs_by_momentum" not in d.files:
                continue
            found = True
            ok = d["bin_events"] >= MIN_EVENTS
            ax.plot(x[ok], 100 * d["abs_by_momentum"][ok, 40:].sum(1), color=col, lw=1.5, marker="o", ms=3.5, label=f"|φ|, {lab}")
            top = max(top, 100 * d["abs_by_momentum"][ok, 40:].sum(1).max(), 100 * d["energy_by_momentum"][ok, 40:].sum(1).max())
            if ro == "60" and not e_drawn:
                ax.plot(x[ok], 100 * d["energy_by_momentum"][ok, 40:].sum(1), color="#7a7974", lw=1.5, ls="--", label="energy")
                e_drawn = True
        style(ax, f"{sp}")
        ax.set_xlim(0, 80)
        ax.set_xticks(range(0, 81, 10))
        ax.set_xlabel("momentum (GeV/c), 10-GeV/c bins" + (", mean of the pair" if task == "seg" else ""), fontsize=8.5, color=INK2)
    axes[0].set_ylabel("share of layers 40–59 (%)", fontsize=9, color=INK2)
    axes[0].set_ylim(0, 1.08 * top if top > 0 else 1)
    if found:
        hs, ls = [], []
        for ax in axes:
            for h, lb in zip(*ax.get_legend_handles_labels()):
                if lb not in ls:
                    hs.append(h)
                    ls.append(lb)
        fig.legend(hs, ls, loc="outside lower center", ncol=5, fontsize=8.5, frameon=False)
        fig.suptitle(f"{TASK[task]}: share of the back (layers 40–59) in sum |φ| and in the energy, by momentum",
                     fontsize=10, color=INK, x=0.01, ha="left")
        fig.savefig(out / f"back_{task}.png", dpi=110, facecolor="#fcfcfb")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for task in ("seg", "energy"):
        momentum_figure(task, SRC, OUT)
        back_figure(task, SRC, OUT)
    L = np.arange(60)
    for task, ttl in TASK.items():
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), sharey=True, layout="constrained")
        found = False
        for ax, sp in zip(axes, SPECIES):
            e_plotted = False
            n_ev = []
            for ro, lab, col in READOUTS:
                f = SRC / f"{sp}_{task}_{ro}.npz"
                if not f.exists():
                    continue
                d = np.load(f)
                found = True
                n_ev.append(int(d["events"]))
                if not e_plotted:
                    ax.plot(L, d["energy"] * 100, color="#a3a29b", lw=1.4, ls="--", label="energy share")
                    e_plotted = True
                ax.step(L, d["abs"] * 100, where="mid", color=col, lw=1.8, label=f"{lab}")
            what = "pairs" if task == "seg" else "showers"
            cnt = "–" if not n_ev else f"{min(n_ev):,}" if min(n_ev) == max(n_ev) else f"{min(n_ev):,}–{max(n_ev):,}"
            style(ax, f"{sp} ({cnt} test {what})" if n_ev else f"{sp}: –")
            ax.set_xlim(-0.5, 59.5)
            ax.set_xlabel("layer (z)", fontsize=9, color=INK2)
        axes[0].set_ylabel("share of sum |φ| per layer (%)", fontsize=9, color=INK2)
        if found:
            axes[0].legend(fontsize=8, frameon=False)
        fig.suptitle(f"{ttl}: where the Shap-CAM weight lies along z", fontsize=10, color=INK, x=0.01, ha="left")
        if found:
            fig.savefig(OUT / f"profiles_{task}.png", dpi=110, facecolor="#fcfcfb")
        plt.close(fig)
        # signed
        fig, axes = plt.subplots(3, 4, figsize=(11.5, 7.8), sharex=True, sharey=True, layout="constrained")
        top = 0.0
        data = {}
        for sp in SPECIES:
            for ro, lab, _ in READOUTS:
                f = SRC / f"{sp}_{task}_{ro}.npz"
                if f.exists():
                    d = np.load(f)
                    data[sp, ro] = d
                    top = max(top, d["pos"].max(), -d["neg"].min())
        if not data:
            plt.close(fig)
            continue
        for i, sp in enumerate(SPECIES):
            for j, (ro, lab, _) in enumerate(READOUTS):
                ax = axes[i, j]
                d = data.get((sp, ro))
                if d is not None:
                    ax.fill_between(L, 0, d["pos"] * 100, step="mid", color="#e34948", alpha=0.85, lw=0, label="positive")
                    ax.fill_between(L, 0, d["neg"] * 100, step="mid", color="#3987e5", alpha=0.85, lw=0, label="negative")
                    tt = f"{sp}, {lab}: + {100 * d['pos'].sum():.0f} % / − {-100 * d['neg'].sum():.0f} %"
                else:
                    tt = f"{sp}, {lab}: –"
                ax.axhline(0, color=INK2, lw=0.6)
                style(ax, tt)
                ax.set_ylim(-top * 105, top * 105)
                if i == 2:
                    ax.set_xlabel("layer (z)", fontsize=9, color=INK2)
            axes[i, 0].set_ylabel("share per layer (%)", fontsize=9, color=INK2)
        axes[0, 0].legend(fontsize=8, frameon=False, loc="upper right")
        fig.suptitle(f"{ttl}: positive and negative Shap-CAM per layer", fontsize=10, color=INK, x=0.01, ha="left")
        fig.savefig(OUT / f"signed_{task}.png", dpi=110, facecolor="#fcfcfb")
        plt.close(fig)
    print(f"written to {OUT}")


if __name__ == "__main__":
    main()
