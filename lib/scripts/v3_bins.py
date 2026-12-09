"""Momentum accuracy per GeV/c of the v3 networks (test split by default), two figures; rows: proton, pion, electron.

bins_energy_error_<split>.png: per 1-GeV/c momentum bin of the dataset the median absolute relative error
MdAPE = median |p̂/p − 1| of the four readouts (absolute values, so over- and underestimates do not cancel; the median,
because below about 2 GeV/c a few percent of the showers get p̂ > 2p and dominate the mean, MAPE, there).
bins_energy_loss_<split>.png: the loss against the 60 layers, MdAPE / MdAPE(60 layers) − 1, with its paired bootstrap
95 % interval over the same showers; 1-GeV/c bins below 5 GeV/c, 5-GeV/c bins above (in 1-GeV/c bins the statistical
noise is as large as the differences between the readouts).
The bins below 5 GeV/c are drawn in their own narrow panels with their own y scales. Shaded: 70-80 GeV/c, the edge of
the training range; the networks never predict above about 81 GeV/c, so near 80 GeV/c the predictions are pulled
inwards (median p̂/p falls from 1.00 to 0.96 at 79-80 GeV/c in the validation split) and the errors shrink there
without being better measurements. The same happens below 0.5 GeV/c (median p̂/p 1.2-1.6).

    python lib/scripts/v3_bins.py [--split test] [--boot 1000]
Output: lib/readout/results/v3/figures/bins_energy_{error,loss}_<split>.png and lib/readout/results/v3/bins_energy_<split>.csv
(per 1-GeV/c and per 5-GeV/c bin: n, MdAPE, MAPE, 99th percentile of |p̂/p − 1|, sigma68, loss vs 60 layers in MdAPE
and its interval)
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LIB = Path(__file__).resolve().parents[1]
RES = LIB / "readout" / "results" / "v3"
READOUTS = [("60", "60 layers", "#2a78d6"), ("hw1", "hw#1 (13)", "#eb6834"), ("epic7", "ePIC 7", "#1baf7a"), ("f7", "5/10/15 (7)", "#6250d6")]
SPECIES = ("proton", "pion", "electron")
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#ecebe6", "#fcfcfb"
N_BINS, LOW, WIDE = 80, 5, 5     # 1-GeV/c bins 0..79; own panels below LOW GeV/c; loss in WIDE-GeV/c bins above
EDGE = 70                         # GeV/c: from here to 80 the predictions are pulled inwards (shaded)


def sigma68(x):
    q16, q84 = np.quantile(x, [0.16, 0.84])
    return (q84 - q16) / 2


def group_stats(g, n_groups, err, ae, ae60, rng, n_boot):
    """Per group: n, MdAPE, MAPE, 99th percentile of |p̂/p - 1|, sigma68, MdAPE / MdAPE(60 layers) - 1 and its paired
    bootstrap 95 % interval."""
    order = np.argsort(g, kind="stable")
    n = np.bincount(g, minlength=n_groups)
    edges = np.concatenate([[0], np.cumsum(n)])
    mape = np.bincount(g, weights=ae, minlength=n_groups) / np.maximum(n, 1)
    s68 = np.array([sigma68(err[order[edges[i]:edges[i + 1]]]) for i in range(n_groups)])
    med = np.array([np.median(ae[order[edges[i]:edges[i + 1]]]) for i in range(n_groups)])
    med60 = np.array([np.median(ae60[order[edges[i]:edges[i + 1]]]) for i in range(n_groups)])
    q99 = np.array([np.quantile(ae[order[edges[i]:edges[i + 1]]], 0.99) for i in range(n_groups)])
    lo, hi = np.full(n_groups, np.nan), np.full(n_groups, np.nan)
    if ae is not ae60:
        for i in range(n_groups):
            ev = order[edges[i]:edges[i + 1]]
            q = np.empty(n_boot)
            for c in range(0, n_boot, 100):     # 100 resamples at a time keeps the index matrix small
                r = rng.integers(len(ev), size=(min(100, n_boot - c), len(ev)))
                q[c:c + len(r)] = np.median(ae[ev][r], 1) / np.median(ae60[ev][r], 1) - 1
            lo[i], hi[i] = np.percentile(q, [2.5, 97.5])
    return dict(n=n, mdape=med, mape=mape, q99_abs=q99, sigma68=s68, loss=med / med60 - 1 if ae is not ae60 else np.full(n_groups, np.nan),
                lo=lo, hi=hi)


def style(ax, title=None):
    ax.set_facecolor(SURF)
    for s in ax.spines.values():
        s.set_color("#c3c2b7")
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    if title:
        ax.set_title(title, fontsize=8.5, color=INK2, loc="left")


def figure(kind, res, split, path):
    fig = plt.figure(figsize=(9.6, 8.8), layout="constrained")
    gs = fig.add_gridspec(3, 2, width_ratios=[1, 3.6])
    handles = {}
    top_l = top_r = None
    for i, sp in enumerate(SPECIES):
        axl = fig.add_subplot(gs[i, 0], sharex=top_l)
        axr = fig.add_subplot(gs[i, 1], sharex=top_r)
        top_l, top_r = top_l or axl, top_r or axr
        if sp not in res:
            style(axl), style(axr, f"{sp}: –")
            continue
        one, five, info = res[sp]["1"], res[sp]["5"], res[sp]["info"]
        x1 = np.arange(N_BINS) + 0.5
        x5 = np.arange(N_BINS // WIDE) * WIDE + WIDE / 2
        for ro, lab, col in READOUTS:
            if ro not in one or (kind == "loss" and ro == "60"):
                continue
            a, b = one[ro], five[ro]
            if kind == "error":
                axl.plot(x1[:LOW], 100 * a["mdape"][:LOW], color=col, lw=1.5, marker="o", ms=3.5)
                h, = axr.plot(x1[LOW:], 100 * a["mdape"][LOW:], color=col, lw=1.5, label=lab)
            else:
                axl.fill_between(x1[:LOW], 100 * a["lo"][:LOW], 100 * a["hi"][:LOW], color=col, alpha=0.16, lw=0)
                axl.plot(x1[:LOW], 100 * a["loss"][:LOW], color=col, lw=1.5, marker="o", ms=3.5)
                s = slice(LOW // WIDE, None)
                axr.fill_between(x5[s], 100 * b["lo"][s], 100 * b["hi"][s], color=col, alpha=0.16, lw=0)
                h, = axr.plot(x5[s], 100 * b["loss"][s], color=col, lw=1.5, marker="o", ms=4, label=lab)
            handles[lab] = h
        axr.axvspan(EDGE, N_BINS, color="#ecebe6", lw=0, zorder=0)
        if i == 0:
            axr.text((EDGE + N_BINS) / 2, 0.98, "edge of the\ntraining range", transform=axr.get_xaxis_transform(), ha="center",
                     va="top", fontsize=7.5, color=INK2)
        per = info["per_bin"]
        style(axl, f"0–{LOW} GeV/c, own scale")
        style(axr, f"{sp}: {LOW}–80 GeV/c   ({info['n']:,} {split} showers, {per} per 1-GeV/c bin)")
        if kind == "error":
            axl.set_ylim(bottom=0)
            axr.set_ylim(bottom=0)
            axl.set_ylabel(f"{sp}\nMdAPE (%)", fontsize=9, color=INK)
        else:
            for ax in (axl, axr):
                ax.axhline(0, color=INK2, lw=0.8)
            axl.set_ylabel(f"{sp}\nloss vs 60 layers (%)", fontsize=9, color=INK)
        axl.set_xlim(0, LOW)
        axl.set_xticks(range(0, LOW + 1))
        axr.set_xlim(LOW, N_BINS)
        axr.set_xticks([LOW] + list(range(10, N_BINS + 1, 10)))
        if i < len(SPECIES) - 1:
            axl.tick_params(labelbottom=False)
            axr.tick_params(labelbottom=False)
    fig.axes[-2].set_xlabel("p (GeV/c)", fontsize=9, color=INK2)
    fig.axes[-1].set_xlabel("p (GeV/c)" + ("" if kind == "error" else f", {WIDE}-GeV/c bins"), fontsize=9, color=INK2)
    fig.legend(list(handles.values()), list(handles.keys()), loc="outside lower center", ncol=4, fontsize=9, frameon=False)
    title = ("Momentum: median absolute relative error MdAPE = median |p̂/p − 1| per 1-GeV/c bin" if kind == "error" else
             "Momentum: loss against the 60 layers, MdAPE / MdAPE(60 layers) − 1; shaded: paired bootstrap 95 %")
    fig.suptitle(f"{title} ({split})", fontsize=10, color=INK, x=0.01, ha="left")
    fig.savefig(path, dpi=110, facecolor=SURF)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="test")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    rng = np.random.default_rng(3)
    (RES / "figures").mkdir(parents=True, exist_ok=True)
    res, rows = {}, []
    for sp in SPECIES:
        data = {ro: np.load(RES / sp / f"energy_{ro}_{a.split}.npz") for ro, _, _ in READOUTS
                if (RES / sp / f"energy_{ro}_{a.split}.npz").exists()}
        if "60" not in data:
            continue
        b = data["60"]["bin"].astype(np.int64)
        if b.min() < 0 or b.max() >= N_BINS:
            raise ValueError(f"{sp}: momentum bin outside 0..79")
        ae = {}
        for ro, d in data.items():
            if not np.array_equal(d["event_number"], data["60"]["event_number"]):
                raise ValueError(f"{sp} {ro}: not the same showers in the same order as the 60 layers")
            ae[ro] = np.abs(d["err"])
        n1 = np.bincount(b, minlength=N_BINS)
        res[sp] = {"1": {}, "5": {}, "info": dict(n=int(n1.sum()), per_bin=f"{int(n1.min()):,}" if n1.min() == n1.max()
                                                   else f"{int(n1.min()):,}–{int(n1.max()):,}")}
        for ro, _, _ in READOUTS:
            if ro not in data:
                continue
            for w in (1, WIDE):
                st = group_stats(b // w, N_BINS // w, data[ro]["err"], ae[ro], ae["60"], rng, a.boot)
                if abs(np.sum(st["mape"] * st["n"]) / st["n"].sum() - ae[ro].mean()) > 1e-12:     # bins cover every shower
                    raise RuntimeError("bin means do not recombine to the overall mean")
                res[sp][str(w)][ro] = st
                for i in range(N_BINS // w):
                    rows.append(dict(species=sp, readout=ro, width=w, p_lo=i * w, p_hi=(i + 1) * w, n=int(st["n"][i]),
                                     mdape=st["mdape"][i], mape=st["mape"][i], q99_abs=st["q99_abs"][i], sigma68=st["sigma68"][i], loss_rel=st["loss"][i], lo=st["lo"][i], hi=st["hi"][i]))
    for kind in ("error", "loss"):
        figure(kind, res, a.split, RES / "figures" / f"bins_energy_{kind}_{a.split}.png")
    df = pd.DataFrame(rows)
    df.to_csv(RES / f"bins_energy_{a.split}.csv", index=False, float_format="%.6g")
    for sp in res:
        t = df[(df.species == sp) & (df.width == WIDE) & (df.readout != "60")]
        piv = t.pivot(index="p_lo", columns="readout", values="loss_rel")
        print(f"{sp}: loss in MdAPE vs 60 layers (%) per 5 GeV/c from 5 GeV/c: " + " | ".join(
            f"{ro} " + " ".join(f"{100 * piv.loc[i, ro]:.0f}" for i in range(LOW, N_BINS, WIDE)) for ro in piv.columns))
    print(f"written: figures/bins_energy_error_{a.split}.png, figures/bins_energy_loss_{a.split}.png, bins_energy_{a.split}.csv")


if __name__ == "__main__":
    main()
