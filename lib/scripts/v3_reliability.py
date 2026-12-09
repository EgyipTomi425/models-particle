"""Where are the v3 momentum networks reliable, and what do they add to classical estimates? (test split by default)

1. reference_<split>.md / .csv and figures/reference_<split>.png: sigma68 of p̂/p - 1 of the calorimetric estimate from
   the summed visible energy (evis), gradient-boosted trees on each readout's longitudinal profile without x-y
   information (gbdt_<readout>) and the networks (v3_classic.py makes the first two); the network's gain over both
   (1 - sigma68 ratio) and the readout loss against the 60 layers of the trees and of the networks (an independent check
   of the readout comparison). Figure: sigma68 per 5 GeV/c from 5 GeV/c.
2. lowp_<split>.md: below 5 GeV/c per momentum range, for the 60-layer network: the median p̂/p, sigma68, MdAPE =
   median |p̂/p - 1|, the share of showers off by more than a factor 2 (p̂ > 2p or p̂ < p/2) and the median |p̂ - p| in
   GeV/c; with sigma68 of the trees on the 60-layer profile and the median p̂/p of the visible-energy estimate.
3. edge_<split>.md / .csv: by the distance of the shower's energy to the edge of the detector (energy-weighted mean
   over the cells of the tower's lattice distance to the nearest lattice position without a tower, outside or in the
   beam hole): for the showers at least 5 towers inside and for the rest, the share, sigma68 and factor-2 share of the
   60 layers and the readouts' loss against the 60 layers; the csv has finer distance bins.
Losses: metric / metric(60 layers) - 1 on the same showers, paired bootstrap 95 % interval.

    python lib/scripts/v3_reliability.py [--split test] [--boot 1000]
Output: lib/readout/results/v3/reliability/ and lib/readout/results/v3/figures/reference_<split>.png
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import ndimage  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_train as v  # noqa: E402

OUT = v.RES / "reliability"
CLASSIC = v.RES / "classic"
SPECIES = ("proton", "pion", "electron")
RO = ("60", "hw1", "epic7", "f7")
LAB = {"60": "60 layers", "hw1": "hw#1 (13)", "epic7": "ePIC 7", "f7": "5/10/15 (7)"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#ecebe6", "#fcfcfb"


def sigma68(x):
    q16, q84 = np.quantile(x, [0.16, 0.84])
    return (q84 - q16) / 2


def boot_loss(f, a, b, rng, n_boot):
    n = len(a)
    q = [f(b[i]) / f(a[i]) - 1 for i in (rng.integers(n, size=n) for _ in range(n_boot))]
    return f(b) / f(a) - 1, *np.percentile(q, [2.5, 97.5])


def pct(x, nd=1, sign=False):
    return f"{100 * x:+.{nd}f} %" if sign else f"{100 * x:.{nd}f} %"


def load(sp, name, split, classic=False):
    z = np.load((CLASSIC if classic else v.RES) / sp / f"energy_{name}_{split}.npz")
    return z["event_number"], z["err"], z["momentum"]


def edge_distance(sp, ids):
    """Energy-weighted mean lattice distance (towers) of the showers' cells to the nearest position without a tower."""
    cache = v.CK / f"edge_{sp}.npy"
    d = v.DATA / sp
    if cache.exists():
        return np.load(cache)[ids]
    ptr = np.load(d / "ptr.npy")
    exists = np.load(d / "exists.npy") > 0.5
    dist = ndimage.distance_transform_edt(np.pad(exists, 1))[1:-1, 1:-1]
    ix, iy, e = (np.load(d / f"{c}.npy", mmap_mode="r") for c in ("ix", "iy", "e"))
    n_sh = len(ptr) - 1
    out = np.zeros(n_sh)
    for c in range(0, n_sh, 50000):
        c1 = min(n_sh, c + 50000)
        lo, hi = ptr[c], ptr[c1]
        sh = np.repeat(np.arange(c1 - c), np.diff(ptr[c:c1 + 1]))
        ee = np.asarray(e[lo:hi], np.float64)
        dd = dist[np.asarray(ix[lo:hi], np.int64), np.asarray(iy[lo:hi], np.int64)]
        out[c:c1] = np.bincount(sh, ee * dd, c1 - c) / np.bincount(sh, ee, c1 - c)
    np.save(cache, out)
    return out[ids]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="test")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(4)
    ref_md, low_md, edge_md, ref_rows, edge_rows, low_rows, cont_rows = [], [], [], [], [], [], []
    gain_hw = 0.0
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), layout="constrained")
    for j, sp in enumerate(SPECIES):
        d = v.DATA / sp
        ev_all, split = np.load(d / "event_number.npy"), np.load(d / "split.npy")
        ids = np.flatnonzero(split == v.SPLITS[a.split])
        est = {}
        for name, classic in [("evis", True)] + [(f"gbdt_{r}", True) for r in RO] + [(r, False) for r in RO]:
            ev, err, mom = load(sp, name, a.split, classic)
            if not np.array_equal(ev, ev_all[ids]):
                raise ValueError(f"{sp} {name}: other showers or another order than the split")
            est[name] = err
        p = mom
        # 1. reference table: how much the network gains over the calorimetric references
        if j == 0:
            ref_md.append(f"\n**What the network gains over calorimetric estimates: sigma68 of p̂/p − 1 ({a.split} showers). Sum = the summed "
                          "visible energy with a calibration curve (does not depend on the readout); trees = gradient-boosted trees on the "
                          "readout's longitudinal profile (energy and cells per channel), no x-y information. Gain = 1 − σ68(network) / "
                          "σ68(reference); loss = σ68 / σ68(60 layers) − 1. Paired bootstrap 95 %.**\n")
            ref_md.append("| species | readout | σ68: sum | σ68: trees | σ68: network | network gain over the sum | network gain over the trees "
                          "| readout loss vs 60 layers: trees | readout loss vs 60 layers: network |")
            ref_md.append("|---|---|---|---|---|---|---|---|---|")
        fmt = (lambda t: "–" if t is None else f"{pct(t[0], 1, True)} [{pct(t[1], 1, True)}, {pct(t[2], 1, True)}]")
        gain = (lambda t: pct(-t[0], 1))
        for r in RO:
            g, n_ = est[f"gbdt_{r}"], est[r]
            gl = boot_loss(sigma68, est["gbdt_60"], g, rng, a.boot) if r != "60" else None
            nl = boot_loss(sigma68, est["60"], n_, rng, a.boot) if r != "60" else None
            vs_t = boot_loss(sigma68, g, n_, rng, a.boot)
            vs_s = boot_loss(sigma68, est["evis"], n_, rng, a.boot)
            ref_md.append(f"| {sp} | {LAB[r]} | {pct(sigma68(est['evis']), 2)} | {pct(sigma68(g), 2)} | {pct(sigma68(n_), 2)} | "
                          f"{gain(vs_s)} | {gain(vs_t)} | {fmt(gl)} | {fmt(nl)} |")
            gain_hw = max(gain_hw, (vs_s[2] - vs_s[1]) / 2, (vs_t[2] - vs_t[1]) / 2)
            ref_rows.append(dict(species=sp, readout=r, sigma68_sum=sigma68(est["evis"]), sigma68_gbdt=sigma68(g), sigma68_network=sigma68(n_),
                                 gain_over_sum=-vs_s[0], gain_over_gbdt=-vs_t[0], loss_gbdt=None if gl is None else gl[0],
                                 loss_network=None if nl is None else nl[0]))
        # figure: sigma68 per 5 GeV/c from 5 GeV/c
        ax = axes[j]
        x = np.arange(5, 80, 5) + 2.5
        for name, lab, col, ls in (("evis", "visible energy only", "#a3a29b", "--"), ("gbdt_60", "trees on the 60-layer profile (no x-y)", "#52514e", "-"),
                                   ("60", "network, 60 layers", "#2a78d6", "-")):
            y = [sigma68(est[name][(p >= lo) & (p < lo + 5)]) for lo in range(5, 80, 5)]
            ax.plot(x, 100 * np.array(y), color=col, ls=ls, lw=1.6, marker="o", ms=3.5, label=lab)
        ax.axvspan(70, 80, color=GRID, lw=0, zorder=0)
        ax.set_facecolor(SURF)
        for s_ in ax.spines.values():
            s_.set_color("#c3c2b7")
        ax.tick_params(colors=INK2, labelsize=8)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_title(f"{sp} ({len(ids):,} {a.split} showers)", fontsize=9, color=INK, loc="left")
        ax.set_xlim(5, 80)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("p (GeV/c), 5-GeV/c bins", fontsize=9, color=INK2)
        # 2. low momentum
        if j == 0:
            low_md.append(f"\n**Below 5 GeV/c ({a.split} showers): the 60-layer network; reference: the trees on the 60-layer profile**\n")
            low_md.append("| species | p (GeV/c) | showers | median p̂/p | σ68 | off by > 2× | median \\|p̂ − p\\| (GeV/c) "
                          "| σ68 of the trees (60-layer profile, no x-y) |")
            low_md.append("|---|---|---|---|---|---|---|---|")
        for lo, hi in ((0, 0.5), (0.5, 1), (1, 2), (2, 5)):
            m = (p >= lo) & (p < hi)
            r_ = est["60"][m] + 1
            low_rows.append(dict(species=sp, p_lo=lo, p_hi=hi, showers=int(m.sum()), response=np.median(r_), sigma68=sigma68(r_ - 1),
                                 off_by_2=np.mean((r_ > 2) | (r_ < 0.5)), mdae_gev=np.median(np.abs(r_ * p[m] - p[m])),
                                 sigma68_gbdt=sigma68(est["gbdt_60"][m])))
            low_md.append(f"| {sp} | {lo}–{hi} | {int(m.sum()):,} | {np.median(r_):.3f} | {pct(sigma68(r_ - 1))} | "
                          f"{pct(np.mean((r_ > 2) | (r_ < 0.5)))} | {np.median(np.abs(r_ * p[m] - p[m])):.3f} | {pct(sigma68(est['gbdt_60'][m]))} |")
        # 3. distance to the detector edge
        dist = edge_distance(sp, ids)
        for lo, hi in ((0, 2), (2, 3), (3, 5), (5, 1e9)):
            m = (dist >= lo) & (dist < hi)
            e_ = est["60"][m]
            edge_rows.append(dict(species=sp, distance_lo=lo, distance_hi=hi, share=m.mean(), sigma68=sigma68(e_),
                                  mdape=np.median(np.abs(e_)), off_by_2=np.mean((e_ > 1) | (e_ < -0.5))))
        if j == 0:
            edge_md.append(f"\n**Contained showers (energy ≥ 5 towers from the detector edge) and the rest ({a.split}). "
                           "Loss = σ68 / σ68(60 layers) − 1 on the same showers, paired bootstrap 95 %**\n")
            edge_md.append("| species | showers | share | σ68, 60 layers | off by > 2×, 60 layers | loss: hw#1 (13) | loss: ePIC 7 | loss: 5/10/15 (7) |")
            edge_md.append("|---|---|---|---|---|---|---|---|")
        inside = dist >= 5
        for name, m in (("energy ≥ 5 towers inside", inside), ("energy < 5 towers from the edge", ~inside)):
            cells = []
            for r in ("hw1", "epic7", "f7"):
                t = boot_loss(sigma68, est["60"][m], est[r][m], rng, a.boot)
                cells.append(f"{pct(t[0], 1, True)} [{pct(t[1], 1, True)}, {pct(t[2], 1, True)}]")
                cont_rows.append(dict(species=sp, group="contained" if name.startswith("energy ≥") else "edge", readout=r, loss=t[0], lo=t[1], hi=t[2]))
            e_ = est["60"][m]
            cont_rows.append(dict(species=sp, group="contained" if name.startswith("energy ≥") else "edge", readout="60", share=m.mean(),
                                  sigma68=sigma68(e_), off_by_2=np.mean((e_ > 1) | (e_ < -0.5))))
            edge_md.append(f"| {sp} | {name} | {pct(m.mean())} | {pct(sigma68(e_), 2)} | {pct(np.mean((e_ > 1) | (e_ < -0.5)), 2)} | "
                           + " | ".join(cells) + " |")
    axes[0].set_ylabel("σ68 of p̂/p − 1 (%)", fontsize=9, color=INK2)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle(f"Momentum resolution: calorimetric estimates and the network ({a.split}); shaded: edge of the training range",
                 fontsize=10, color=INK, x=0.01, ha="left")
    (v.RES / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(v.RES / "figures" / f"reference_{a.split}.png", dpi=110, facecolor=SURF)
    plt.close(fig)
    (OUT / f"reference_{a.split}.md").write_text("\n".join(ref_md) + "\n")
    pd.DataFrame(ref_rows).to_csv(OUT / f"reference_{a.split}.csv", index=False, float_format="%.6g")
    (OUT / f"lowp_{a.split}.md").write_text("\n".join(low_md) + "\n")
    ref_md.append(f"\n95 % intervals of the gains are within ±{100 * gain_hw:.1f} percentage points.")
    (OUT / f"edge_{a.split}.md").write_text("\n".join(edge_md) + "\n")
    pd.DataFrame(edge_rows).to_csv(OUT / f"edge_{a.split}.csv", index=False, float_format="%.6g")
    pd.DataFrame(cont_rows).to_csv(OUT / f"edge_losses_{a.split}.csv", index=False, float_format="%.6g")
    pd.DataFrame(low_rows).to_csv(OUT / f"lowp_{a.split}.csv", index=False, float_format="%.6g")
    print("\n".join(ref_md + low_md + edge_md))


if __name__ == "__main__":
    main()
