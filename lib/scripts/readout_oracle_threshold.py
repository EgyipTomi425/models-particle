"""Particle issue #3: the overlap oracle with a readout threshold on every channel.

A readout channel of a tower sums the light of its layers, and a real readout sees it only above a threshold T. With a
threshold, the energy that cannot be attributed to A or B in a readout cell (tower x channel) is
    min(E_A, E_B)   if E_A + E_B >= T   (mixed, as in the oracle without threshold)
    E_A + E_B       otherwise           (not read out at all),
summed over all towers (not only the shared ones) and divided by the event energy. The cost is still additive over the
channels, so the dynamic programme gives the exact optimum for every number of channels C. T = 0 reproduces the
oracle of step 1. T is given in MIP; 1 MIP = the most probable cell energy of the muon pairs (0.675 MeV).

    python lib/scripts/readout_oracle_threshold.py [--datasets ...] [--mip 0.675e-3]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))

from lib.readout import partitions as pt  # noqa: E402
from lib.readout import showers as sh  # noqa: E402

CACHE = HERE.parents[1] / "cache"
RES = HERE.parents[1] / "readout" / "results" / "oracle_threshold"
L = 60
THRESHOLDS = (0.0, 0.1, 0.25, 0.5, 1.0)


def columns(c):
    """Per tower of every event: E_A and E_B per layer (all towers), the event of each tower, E_tot per event."""
    M = len(c["ptr"]) - 1
    ev = np.repeat(np.arange(M), np.diff(c["ptr"]))
    key = (ev * 128 + c["ix"].astype(np.int64)) * 128 + c["iy"].astype(np.int64)
    uk, col = np.unique(key, return_inverse=True)
    EA = np.zeros((len(uk), L))
    EB = np.zeros((len(uk), L))
    np.add.at(EA, (col, c["k"].astype(np.int64)), c["ea"])
    np.add.at(EB, (col, c["k"].astype(np.int64)), c["eb"])
    return EA, EB, uk // (128 * 128), c["E_tot"]


def pair_cells(d, pairs):
    """Cells of A+B pairs of single showers (rows of A with E_B = 0 and rows of B with E_A = 0), sorted by pair."""
    ptr = d["ptr"]
    rows, ev, side = [], [], []
    for s_, col in ((0, 0), (1, 1)):
        r = [np.arange(ptr[i], ptr[i + 1]) for i in pairs[:, col]]
        rows.append(np.concatenate(r))
        ev.append(np.repeat(np.arange(len(pairs)), [len(x) for x in r]))
        side.append(np.full(len(rows[-1]), s_))
    rows, ev, side = np.concatenate(rows), np.concatenate(ev), np.concatenate(side)
    order = np.argsort(ev, kind="stable")
    rows, ev, side = rows[order], ev[order], side[order]
    e = d["e"][rows].astype(np.float64)
    return dict(ptr=np.concatenate([[0], np.cumsum(np.bincount(ev, minlength=len(pairs)))]), ix=d["ix"][rows], iy=d["iy"][rows],
                k=d["k"][rows], ea=np.where(side == 0, e, 0.0), eb=np.where(side == 1, e, 0.0),
                E_tot=np.bincount(ev, weights=e, minlength=len(pairs)))


def pairs_mode(particle, mip, device="cuda"):
    """The threshold oracle on the 0-80 GeV/c pairs of scripts/readout_oracle_pairs.py, per momentum range."""
    d = dict(np.load(CACHE / f"readout_single_{particle}_k0.05.npz"))
    src = HERE.parents[1] / "readout" / "results" / f"oracle_pairs_{particle}"
    combined = {"proton": "combined_20k_v3_coords", "pion": "combined_20k_v3_coords_pion"}[particle]
    W_comb = np.load(CACHE / f"readout_{combined}.npz")["Wm"].mean(0)
    _, _, flat = pt.intervals(L)
    rows, curves, Ws = [], {}, {}
    for rname in ("0-20", "20-40", "40-80", "0-80"):
        z = np.load(src / f"pairs_{rname}.npz")
        c = pair_cells(d, z["pairs"])
        EA, EB, col_ev, E_tot = columns(c)
        W0 = None
        for t in THRESHOLDS:
            parts = costs(EA, EB, col_ev, E_tot, t * mip, dev=device)
            Wmix, Wlost = parts["mixed"].mean(0), parts["lost"].mean(0)
            W = Wmix + Wlost
            Ws[f"{rname}|{t}"] = W
            if t == 0:
                W0 = W
            dp = pt.optimal_partitions(W, L, L)
            curves[f"{rname}|{t}"] = {C: v[0] for C, v in dp.items()}
            best_C = min(dp, key=lambda C: dp[C][0])
            named = {"every layer (C = 60)": np.arange(L + 1),
                     "optimum of the combined set": pt.optimal_partitions(W_comb, L, 13)[13][1],
                     "optimum of these pairs without threshold": pt.optimal_partitions(W0, L, 13)[13][1],
                     "optimum of these pairs without threshold, widths <= 15": pt.optimal_partitions(W0, L, 13, allowed_widths=range(1, 16))[13][1],
                     "optimum of these pairs without threshold, widths <= 8": pt.optimal_partitions(W0, L, 13, allowed_widths=range(1, 9))[13][1],
                     "near uniform": pt.near_uniform(L, 13), "ePIC readout, 7 segments": pt.cuts_from_widths([5, 5, 10, 10, 10, 10, 10]),
                     "optimum at this threshold (C = 13)": dp[13][1]}
            for lab, cuts in named.items():
                idx = flat[cuts[:-1], cuts[1:]]
                rows.append(dict(range=rname, threshold_mip=t, partition=lab, C=len(cuts) - 1, widths=" ".join(map(str, np.diff(cuts))),
                                 cost=W[idx].sum(), mixed=Wmix[idx].sum(), lost=Wlost[idx].sum(), best_C=best_C, best_cost=dp[best_C][0]))
            print(f"{particle} pairs {rname} GeV/c, T = {t} MIP: best C = {best_C} ({dp[best_C][0]:.4f}); C = 13 optimum "
                  f"{' '.join(map(str, np.diff(dp[13][1])))} ({dp[13][0]:.4f}); combined-set optimum "
                  f"{W[flat[named['optimum of the combined set'][:-1], named['optimum of the combined set'][1:]]].sum():.4f}; "
                  f"W<=15 {W[flat[named[list(named)[3]][:-1], named[list(named)[3]][1:]]].sum():.4f}; C = 60 "
                  f"{W[flat[np.arange(L), np.arange(1, L + 1)]].sum():.4f}", flush=True)
    out = RES / f"pairs_{particle}"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "partitions.csv", index=False, float_format="%.6g")
    (out / "cost_vs_C.json").write_text(json.dumps(curves))
    np.savez(out / "W_mean.npz", **{k.replace("|", "__"): v for k, v in Ws.items()})


def costs(EA, EB, col_ev, E_tot, T, chunk=40_000, dev="cuda"):
    """(M, 1830) per-event interval costs with threshold T (GeV) and their split into mixed and lost energy."""
    I, J, _ = pt.intervals(L)
    I, J = torch.as_tensor(I, device=dev), torch.as_tensor(J, device=dev)
    M = len(E_tot)
    out = {k: torch.zeros((M, len(I)), dtype=torch.float64, device=dev) for k in ("mixed", "lost")}
    for s in range(0, len(EA), chunk):
        a = torch.as_tensor(EA[s:s + chunk], device=dev)
        b = torch.as_tensor(EB[s:s + chunk], device=dev)
        pa = torch.cat([torch.zeros_like(a[:, :1]), a.cumsum(1)], 1)
        pb = torch.cat([torch.zeros_like(b[:, :1]), b.cumsum(1)], 1)
        sa, sb = (pa[:, J] - pa[:, I]).clamp_min(0), (pb[:, J] - pb[:, I]).clamp_min(0)
        e = sa + sb
        seen = e >= T if T > 0 else torch.ones_like(e, dtype=torch.bool)
        ce = torch.as_tensor(col_ev[s:s + chunk], device=dev)
        out["mixed"].index_add_(0, ce, torch.where(seen, torch.minimum(sa, sb), torch.zeros_like(e)))
        out["lost"].index_add_(0, ce, torch.where(seen, torch.zeros_like(e), e))
    inv = torch.as_tensor(1.0 / E_tot, device=dev)[:, None]
    return {k: (v * inv).cpu().numpy() for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--datasets", nargs="+", default=["combined_20k_v3_coords", "combined_20k_v3_coords_pion"])
    ap.add_argument("--mip", type=float, default=0.675e-3, help="1 MIP in GeV")
    ap.add_argument("--pairs-from", default=None, help="particle: use the 0-80 GeV/c pairs of readout_oracle_pairs.py instead")
    ap.add_argument("--device", default="cuda", help="cuda or cpu (cpu when the GPU is busy)")
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    if a.pairs_from:
        pairs_mode(a.pairs_from, a.mip, a.device)
        return
    rows, curves, Ws_comb = [], {}, {}
    for name in a.datasets:
        c = dict(np.load(CACHE / f"readout_cells_{name}.npz"))
        _, sa, sb = sh.event_showers(name)
        split, _ = sh.grouped_split(sa, sb, cls=np.minimum(c["overlap"], 40))
        tv = split < 2
        EA, EB, col_ev, E_tot = columns(c)
        z = np.load(CACHE / f"readout_{name}.npz")
        W0_ref = z["Wm"][np.searchsorted(z["event_number"], c["event_number"])][tv].mean(0)
        _, _, flat = pt.intervals(L)
        for t in THRESHOLDS:
            parts = costs(EA, EB, col_ev, E_tot, t * a.mip, dev=a.device)
            Wmix, Wlost = parts["mixed"][tv].mean(0), parts["lost"][tv].mean(0)
            W = Wmix + Wlost
            Ws_comb[f"{name}__{t}"] = W
            if t == 0:
                d = np.abs(W - W0_ref).max()
                if d > 1e-12:
                    raise ValueError(f"T = 0 differs from the step-1 oracle by {d}")
            dp = pt.optimal_partitions(W, L, L)
            curves[f"{name}|{t}"] = {C: v[0] for C, v in dp.items()}
            named = {"every layer (C = 60)": np.arange(L + 1),
                     "optimum without threshold": pt.optimal_partitions(W0_ref, L, 13)[13][1],
                     "optimum without threshold, widths <= 6": pt.optimal_partitions(W0_ref, L, 13, allowed_widths=range(1, 7))[13][1],
                     "optimum without threshold, widths <= 15": pt.optimal_partitions(W0_ref, L, 13, allowed_widths=range(1, 16))[13][1],
                     "near uniform": pt.near_uniform(L, 13), "ePIC readout, 7 segments": pt.cuts_from_widths([5, 5, 10, 10, 10, 10, 10]),
                     "optimum at this threshold (C = 13)": dp[13][1]}
            best_C = min(dp, key=lambda C: dp[C][0])
            for lab, cuts in named.items():
                idx = flat[cuts[:-1], cuts[1:]]
                rows.append(dict(dataset=name, threshold_mip=t, partition=lab, C=len(cuts) - 1, widths=" ".join(map(str, np.diff(cuts))),
                                 cost=W[idx].sum(), mixed=Wmix[idx].sum(), lost=Wlost[idx].sum()))
            print(f"{name} T = {t} MIP: best C = {best_C} (cost {dp[best_C][0]:.4f}); C = 13 optimum {' '.join(map(str, np.diff(dp[13][1])))} "
                  f"cost {dp[13][0]:.4f}; C = 60 cost {W[flat[np.arange(L), np.arange(1, L + 1)]].sum():.4f}", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(RES / "partitions.csv", index=False, float_format="%.6g")
    (RES / "cost_vs_C.json").write_text(json.dumps(curves))
    np.savez(RES / "W_mean_train_val.npz", **Ws_comb)
    figure(curves, a.datasets)


def figure(curves, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    cols = ["#0072B2", "#56B4E9", "#009E73", "#E69F00", "#D55E00"]
    fig, axs = plt.subplots(1, len(names), figsize=(5.5 * len(names), 4), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, name in zip(axs, names):
        for col, t in zip(cols, THRESHOLDS):
            cv = curves[f"{name}|{t}"]
            Cs = sorted(cv, key=int)
            ax.plot([int(C) for C in Cs], [cv[C] for C in Cs], color=col, lw=1.6, label=f"threshold {t} MIP")
        ax.axvline(13, color="0.75", lw=1, ls=":")
        ax.set(xlabel="number of channels C (optimal partition)", title=name, xlim=(1, 60))
    axs[0].set_ylabel("energy mixed or below threshold / event energy")
    axs[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(RES / "cost_vs_C.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
