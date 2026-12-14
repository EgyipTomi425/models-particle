"""The v3 momentum networks on top of the calorimetric calibration of Robi's notebook (particle issue #6).

Robi's notebook /home/user/robi/analysis/calibration-v3.ipynb calibrates the visible energy sum per particle:
per 1-GeV/c bin a core Gauss fit of rho = E_vis / E_true, a weighted linear fit mu_vis = a E + b, E_reco = (E_vis - b) / a
(where the notebook finds the linear fit not usable, protons, E_reco = E_vis / the core response of the true-momentum bin),
and shows r = E_reco / E_true per bin with its core Gauss. This script runs that calibration with the notebook's own
functions (its cell 9 is executed unchanged; nothing in Robi's folder is written), on his event table
(outputs/cache/*.events.parquet: E_vis, E_true per event of the 2M samples), and puts the v3 network's p̂/p on the
same plots, for the test showers (the network never saw them).

- figure calib_overlay_<species>.png: r per 1-GeV/c bin for selected bins, calibrated sum against the networks
  (60 layers and hw#1), with the sum's core Gauss; log scale, so the tails are visible;
- figure calib_tails.png: per 1-GeV/c bin, the share of showers outside the sum's core +-3 sigma window
  (the same window for both estimators), low side and high side, and the core sigma / mu of each;
- calib_tails.csv: the numbers behind it;
- calib_overcomp.csv: the network's upper tail (which showers; the median sum response of them) and the network's
  p/p_true for showers whose calibrated sum saw only a small part of the momentum (10/50/90 % quantiles);
- calib_tails_edge.csv: where the sum's low tail comes from: the share below the sum's core -3 sigma for showers whose
  energy lies within 5 towers of the detector edge (energy-weighted distance to the nearest position without a tower,
  as v3_reliability.py) and the rest, for the sum, the gradient-boosted trees on the longitudinal profile without x-y
  information (v3_classic.py, 60 layers), the same trees that also get the shower's position (v3_classic.py
  --with-position: energy-weighted x, y, radius, transverse rms, edge distance, theta_geo) and the 60-layer network.

    python lib/scripts/v3_calib_overlay.py [--species proton pion electron]
Output: lib/readout/results/v3/figures/calib_overlay_<species>.png, calib_tails.png, lib/readout/results/v3/calib_tails.csv,
calib_tails_edge.csv
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_train as v  # noqa: E402

ROBI = Path("/home/user/robi")
NOTEBOOK = ROBI / "analysis" / "calibration-v3.ipynb"
CACHE = ROBI / "outputs" / "cache" / "{sp}_standalone_N2000000_M0_80GeV_reg_balanced_r1.csv.events.parquet"
SHOW_BINS = (2, 4, 6, 11, 21, 41, 61, 80)          # upper edges of the shown 1-GeV/c bins
COL = {"sum": "#2a78d6", "60": "#eb6834", "hw1": "#1baf7a"}
LAB = {"sum": "calibrated energy sum", "60": "network, 60 layers", "hw1": "network, hw#1 (13 channels)"}


def robi_functions():
    """Cell 9 of Robi's notebook (core_gauss_fit, build_events, raw_response_table, calibrate_linear, ...), unchanged."""
    import types

    from scipy.optimize import curve_fit
    sys.path.insert(0, str(ROBI))
    import core                                     # Robi's module (read only)
    nb = json.loads(NOTEBOOK.read_text())
    src = "".join(nb["cells"][9]["source"])
    if "def calibrate_linear" not in src or "def core_gauss_fit" not in src:
        raise SystemExit("cell 9 of the notebook is not the calibration cell any more")
    g = dict(core=core, curve_fit=curve_fit, E_MIN=1, E_MAX=80, USE_KINETIC_ENERGY=False)
    exec(compile(src, f"{NOTEBOOK}:cell9", "exec"), g)
    return types.SimpleNamespace(**g)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--species", nargs="+", default=["proton", "pion", "electron"])
    a = ap.parse_args()
    R = robi_functions()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, data, calib_text, erows, orows = [], {}, {}, [], []
    for sp in a.species:
        ev = R.build_events(pd.read_parquet(str(CACHE).format(sp=sp)).set_index("event_number"), sp)
        raw = R.raw_response_table(ev)
        cal = R.calibrate_linear(raw)
        if cal["calib_ok"]:                         # as analyse_point of the notebook
            ev["r"] = ((ev.E_vis - cal["b"]) / cal["a"]) / ev.E_true
        else:                                       # the notebook's fallback: the response of the true-momentum bin
            ev["r"] = (ev.E_vis / raw.mu.reindex(ev.bin).values) / ev.E_true
        calib_text[sp] = (f"linear, a = {cal['a']:.5f}, b = {cal['b']:.4f} GeV" if cal["calib_ok"] else
                          "per-bin response of the true-momentum bin (the notebook's fallback)")
        nets = {}
        for ro in ("60", "hw1"):
            z = np.load(v.RES / sp / f"energy_{ro}_test.npz")
            nets[ro] = pd.Series(np.exp(z["out"]) / z["truth"], index=z["event_number"])
            truth = pd.Series(z["truth"], index=z["event_number"])
        truth = truth[(truth >= 1) & (truth < 80)]          # the notebook's range, 1-80 GeV/c
        common = ev.index.intersection(truth.index)
        dev = np.abs(ev.loc[common, "E_true"].values - truth.loc[common].values).max()
        if len(common) != len(truth) or dev > 1e-4:
            raise SystemExit(f"{sp}: the test showers are not in the event table ({len(common)} of {len(truth)}, max |dE| {dev:.1e})")
        t = ev.loc[common].copy()
        for ro in nets:
            t[f"r_{ro}"] = nets[ro].loc[common].values
        data[sp] = t
        g = np.load(v.RES / "classic" / sp / "energy_gbdt_60_test.npz")
        tree = pd.Series(np.exp(g["out"]) / g["truth"], index=g["event_number"])
        gx = np.load(v.RES / "classic" / sp / "energy_gbdtxy_60_test.npz")        # v3_classic.py --with-position
        treexy = pd.Series(np.exp(gx["out"]) / gx["truth"], index=gx["event_number"])
        allev = np.load(v.DATA / sp / "event_number.npy")
        edge = pd.Series(np.load(v.CK / f"edge_{sp}.npy")[np.searchsorted(allev, t.index.values)], index=t.index)
        low = t.bin.map({k: (lambda q: q["mu"] - 3 * q["sigma"])(R.core_gauss_fit(s_.r.values)) for k, s_ in t.groupby("bin")})
        for gname, m in (("all", np.ones(len(t), bool)), ("edge < 5 towers", (edge < 5).values), ("edge >= 5 towers", (edge >= 5).values)):
            erows.append(dict(species=sp, group=gname, showers=int(m.sum()), sum_below=float(np.mean(t.r.values[m] < low.values[m])),
                              trees_below=float(np.mean(tree.loc[t.index].values[m] < low.values[m])),
                              trees_position_below=float(np.mean(treexy.loc[t.index].values[m] < low.values[m])),
                              network_below=float(np.mean(t.r_60.values[m] < low.values[m])),
                              share_of_sum_tail=float(np.mean(m[t.r.values < low.values]))))
        # the network's upper tail: which showers, and the network's answer for showers whose sum saw little energy
        high = t.bin.map({k: (lambda q: q["mu"] + 3 * q["sigma"])(R.core_gauss_fit(s_.r.values)) for k, s_ in t.groupby("bin")})
        p_true = t.E_true.values
        for gname, m in (("network above the sum's core +3 sigma", t.r_60.values > high.values), ("network p/p_true > 1.5", t.r_60.values > 1.5)):
            orows.append(dict(species=sp, group=gname, showers=int(m.sum()), share=float(m.mean()), near_edge=float(np.mean(edge.values[m] < 5)),
                              median_sum_r=float(np.median(t.r.values[m])), q10=np.nan, q50=np.nan, q90=np.nan, above_1_2=np.nan))
        for lo_, hi_ in ((0, 0.3), (0.3, 0.6), (0.6, 0.8)):
            m = (t.r.values >= lo_) & (t.r.values < hi_) & (p_true >= 20)
            q10, q50, q90 = np.quantile(t.r_60.values[m], [0.1, 0.5, 0.9])
            orows.append(dict(species=sp, group=f"p >= 20 GeV/c, sum r in [{lo_}, {hi_})", showers=int(m.sum()), share=float(m.mean()),
                              near_edge=float(np.mean(edge.values[m] < 5)), median_sum_r=float(np.median(t.r.values[m])),
                              q10=q10, q50=q50, q90=q90, above_1_2=float(np.mean(t.r_60.values[m] > 1.2))))
        print(f"{sp}: calibration {calib_text[sp]} (notebook, all {len(ev):,} events); "
              f"{len(t):,} test showers in 1-80 GeV/c", flush=True)
        for k in range(1, 80):
            s = t[t.bin == k]
            g = R.core_gauss_fit(s.r.values)
            lo, hi = g["mu"] - 3 * g["sigma"], g["mu"] + 3 * g["sigma"]
            row = dict(species=sp, E_low=k, E_high=k + 1, n=len(s), sum_mu=g["mu"], sum_sigma=g["sigma"])
            for name, col in (("sum", "r"), ("60", "r_60"), ("hw1", "r_hw1")):
                x = s[col].values
                gg = R.core_gauss_fit(x)
                row.update({f"{name}_low_tail": np.mean(x < lo), f"{name}_high_tail": np.mean(x > hi),
                            f"{name}_core_res": gg["sigma"] / gg["mu"]})
            rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(v.RES / "calib_tails.csv", index=False, float_format="%.6g")
    pd.DataFrame(orows).to_csv(v.RES / "calib_overcomp.csv", index=False, float_format="%.6g")
    et = pd.DataFrame(erows)
    et.to_csv(v.RES / "calib_tails_edge.csv", index=False, float_format="%.6g")
    print(et.to_string(index=False))

    edges = np.linspace(0, 2, 101)
    for sp, t in data.items():
        fig, axes = plt.subplots(2, 4, figsize=(17, 7.5), sharex=True, constrained_layout=True)
        for ax, hi_e in zip(axes.flat, SHOW_BINS):
            s = t[t.bin == hi_e - 1]
            top = 0
            for name, col in (("sum", "r"), ("60", "r_60"), ("hw1", "r_hw1")):
                h, _, _ = ax.hist(np.clip(s[col].values, 0, 2 - 1e-9), bins=edges, histtype="step", lw=1.6, color=COL[name], label=LAB[name])
                top = max(top, h.max())
            g = R.core_gauss_fit(s.r.values)
            xx = np.linspace(0, 2, 400)
            bw = edges[1] - edges[0]
            n_core = np.sum(np.abs(s.r.values - g["mu"]) < 2 * g["sigma"])
            A = n_core * bw / (g["sigma"] * np.sqrt(2 * np.pi) * 0.9545)
            ax.plot(xx, A * np.exp(-0.5 * ((xx - g["mu"]) / g["sigma"]) ** 2), color=COL["sum"], ls="--", lw=1.1)
            r = tab[(tab.species == sp) & (tab.E_high == hi_e)].iloc[0]
            ax.set_yscale("log")
            ax.set_ylim(0.8, 3 * top)
            ax.set_title(f"{hi_e - 1}–{hi_e} GeV/c ({len(s):,} test showers)", fontsize=10)
            ax.text(0.02, 0.97, f"outside the sum's core ±3σ:\nsum {100 * (r.sum_low_tail + r.sum_high_tail):.1f} %, "
                    f"network {100 * (r['60_low_tail'] + r['60_high_tail']):.1f} %", transform=ax.transAxes, va="top", fontsize=8)
            ax.grid(alpha=0.25)
        for ax in axes[-1]:
            ax.set_xlabel("E_reco / E_true  (network: p̂ / p)")
        for ax in axes[:, 0]:
            ax.set_ylabel("showers per bin (log)")
        axes.flat[0].legend(fontsize=8, loc="center left")
        fig.suptitle(f"{sp}: the calibrated energy sum (Robi's calibration-v3 notebook, core Gauss dashed) and the v3 networks, "
                     "the same test showers; entries outside 0–2 in the edge bins", fontsize=11)
        fig.savefig(v.RES / "figures" / f"calib_overlay_{sp}.png", dpi=110)
        plt.close(fig)

    fig, axes = plt.subplots(2, len(data), figsize=(7 * len(data), 8), sharex=True, constrained_layout=True, squeeze=False)
    for j, sp in enumerate(data):
        q = tab[tab.species == sp]
        E = 0.5 * (q.E_low + q.E_high)
        ax = axes[0, j]
        for name in ("sum", "60", "hw1"):
            ax.plot(E, 100 * q[f"{name}_low_tail"], color=COL[name], lw=1.8, label=f"{LAB[name]}: below")
            ax.plot(E, 100 * q[f"{name}_high_tail"], color=COL[name], lw=1.2, ls=":", label=f"{LAB[name]}: above")
        ax.set_ylabel("showers outside the sum's core ±3σ (%)")
        ax.set_title(f"{sp}: tails (the same window for every estimator)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
        ax = axes[1, j]
        for name in ("sum", "60", "hw1"):
            ax.plot(E, 100 * q[f"{name}_core_res"], color=COL[name], lw=1.8, label=LAB[name])
        ax.set_ylabel("core Gauss σ / μ (%)")
        ax.set_xlabel("true momentum (GeV/c)")
        ax.set_title(f"{sp}: core width (each estimator's own core Gauss)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.savefig(v.RES / "figures" / "calib_tails.png", dpi=110)
    plt.close(fig)
    for sp in data:
        q = tab[tab.species == sp]
        w = q.n.values
        f = lambda c: 100 * np.average(q[c].values, weights=w)  # noqa: E731
        print(f"{sp}: outside the sum's core ±3σ, all bins: sum {f('sum_low_tail'):.2f} % below / {f('sum_high_tail'):.2f} % above; "
              f"network 60 {f('60_low_tail'):.2f} / {f('60_high_tail'):.2f} %; hw#1 {f('hw1_low_tail'):.2f} / {f('hw1_high_tail'):.2f} %")


if __name__ == "__main__":
    main()
