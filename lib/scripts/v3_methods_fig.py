"""The estimators side by side, per momentum (particle issue #6): the calibrated energy sum, the formula, the trees and the
networks, on the same test showers.

- momentum, sigma68 of p̂/p - 1: the calibrated visible-energy sum g(E_vis) (v3_classic.py), the hw#1 formula
  (the sum corrected by the distilled formula of v3_symbolic.py, its printed text evaluated), the gradient-boosted trees
  on the hw#1 longitudinal profile (gbdt_hw1, no x-y information), the hw#1 network and the 60-layer network;
- polar angle, sigma68 of theta_hat - theta (mrad): theta_geo (the angle of the energy centre seen from the interaction
  point, no network), theta_geo corrected by the hw#1 formula, the hw#1 network and the 60-layer network.
Per 5-GeV/c bin of the true momentum, and over all test showers (in the legend).

    python lib/scripts/v3_methods_fig.py
Output: lib/readout/results/v3/figures/methods_test.png, lib/readout/results/v3/methods_test.csv
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_symbolic as s  # noqa: E402
import v3_train as v  # noqa: E402

SP = ("proton", "pion", "electron")
EDGES = np.arange(0, 81, 5)
COL = {"sum": "#8a8a8a", "formula": "#2a78d6", "trees": "#6250d6", "hw1": "#eb6834", "60": "#1baf7a"}


def sigma68(x):
    q16, q84 = np.quantile(x, [0.16, 0.84])
    return (q84 - q16) / 2


def formula(sp, task, X):
    import sympy
    r = json.loads((s.OUT / f"{sp}_{task}_hw1.json").read_text())
    names = r["features"]
    if names != s.FEATURES[task]:
        raise SystemExit(f"{sp} {task}: the formula's features are not the base set")
    syms = [sympy.Symbol(n) for n in names]
    fn = sympy.lambdify(syms, sympy.sympify(r["equation_physical"], locals=dict(zip(names, syms))), "numpy")
    return np.asarray(fn(*[X[:, i] for i in range(len(names))]), np.float64) * np.ones(len(X)), r


def main():
    rows = []
    errs = {}
    for sp in SP:
        for task in ("energy", "angle"):
            t = s.load_split(sp, task, "hw1", "test")
            delta, r = formula(sp, task, t["X"])
            ev = np.load(v.RES / sp / f"{task}_hw1_test.npz")["event_number"]
            z60 = np.load(v.RES / sp / f"{task}_60_test.npz")
            if not np.array_equal(z60["event_number"], ev):
                raise SystemExit(f"{sp} {task}: the 60-layer results are not on the same showers")
            truth = t["z"]["truth"]
            p = np.load(v.RES / sp / "energy_hw1_test.npz")["truth"]                 # the true momentum of the showers
            if task == "energy":
                g = np.load(v.RES / "classic" / sp / "energy_gbdt_hw1_test.npz")
                if not np.array_equal(g["event_number"], ev):
                    raise SystemExit(f"{sp}: the trees are not on the same showers")
                e = {"sum": np.exp(t["base"]) / truth - 1, "formula": np.exp(t["base"] + delta) / truth - 1,
                     "trees": np.exp(g["out"]) / truth - 1, "hw1": np.exp(t["z"]["out"]) / truth - 1,
                     "60": np.exp(z60["out"]) / truth - 1}
            else:
                e = {"sum": (t["base"] - truth) * 1e3, "formula": (t["base"] + delta / 1e3 - truth) * 1e3,
                     "hw1": (t["z"]["out"] - truth) * 1e3, "60": (z60["out"] - truth) * 1e3}
            # the formula's test number must be the one of the distillation's output file
            if abs(sigma68(e["formula"]) - r["accuracy_vs_truth"]["formula"]) > 1e-9:
                raise SystemExit(f"{sp} {task}: the formula does not reproduce v3_symbolic.py's test sigma68")
            errs[(sp, task)] = (p, e)
            for name, x in e.items():
                rows.append(dict(species=sp, task=task, estimator=name, p_lo=0, p_hi=80, sigma68=sigma68(x), showers=len(x)))
                for lo, hi in zip(EDGES[:-1], EDGES[1:]):
                    m = (p >= lo) & (p < hi)
                    rows.append(dict(species=sp, task=task, estimator=name, p_lo=lo, p_hi=hi, sigma68=sigma68(x[m]), showers=int(m.sum())))
            print(f"{sp} {task}: " + ", ".join(f"{k} {sigma68(x) * (100 if task == 'energy' else 1):.3g}" for k, x in e.items()), flush=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(v.RES / "methods_test.csv", index=False, float_format="%.6g")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lab = {"energy": {"sum": "energy sum (calibrated)", "formula": "energy sum + formula (hw#1)", "trees": "trees, hw#1 profile",
                      "hw1": "network, hw#1 (13 ch)", "60": "network, 60 layers"},
           "angle": {"sum": "θ_geo (energy centre, no network)", "formula": "θ_geo + formula (hw#1)",
                     "hw1": "network, hw#1 (13 ch)", "60": "network, 60 layers"}}
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.6), sharex=True, constrained_layout=True)
    for j, sp in enumerate(SP):
        for i, task in enumerate(("energy", "angle")):
            ax = axes[i, j]
            q = tab[(tab.species == sp) & (tab.task == task)]
            scale = 100 if task == "energy" else 1
            for name in lab[task]:
                b = q[(q.estimator == name) & (q.p_hi - q.p_lo == 5)]
                tot = q[(q.estimator == name) & (q.p_hi - q.p_lo == 80)].sigma68.iloc[0] * scale
                ax.plot(0.5 * (b.p_lo + b.p_hi), b.sigma68 * scale, marker="o", ms=4, lw=1.8, color=COL[name],
                        label=f"{lab[task][name]}: {tot:.2f}{' %' if task == 'energy' else ' mrad'}")
            ax.set_yscale("log")
            ax.set_title(f"{sp}: {'momentum' if task == 'energy' else 'polar angle'}", fontsize=11)
            ax.set_ylabel("σ68 of p̂/p − 1 (%)" if task == "energy" else "σ68 of θ̂ − θ (mrad)")
            ax.grid(alpha=0.3, which="both")
            ax.axvspan(70, 80, color="#e8e6e0", zorder=0)
            ax.legend(fontsize=7.5, title="all test showers", title_fontsize=7.5)
            if i == 1:
                ax.set_xlabel("true momentum (GeV/c), 5-GeV/c bins")
    fig.suptitle("The estimators on the same test showers (300,000 per species): without a network, the hw#1 formula, trees and "
                 "the networks; shaded: the edge of the training range", fontsize=11)
    fig.savefig(v.RES / "figures" / "methods_test.png", dpi=110)


if __name__ == "__main__":
    main()
