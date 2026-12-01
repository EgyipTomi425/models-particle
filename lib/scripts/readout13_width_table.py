"""Particle issue #3: the oracle optimum with the widest channel <= W (always 13 channels) under several models.

For W = 5 ... 20 and the unconstrained optimum, the DP partition (oracle overlap cost on the train pairs, as in
readout13_oracle.py), its eta, and the mean MAE_w60 on val_opt of every run given (NAME=folder or folder1+folder2, as in
arch_compare.py; seeds of a folder averaged per event), with the difference to the run's W <= 6 value and its paired
bootstrap 95 % interval.

    python lib/scripts/readout13_width_table.py --runs frozen=frozen_val_v2+frozen_val_maxw_sweep_s0 \
        v2=arch_xyclsz2_seed0_val+arch_xyclsz2_seed0_extra_val
Output: lib/readout/results/readout13/<set>/width_table.md
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from arch_compare import RES, load  # noqa: E402
from lib.readout import partitions as pt  # noqa: E402

WIDTHS = (5, 6, 7, 8, 9, 10, 12, 15, 20, 60)
LABEL = {60: "DP l_var=0 l_shape=0"}            # the unconstrained optimum carries its shortlist name


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", default="pp_k0.2")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    z = np.load(RES / a.set / "oracle_train.npz")
    I, J, _ = pt.intervals(60)
    W, O60, O1 = z["W_ov"][I, J], float(z["O60"]), float(z["O1"])
    parts = {}
    for wmax in WIDTHS:
        cost, cuts = pt.optimal_partitions(W, 60, 13, allowed_widths=range(1, wmax + 1))[13]
        parts[wmax] = (np.diff(cuts), (cost - O60) / (O1 - O60))
    names, runs, pair = [], [], None
    for r in a.runs:
        n, folder = r.split("=", 1)
        d, p, _ = load([RES / a.set / f for f in folder.split("+")])
        pair = p if pair is None else pair
        if not np.array_equal(pair, p):
            raise ValueError(f"{n}: other events")
        names.append(n)
        runs.append(d)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(pair), (a.n_boot, len(pair)))
    lines = ["Oracle optimum (DP, train pairs) with the widest channel <= W layers; always 13 channels. MAE_w60 on val_opt; "
             "Δ = minus the run's W <= 6 value [paired bootstrap 95 %].", "",
             "| widest channel ≤ W | widths, front to back | η | " + " | ".join(f"MAE_w60 {n} | Δ {n}" for n in names) + " |",
             "|---|---|---|" + "---|---|" * len(names)]
    for wmax, (w, eta) in parts.items():
        lab = LABEL.get(wmax, f"DP widths <= {wmax}")
        cells = []
        for n, r in zip(names, runs):
            if lab not in r or "DP widths <= 6" not in r:
                cells += ["–", "–"]
                continue
            d = r[lab]["mae_w60"] - r["DP widths <= 6"]["mae_w60"]
            lo, hi = np.quantile(d[idx].mean(1), [0.025, 0.975])
            cells += [f"{r[lab]['mae_w60'].mean():.4f}", "–" if wmax == 6 else f"{d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]"]
        lines.append(f"| {'none (60)' if wmax == 60 else wmax} | {' '.join(map(str, w))} | {eta:.3f} | " + " | ".join(cells) + " |")
    out = RES / a.set / "width_table.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
