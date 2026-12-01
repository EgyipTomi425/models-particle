"""Particle issue #3: is the channel-level MAE_w of the issue invariant under the partition? A test without a model run.

The 60-layer reference predictions of the frozen segmentation model (saved per original cell by readout13_frozen.py)
are aggregated to the channels of each partition: the energy-weighted mean of the SAME predictions over the cells of
a channel cell. The model's information does not change; only the evaluation does.
- MAE_w with the channel truth (issue section 3.1). If it falls below the 60-layer value, the metric rewards coarser
  channels by itself, because their truth is an average that is easier to hit.
- MAE_w60: the aggregated prediction on every original cell against the per-cell truth. It can only rise above the
  60-layer value (the channel cannot follow the cells), so it measures the information a channel removes.
Both per event in the better A/B orientation, mean over the val_opt events.

    python lib/scripts/readout13_metric_check.py [--frozen frozen_val_v2_s0_g0] [--seed 0]
Output: lib/readout/results/readout13/<set>/metric_check.csv and .md
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

LIB = Path(__file__).resolve().parents[1]
RES = LIB / "readout" / "results" / "readout13"


def oriented_mae(owner, E, f_hat, f_true, n):
    e1 = np.bincount(owner, E * np.abs(f_hat - f_true), minlength=n)
    e2 = np.bincount(owner, E * np.abs(1 - f_hat - f_true), minlength=n)
    return np.minimum(e1, e2) / np.bincount(owner, E, minlength=n)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", default="pp_k0.2")
    ap.add_argument("--frozen", default="frozen_val_v2_s0_g0")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    z = np.load(RES / a.set / a.frozen / f"reference_cells_seed{a.seed}.npz")
    owner, tower, k, EA, EB, fh = (z[c] for c in ("owner", "tower", "k", "EA", "EB", "fhat"))
    n_tr = int(z["n_train"])
    ev = owner >= n_tr
    owner, tower, k, EA, EB, fh = owner[ev] - n_tr, tower[ev], k[ev], EA[ev], EB[ev], fh[ev]
    n = int(owner.max()) + 1
    E = EA + EB
    ft = EA / E
    ref = oriented_mae(owner, E, fh, ft, n).mean()
    sl = pd.read_csv(RES / a.set / "shortlist.csv")
    parts = {r.name: [int(w) for w in r.widths.split()] for r in sl.itertuples()}
    hw = RES / a.set / "hw238" / "shortlist.csv"
    if hw.exists():
        parts.update({r.name: [int(w) for w in r.widths.split()] for r in pd.read_csv(hw).itertuples()})
    parts["one channel (60 layers summed)"] = [60]
    rows = [dict(partition="60 layers (reference)", widths="60 x 1", mae_w=ref, mae_w60=ref)]
    for name, wd in parts.items():
        cuts = np.concatenate([[0], np.cumsum(wd)])
        ch = np.searchsorted(cuts, np.arange(60), side="right") - 1
        key = (owner << 20) | (tower << 6) | ch[k]
        uk, inv = np.unique(key, return_inverse=True)
        Ec = np.bincount(inv, E)
        fc_hat = np.bincount(inv, E * fh) / Ec          # the same predictions, energy-weighted over the channel cell
        fc_true = np.bincount(inv, EA) / Ec
        co = uk >> 20
        rows.append(dict(partition=name, widths=" ".join(map(str, wd)), mae_w=oriented_mae(co, Ec, fc_hat, fc_true, n).mean(),
                         mae_w60=oriented_mae(owner, E, fc_hat[inv], ft, n).mean()))
    df = pd.DataFrame(rows)
    df["d_mae_w"] = df.mae_w - ref
    df["d_mae_w60"] = df.mae_w60 - ref
    out = RES / a.set
    df.to_csv(out / "metric_check.csv", index=False, float_format="%.6g")
    lines = ["| partition | widths | MAE_w (channel truth) | Δ | MAE_w60 (cell truth) | Δ |", "|---|---|---|---|---|---|"]
    for r in df.itertuples():
        lines.append(f"| {r.partition} | {r.widths} | {r.mae_w:.4f} | {r.d_mae_w:+.4f} | {r.mae_w60:.4f} | {r.d_mae_w60:+.4f} |")
    (out / "metric_check.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
