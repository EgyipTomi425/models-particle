"""Particle issue #3: pairwise paired-bootstrap comparison of the best partitions of an evaluation (MAE_w60).

Reads a merged per_event.npz (readout13_summary.py output) and compares the k partitions with the lowest mean
MAE_w60 pairwise: the mean difference over the same events (seeds averaged) with a bootstrap 95 % interval, resampling
the events. A partition is called indistinguishable from the best when the interval of its difference contains 0.

    python lib/scripts/readout13_pairwise.py --dir ft_val_s0 [--k 6] [--metric mae_w60]
Output: <dir>/pairwise.csv and pairwise.md
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

LIB = Path(__file__).resolve().parents[1]
RES = LIB / "readout" / "results" / "readout13"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", default="pp_k0.2")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--metric", default="mae_w60")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    z = np.load(RES / a.set / a.dir / "per_event.npz")
    labels = sorted({k.split("|")[0] for k in z.files if k.endswith(f"|{a.metric}")})
    vals = {}
    for lab in labels:
        runs = [z[k] for k in z.files if k.startswith(lab + "|seed") and k.endswith(f"|{a.metric}")]
        vals[lab] = np.mean(runs, 0)
    order = sorted(vals, key=lambda l: vals[l].mean())
    top = [l for l in order if not l.startswith("60 layers")][:a.k]
    rng = np.random.default_rng(0)
    n = len(next(iter(vals.values())))
    idx = rng.integers(0, n, (a.n_boot, n))
    rows = []
    for i, x in enumerate(top):
        for y in top[i + 1:]:
            d = vals[x] - vals[y]
            bs = d[idx].mean(1)
            rows.append(dict(a=x, b=y, mean_diff=float(d.mean()), ci_lo=float(np.quantile(bs, 0.025)), ci_hi=float(np.quantile(bs, 0.975))))
    df = pd.DataFrame(rows)
    out = RES / a.set / a.dir
    df.to_csv(out / "pairwise.csv", index=False, float_format="%.6g")
    best = top[0]
    lines = [f"Best by mean {a.metric}: {best} ({vals[best].mean():.5f}).", "",
             f"| partition | mean {a.metric} | Δ to the best [95 %] | indistinguishable from the best |", "|---|---|---|---|"]
    for lab in top:
        if lab == best:
            lines.append(f"| {lab} | {vals[lab].mean():.5f} | – | – |")
            continue
        d = vals[lab] - vals[best]
        bs = d[idx].mean(1)
        lo, hi = np.quantile(bs, [0.025, 0.975])
        lines.append(f"| {lab} | {vals[lab].mean():.5f} | {d.mean():+.5f} [{lo:+.5f}, {hi:+.5f}] | {'yes' if lo <= 0 <= hi else 'no'} |")
    (out / "pairwise.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
