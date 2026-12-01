"""Particle issue #3: the partitions over several seeds of the same protocol (frozen or fine-tuned old model).

Reads per_event.npz files of readout13_frozen.py (any number of folders, each with any partitions and seeds) and keeps
the partitions evaluated with every requested seed. Per partition:
- the mean MAE_w60 per seed and over the seeds;
- the difference to the 60-layer reference, seed by seed on the same events, averaged over the seeds, with a
  bootstrap 95 % interval over the events;
- the same on the issue's control sample (D > 1000 mm);
- the median |E_A_hat / E_A - 1| (seeds averaged per event);
- in how many seeds the partition is the best of the 13-channel partitions.

    python lib/scripts/readout13_seeds.py --folders frozen_val_v2 frozen_val_s0_maxw frozen_val_v2_s1 frozen_val_v2_s2 \
        --out frozen_val_seeds
Output: lib/readout/results/readout13/<set>/<out>/summary.md and summary.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

LIB = Path(__file__).resolve().parents[1]
RES = LIB / "readout" / "results" / "readout13"
REF = "60 layers (reference)"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", default="pp_k0.2")
    ap.add_argument("--folders", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    data, info = {}, None
    for f in a.folders:
        z = np.load(RES / a.set / f / "per_event.npz")
        if info is None:
            info = {k: z[k] for k in ("pair", "D", "control", "overlap")}
        elif not np.array_equal(info["pair"], z["pair"]):
            raise ValueError(f"{f}: other events")
        for k in z.files:
            if "|seed" in k:
                lab, s, m = k.split("|")
                key = (lab, int(s[4:]))
                if key in data and m in data[key]:
                    # the same partition and seed in two folders: two evaluations of one checkpoint, which differ only
                    # by GPU non-determinism (per event up to ~5e-4); keep the first, but refuse a real difference
                    if abs(np.nanmean(data[key][m]) - np.nanmean(z[k])) > 1e-4:
                        raise ValueError(f"{f}: {lab} seed {s} {m} differs from an earlier folder")
                    continue
                data.setdefault(key, {})[m] = z[k]
    labs = sorted({lab for lab, _ in data if all((lab, s) in data for s in a.seeds)})
    if REF not in labs:
        raise ValueError("the 60-layer reference is missing for some seed")
    far = info["D"] > 1000
    rng = np.random.default_rng(0)
    n = len(info["pair"])
    idx = rng.integers(0, n, (a.n_boot, n))
    idx_far = np.flatnonzero(far)[rng.integers(0, far.sum(), (a.n_boot, far.sum()))]
    best = {s: min((lab for lab in labs if lab != REF), key=lambda lab: data[(lab, s)]["mae_w60"].mean()) for s in a.seeds}
    rows = []
    for lab in labs:
        r = dict(partition=lab)
        for s in a.seeds:
            r[f"mae_w60_s{s}"] = data[(lab, s)]["mae_w60"].mean()
        r["mae_w60"] = np.mean([r[f"mae_w60_s{s}"] for s in a.seeds])
        d = np.mean([data[(lab, s)]["mae_w60"] - data[(REF, s)]["mae_w60"] for s in a.seeds], 0)
        r["d_ref"], (r["d_lo"], r["d_hi"]) = d.mean(), np.quantile(d[idx].mean(1), [0.025, 0.975])
        r["d_ref_far"], (r["far_lo"], r["far_hi"]) = d[far].mean(), np.quantile(d[idx_far].mean(1), [0.025, 0.975])
        r["median_abs_rel_EA"] = np.median(np.mean([np.abs(data[(lab, s)]["rel_A"]) for s in a.seeds], 0))
        r["seeds_best"] = sum(best[s] == lab for s in a.seeds)
        rows.append(r)
    df = pd.DataFrame(rows).sort_values("mae_w60").reset_index(drop=True)
    out = RES / a.set / a.out
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "summary.csv", index=False, float_format="%.6g")
    sl = " | ".join(f"seed {s}" for s in a.seeds)
    lines = [f"Folders: {', '.join(a.folders)}; seeds {a.seeds}; {n:,} events, {int(far.sum()):,} with D > 1000 mm (the issue's control).",
             "Δ: MAE_w60 minus the 60-layer reference, seed by seed on the same events, averaged over the seeds [bootstrap 95 % over the events].", "",
             f"| partition | {sl} | mean | Δ vs 60 layers | Δ, control D > 1000 mm | median abs rel E_A | best in seeds |",
             "|---|" + "---|" * len(a.seeds) + "---|---|---|---|---|"]
    for r in df.itertuples(index=False):
        r = r._asdict()
        cells = " | ".join(f"{r[f'mae_w60_s{s}']:.4f}" for s in a.seeds)
        delta = "–" if r["partition"] == REF else f"{r['d_ref']:+.4f} [{r['d_lo']:+.4f}, {r['d_hi']:+.4f}]"
        dfar = "–" if r["partition"] == REF else f"{r['d_ref_far']:+.4f} [{r['far_lo']:+.4f}, {r['far_hi']:+.4f}]"
        lines.append(f"| {r['partition']} | {cells} | {r['mae_w60']:.4f} | {delta} | {dfar} | {r['median_abs_rel_EA']:.4f} | "
                     f"{'–' if r['partition'] == REF else str(r['seeds_best']) + '/' + str(len(a.seeds))} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
