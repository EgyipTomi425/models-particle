"""Particle issue #3: which partitions are near the best under every protocol (frozen, fine-tuned, readout-aware, new
architectures)?

For every run (protocol and model) and every partition evaluated by all runs, on the same val_opt events:
- the regret: the partition's mean MAE_w60 minus that of the run's best partition, with a paired bootstrap 95 %
  interval (events resampled; seeds of a run averaged per event);
- whether the partition is indistinguishable from the run's best (the interval contains 0).
The table is sorted by the largest regret over the runs (minimax regret): a partition at the top is close to the best
whatever the protocol. The same for the median |E_A_hat / E_A - 1| is given as a second criterion.
Runs are given as NAME=folder or NAME=folder1+folder2 (folders under lib/readout/results/readout13/<set>/ holding a
per_event.npz), as in arch_compare.py.

    python lib/scripts/readout13_consensus.py --runs frozen=frozen_val_v2 ft=ft_val_s0 xyclsz=arch_xyclsz_seed0_val
Output: lib/readout/results/readout13/<set>/consensus_<names>.md and .csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from arch_compare import RES, load, widths_of  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", default="pp_k0.2")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--exclude", nargs="*", default=["60 layers (reference)"], help="partitions left out of the ranking")
    ap.add_argument("--by-widths", action="store_true",
                    help="match the runs' partitions by their widths (needed for evolutionary-search caches, labelled by widths)")
    ap.add_argument("--tag", default="", help="appended to the output name")
    ap.add_argument("--split-name", default="val_opt", help="the split of the folders, for the text only")
    a = ap.parse_args()
    names, runs, pair = [], [], None
    for r in a.runs:
        n, folder = r.split("=", 1)
        d, p, _ = load([RES / a.set / f for f in folder.split("+")])
        if pair is None:
            pair = p
        elif not np.array_equal(pair, p):
            raise ValueError(f"{n}: other events")
        names.append(n)
        runs.append({widths_of(k): v for k, v in d.items()} if a.by_widths else d)
    if a.by_widths:
        a.exclude = [widths_of(e) for e in a.exclude]
    common = [lab for lab in runs[0] if all(lab in r for r in runs[1:]) and lab not in a.exclude]
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(pair), (a.n_boot, len(pair)))
    rows = {lab: dict(partition=lab) for lab in common}
    for n, r in zip(names, runs):
        best = min(common, key=lambda lab: r[lab]["mae_w60"].mean())
        best_e = min(common, key=lambda lab: np.median(r[lab]["abs_rel_A"]))
        for lab in common:
            d = r[lab]["mae_w60"] - r[best]["mae_w60"]
            bs = d[idx].mean(1)
            lo, hi = np.quantile(bs, [0.025, 0.975])
            rows[lab][f"regret_{n}"] = d.mean()
            rows[lab][f"lo_{n}"], rows[lab][f"hi_{n}"] = lo, hi
            rows[lab][f"tied_{n}"] = lab == best or lo <= 0
            rows[lab][f"regret_E_{n}"] = np.median(r[lab]["abs_rel_A"]) - np.median(r[best_e]["abs_rel_A"])
    df = pd.DataFrame(rows.values())
    df["max_regret"] = df[[f"regret_{n}" for n in names]].max(1)
    df["n_tied"] = df[[f"tied_{n}" for n in names]].sum(1)
    df["max_regret_E"] = df[[f"regret_E_{n}" for n in names]].max(1)
    df = df.sort_values(["max_regret", "partition"]).reset_index(drop=True)
    out = RES / a.set / f"consensus_{'_'.join(names)}{a.tag}"
    if a.by_widths:
        rev = {v: k for k, v in widths_of.names.items()}
        df["partition"] = [f"{rev[w]} ({w.replace('-', ' ')})" if w in rev else w.replace("-", " ") for w in df.partition]
    df.to_csv(out.with_suffix(".csv"), index=False, float_format="%.6g")
    lines = [f"Runs: {', '.join(names)}; {len(pair):,} {a.split_name} events; {len(common)} partitions evaluated by all runs.",
             "Regret = mean MAE_w60 minus that of the run's best partition [paired bootstrap 95 %]; * = indistinguishable "
             "from the run's best. Sorted by the largest regret over the runs.", ""]
    head = "| partition | " + " | ".join(f"regret {n}" for n in names) + " | max regret | runs tied with the best | max regret, median abs rel E_A |"
    lines += [head, "|" + "---|" * (head.count("|") - 1)]
    for r in df.itertuples(index=False):
        r = r._asdict()
        cells = [f"{r[f'regret_{n}']:+.4f} [{r[f'lo_{n}']:+.4f}, {r[f'hi_{n}']:+.4f}]{' *' if r[f'tied_{n}'] else ''}" for n in names]
        lines.append(f"| {r['partition']} | " + " | ".join(cells) + f" | {r['max_regret']:+.4f} | {r['n_tied']}/{len(names)} | {r['max_regret_E']:+.4f} |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten to {out}.md / .csv")


if __name__ == "__main__":
    main()
