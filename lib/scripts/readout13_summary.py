"""Particle issue #3, phase I: summary of the frozen-model evaluations of the partitions (val_opt or test).

Merges the per-event results of readout13_frozen.py runs (several tags, e.g. parallel groups and seeds) and writes
per partition, with the seeds averaged per event:
- MAE_w, its difference to the 60-layer reference with a paired bootstrap 95 % interval, resampling events and,
  with several seeds, also seeds;
- the median |E_A_hat / E_A - 1|, the median signed E_A_hat / E_A - 1 (bias), the decisiveness;
- the same on the control sample (no tower shared by A and B) and per larger momentum (0-20, 20-40, 40-80 GeV/c);
- the oracle's eta (train pairs) and the Spearman rank correlation between eta and the measured MAE_w difference
  over the partitions: the issue's check that the oracle orders the partitions as the model does.

    python lib/scripts/readout13_summary.py --split val --tags _s0_g0 _s0_g1 _s0_g2 _s0_g3
Output: lib/readout/results/readout13/<set>/frozen_<split>/ (merged.npz, summary.csv, summary.md)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

LIB = Path(__file__).resolve().parents[1]
RES = LIB / "readout" / "results" / "readout13"
REF = "60 layers (reference)"
METRICS = ("mae_w", "rel_A", "rel_B", "decisiveness")


def merge(set_name, split, tags):
    """{partition: {seed: {metric: per-event array}}} plus the per-event info, checked to be the same events."""
    parts, info = {}, None
    for tag in tags:
        z = np.load(RES / set_name / f"frozen_{split}{tag}" / "per_event.npz")
        ev = {k: z[k] for k in ("pair", "p_A", "p_B", "D", "control", "overlap")}
        if info is None:
            info = ev
        elif not np.array_equal(info["pair"], ev["pair"]):
            raise ValueError(f"{tag}: other events")
        for k in z.files:
            if "|seed" not in k:
                continue
            label, seed, metric = k.split("|")
            parts.setdefault(label, {}).setdefault(int(seed[4:]), {})[metric] = z[k]
    return parts, info


def boot_diff(a_runs, b_runs, n=2000, seed=0):
    """Mean difference a - b over events (and seeds, if several) with a hierarchical bootstrap 95 % interval."""
    rng = np.random.default_rng(seed)
    A, B = np.stack(a_runs), np.stack(b_runs)
    ne = A.shape[1]
    d = np.empty(n)
    for i in range(n):
        sa = A[rng.integers(0, len(A), len(A))].mean(0)
        sb = B[rng.integers(0, len(B), len(B))].mean(0)
        e = rng.integers(0, ne, ne)
        d[i] = (sa[e] - sb[e]).mean()
    return float(A.mean() - B.mean()), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", default="pp_k0.2")
    ap.add_argument("--split", default="val")
    ap.add_argument("--tags", nargs="+", required=True)
    a = ap.parse_args()
    parts, info = merge(a.set, a.split, a.tags)
    out = RES / a.set / f"frozen_{a.split}"
    out.mkdir(parents=True, exist_ok=True)
    flat = {k: v for k, v in info.items()}
    for lab, seeds in parts.items():
        for s, mets in seeds.items():
            for m, v in mets.items():
                flat[f"{lab}|seed{s}|{m}"] = v
    np.savez(out / "per_event.npz", **flat)
    sl = pd.read_csv(RES / a.set / "shortlist.csv").set_index("name")
    ctrl = info["control"].astype(bool)
    pmax = np.maximum(info["p_A"], info["p_B"])
    groups = {"all": np.ones(len(ctrl), bool), "control": ctrl, "p 0-20": pmax < 20, "p 20-40": (pmax >= 20) & (pmax < 40),
              "p 40-80": pmax >= 40}
    ref = parts.get(REF)
    rows = []
    for lab, seeds in parts.items():
        runs = [seeds[s]["mae_w"] for s in sorted(seeds)]
        row = dict(partition=lab, widths=sl.loc[lab, "widths"] if lab in sl.index else ("60 x 1" if lab == REF else ""),
                   eta_oracle=float(sl.loc[lab, "eta"]) if lab in sl.index else (0.0 if lab == REF else np.nan), seeds=len(runs))
        mean_runs = np.mean(runs, 0)
        rel_a = np.mean([np.abs(seeds[s]["rel_A"]) for s in sorted(seeds)], 0)
        bias = np.mean([seeds[s]["rel_A"] for s in sorted(seeds)], 0)
        dec = np.mean([seeds[s]["decisiveness"] for s in sorted(seeds)], 0)
        for g, m in groups.items():
            row[f"mae_w|{g}"] = float(mean_runs[m].mean())
            if ref is not None and lab != REF:
                rr = [ref[s]["mae_w"][m] for s in sorted(ref)]
                d, lo, hi = boot_diff([r[m] for r in runs], rr)
                row[f"d_mae_w|{g}"], row[f"d_lo|{g}"], row[f"d_hi|{g}"] = d, lo, hi
        row["median_abs_rel_EA"] = float(np.median(rel_a))
        row["bias_EA"] = float(np.median(bias))           # median: a few tiny showers dominate a mean of ratios
        row["decisiveness"] = float(dec.mean())
        row["seed_sd_mae_w"] = float(np.std([r.mean() for r in runs], ddof=1)) if len(runs) > 1 else np.nan
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("mae_w|all").reset_index(drop=True)
    df.to_csv(out / "summary.csv", index=False, float_format="%.6g")
    cand = df[df.partition != REF].dropna(subset=["eta_oracle"])
    rho = spearmanr(cand["eta_oracle"], cand["d_mae_w|all"]) if len(cand) > 2 else None
    lines = ["| partition | widths | η (oracle) | MAE_w | Δ vs 60 layers [95 %] | Δ, control sample [95 %] | median abs(Ê_A/E_A − 1) | median bias | decisiveness |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, g in df.iterrows():
        dd = "–" if g.partition == REF else f"{g['d_mae_w|all']:+.4f} [{g['d_lo|all']:+.4f}, {g['d_hi|all']:+.4f}]"
        dc = "–" if g.partition == REF else f"{g['d_mae_w|control']:+.4f} [{g['d_lo|control']:+.4f}, {g['d_hi|control']:+.4f}]"
        lines.append(f"| {g.partition} | {g.widths} | {g.eta_oracle:.3f} | {g['mae_w|all']:.4f} | {dd} | {dc} | {g.median_abs_rel_EA:.4f} | "
                     f"{g.bias_EA:+.4f} | {g.decisiveness:.3f} |")
    if rho is not None:
        lines += ["", f"Spearman rank correlation of η and the MAE_w difference over {len(cand)} partitions: {rho.correlation:+.2f} (p = {rho.pvalue:.3f})."]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
