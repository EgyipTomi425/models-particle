"""Step 4: the new architectures against the baselines, on the same val_opt events and partitions.

For every partition evaluated by all the given runs: the mean MAE_w60 and the median |E_A_hat / E_A - 1|. For every
run after the first, the difference to the first (paired over the events) with a bootstrap 95 % interval. The same is
written per overlap class (0-40 %), where the baselines are weakest.
A run is a folder under lib/readout/results/readout13/<set>/ holding a per_event.npz (readout13_frozen.py,
readout13_summary.py or arch_pairs.py), given as NAME=folder, or several folders merged as NAME=folder1+folder2+...
Seeds in a folder are averaged per event.

    python lib/scripts/arch_compare.py --runs base=frozen_val_v2 ft=ft_val_s0 xyclsz=arch_xyclsz_seed0_val
Output: lib/readout/results/readout13/<set>/arch_compare_<names>.md
"""

import argparse
from pathlib import Path

import numpy as np

LIB = Path(__file__).resolve().parents[1]
RES = LIB / "readout" / "results" / "readout13"


def load_cache(path):
    """An evolutionary-search cache (readout13_evolve.py): one <w1-w2-...>.npz per partition, labelled by its widths."""
    out, pair = {}, None
    for f in sorted(path.glob("*.npz")):
        if not all(t.isdigit() for t in f.stem.split("-")):
            continue
        z = np.load(f)
        pair = z["pair"] if pair is None else pair
        if not np.array_equal(pair, z["pair"]):
            raise ValueError(f"{f}: other events")
        out[f.stem] = dict(mae_w60=z["mae_w60"], abs_rel_A=z["abs_rel_A"], n_seeds=1)
    return out, pair, None


def widths_of(label):
    """The widths key (w1-w2-...) of a named partition, from the shortlists and the fixed names used in this study."""
    names = getattr(widths_of, "names", None)
    if names is None:
        import pandas as pd
        names = {"60 layers (reference)": "-".join(["1"] * 60),
                 "DP widths <= 5": "5-3-3-4-5-5-5-5-5-5-5-5-5", "DP widths <= 6": "3-3-3-3-3-4-5-6-6-6-6-6-6",
                 "DP widths <= 7": "3-3-2-2-3-3-4-5-7-7-7-7-7", "DP widths <= 8": "3-3-2-2-2-3-3-4-6-8-8-8-8",
                 "DP widths <= 9": "3-2-2-2-2-3-3-4-5-7-9-9-9", "DP widths <= 10": "3-2-2-2-2-2-3-3-4-7-10-10-10",
                 "DP widths <= 12": "3-2-2-2-2-2-3-3-4-5-8-12-12", "DP widths <= 15": "3-2-2-2-2-2-2-3-3-4-7-13-15",
                 "DP widths <= 20": "3-2-2-2-2-2-2-3-3-4-6-9-20"}
        for f in (RES / "pp_k0.2" / "shortlist.csv", RES / "pp_k0.2" / "hw238" / "shortlist.csv"):
            for r in pd.read_csv(f).itertuples():
                names[r.name] = "-".join(str(r.widths).split())
        widths_of.names = names
    return names.get(label, label)


def load(paths):
    """Per-event results of one or more folders (merged; the same events required). A folder without per_event.npz is
    read as an evolutionary-search cache (labels = widths)."""
    if len(paths) == 1 and not (paths[0] / "per_event.npz").exists():
        return load_cache(paths[0])
    zs = [np.load(p / "per_event.npz") for p in paths]
    for z in zs[1:]:
        if not np.array_equal(z["pair"], zs[0]["pair"]):
            raise ValueError("folders with other events")
    z = {k: zz[k] for zz in zs for k in zz.files}
    z["files"] = list(z)
    out = {}
    for lab in sorted({k.split("|")[0] for k in z["files"] if "|seed" in k}):
        seeds = sorted({k.split("|")[1] for k in z["files"] if k.startswith(lab + "|seed")})
        out[lab] = {m: np.mean([z[f"{lab}|{s}|{m}"] for s in seeds], 0) for m in ("mae_w60",)}
        out[lab]["abs_rel_A"] = np.mean([np.abs(z[f"{lab}|{s}|rel_A"]) for s in seeds], 0)     # seeds averaged per event
        out[lab]["n_seeds"] = len(seeds)
    return out, z["pair"], z["overlap"]


def ci(d, idx):
    bs = d[idx].mean(1)
    return d.mean(), *np.quantile(bs, [0.025, 0.975])


def ci_median(a, b, idx):
    bs = np.median(a[idx], 1) - np.median(b[idx], 1)
    return np.median(a) - np.median(b), *np.quantile(bs, [0.025, 0.975])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", default="pp_k0.2")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--split-name", default="val_opt", help="the split of the folders, for the text only")
    ap.add_argument("--tag", default="", help="appended to the output name")
    a = ap.parse_args()
    names, runs, pair, overlap = [], [], None, None
    for r in a.runs:
        n, folder = r.split("=", 1)
        d, p, ov = load([RES / a.set / f for f in folder.split("+")])
        if pair is None:
            pair, overlap = p, ov
        elif not np.array_equal(pair, p):
            raise ValueError(f"{n}: other events")
        names.append(n)
        runs.append(d)
    common = [lab for lab in runs[0] if all(lab in r for r in runs[1:])]
    common.sort(key=lambda lab: (not lab.startswith("60 layers"), runs[0][lab]["mae_w60"].mean()))
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(pair), (a.n_boot, len(pair)))
    seeds = ", ".join(f"{n}: {runs[i][common[0]]['n_seeds']} seed(s)" for i, n in enumerate(names))
    lines = [f"Runs ({seeds}); {len(pair):,} {a.split_name} events. Δ = run − {names[0]}, paired over the events, bootstrap 95 %.", ""]
    head = "| partition | " + " | ".join(f"MAE_w60 {n}" for n in names) + " | " + " | ".join(f"Δ {n}" for n in names[1:])
    head += " | " + " | ".join(f"median abs rel E_A {n}" for n in names) + " | " + " | ".join(f"Δ median {n}" for n in names[1:]) + " |"
    lines += [head, "|" + "---|" * (head.count("|") - 1)]
    for lab in common:
        row = [lab] + [f"{r[lab]['mae_w60'].mean():.4f}" for r in runs]
        for r in runs[1:]:
            m, lo, hi = ci(r[lab]["mae_w60"] - runs[0][lab]["mae_w60"], idx)
            row.append(f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
        row += [f"{np.median(r[lab]['abs_rel_A']):.4f}" for r in runs]
        for r in runs[1:]:
            m, lo, hi = ci_median(r[lab]["abs_rel_A"], runs[0][lab]["abs_rel_A"], idx)
            row.append(f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "Per overlap class (cell Jaccard, ceil to 10 %), 60 layers and the best partition of the first run:", ""]
    pick = [lab for lab in common if lab.startswith("60 layers")] + [lab for lab in common if not lab.startswith("60 layers")][:1]
    head = "| partition | class | events | " + " | ".join(f"MAE_w60 {n}" for n in names) + " | " + " | ".join(f"median abs rel E_A {n}" for n in names) + " |"
    lines += [head, "|" + "---|" * (head.count("|") - 1)]
    for lab in pick:
        for c in np.unique(overlap):
            s = overlap == c
            lines.append(f"| {lab} | {int(c)} | {int(s.sum()):,} | " + " | ".join(f"{r[lab]['mae_w60'][s].mean():.4f}" for r in runs) + " | "
                         + " | ".join(f"{np.median(r[lab]['abs_rel_A'][s]):.4f}" for r in runs) + " |")
    out = RES / a.set / f"arch_compare_{'_'.join(names)}{a.tag}.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
