"""Particle issue #3, section 3.1: the readout's cost by the primary momentum and by the shower distance D.

For given partitions of one run (per_event.npz folders, merged with "+"; seeds averaged per event), per bin of the
larger momentum of the pair and per bin of D (mm, distance of the A and B energy centroids in x-y):
- the MAE_w60 difference to the 60-layer reference of the same run (paired per event) with a bootstrap 95 % interval;
- the median |E_A_hat / E_A - 1| of the partition and of the reference.

    python lib/scripts/readout13_bins.py --folder ft_val_seeds_merged... --partitions "DP widths <= 6" "hw best #1" --out NAME
Output: lib/readout/results/readout13/<set>/<out>/bins.md
"""

import argparse
from pathlib import Path

import numpy as np

LIB = Path(__file__).resolve().parents[1]
RES = LIB / "readout" / "results" / "readout13"
REF = "60 layers (reference)"
P_BINS = ((0, 20), (20, 40), (40, 80.01))
D_BINS = ((0, 100), (100, 300), (300, 1000), (1000, 1e9))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", default="pp_k0.2")
    ap.add_argument("--folder", required=True, help="folder or folder1+folder2+...")
    ap.add_argument("--partitions", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    zs = [np.load(RES / a.set / f / "per_event.npz") for f in a.folder.split("+")]
    for zz in zs[1:]:
        if not np.array_equal(zz["pair"], zs[0]["pair"]):
            raise ValueError("folders with other events")
    z = {k: zz[k] for zz in reversed(zs) for k in zz.files}

    def per_event(lab, m):
        seeds = sorted({k.split("|")[1] for k in z if k.startswith(lab + "|seed") and k.endswith("|" + m)})
        if not seeds:
            raise KeyError(f"{lab} {m}")
        return np.mean([z[f"{lab}|{s}|{m}"] for s in seeds], 0), len(seeds)

    pmax = np.maximum(z["p_A"], z["p_B"])
    D = z["D"]
    rng = np.random.default_rng(0)
    ref60, n_ref = per_event(REF, "mae_w60")
    refE = np.abs(per_event(REF, "rel_A")[0])
    lines = [f"Folder(s) {a.folder}; reference seeds {n_ref}; Δ = MAE_w60 minus the 60-layer reference, per event [bootstrap 95 %]; "
             "|E| = median abs(Ê_A/E_A − 1) of the partition (of the reference).", ""]
    for kind, bins, x, unit in (("larger momentum", P_BINS, pmax, "GeV/c"), ("shower distance D", D_BINS, D, "mm")):
        head = "| partition | " + " | ".join(f"{kind} {lo:g}–{hi:g} {unit}" if hi < 1e8 else f"{kind} > {lo:g} {unit}" for lo, hi in bins) + " |"
        lines += [f"**By {kind}** (events per bin: " + ", ".join(str(int(((x >= lo) & (x < hi)).sum())) for lo, hi in bins) + ")", "",
                  head, "|---|" + "---|" * len(bins)]
        for lab in a.partitions:
            v, _ = per_event(lab, "mae_w60")
            e = np.abs(per_event(lab, "rel_A")[0])
            cells = []
            for lo, hi in bins:
                sel = (x >= lo) & (x < hi)
                d = (v - ref60)[sel]
                bs = d[rng.integers(0, len(d), (a.n_boot, len(d)))].mean(1)
                cells.append(f"Δ {d.mean():+.4f} [{np.quantile(bs, .025):+.4f}, {np.quantile(bs, .975):+.4f}]; "
                             f"abs(E) {np.median(e[sel]):.3f} ({np.median(refE[sel]):.3f})")
            lines.append(f"| {lab} | " + " | ".join(cells) + " |")
        lines.append("")
    out = RES / a.set / a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "bins.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
