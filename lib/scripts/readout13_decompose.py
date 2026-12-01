"""Particle issue #3, phase I: the model's loss split by the extra mixing of each event (section 3.3 of the issue).

For every val_opt event and partition P, the oracle gives the extra mixed energy DeltaO = O(P) - O60 (the share of the
event's energy that the channels mix but the 60 layers kept apart). The frozen model's per-event loss is
d = MAE_w(P) - MAE_w(60 layers) (readout13_frozen.py, seeds averaged).
- Events with DeltaO = 0: d measures only the broadcast plateaus (shape / out-of-distribution).
- Events with DeltaO > 0: d contains the mixing as well.
The issue expects d to grow with DeltaO (and to fall with the shower distance D) if the model loss follows the
mixing. Here the events are binned by DeltaO and by D, and each bin gets the mean d with a bootstrap interval.
Runs on the CPU.

    python lib/scripts/readout13_decompose.py [--set pp_k0.2] [--frozen frozen_val]
Output: lib/readout/results/readout13/<set>/<frozen>/decomposition.csv and .md
"""

import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import argparse  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE.parent))

from lib.pairgen import readout as ro  # noqa: E402
from lib.readout import partitions as pt  # noqa: E402
from readout13_oracle import RES, costs  # noqa: E402

REF = "60 layers (reference)"
DO_BINS = (0.0, 1e-12, 0.002, 0.005, 0.01, 0.02, 1.0)
D_BINS = (0, 100, 200, 400, 800, 6000)


def boot(x, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)])
    return float(x.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", default="pp_k0.2")
    ap.add_argument("--frozen", default="frozen_val", help="folder, or folder1+folder2+... (e.g. the seeds), merged")
    ap.add_argument("--metric", choices=("mae_w", "mae_w60"), default="mae_w60")
    ap.add_argument("--out", default=None, help="output folder (default: the first one)")
    a = ap.parse_args()
    torch.set_num_threads(48)
    zs = [np.load(RES / a.set / f / "per_event.npz") for f in a.frozen.split("+")]
    for zz in zs[1:]:
        if not np.array_equal(zz["pair"], zs[0]["pair"]):
            raise ValueError("folders with other events")
    z = {k: zz[k] for zz in reversed(zs) for k in zz.files}
    z["files"] = list(z)
    P, cells, _, _ = ro.side_cells(a.set, ("val",))
    if not np.array_equal(P["pair"].to_numpy(), z["pair"]):
        raise ValueError("the evaluated events are not the val pairs in order")
    per, _, _ = costs(cells, len(P), device="cpu")
    W = per["ov"]
    I, J, _ = pt.intervals(60)
    col = {(int(i), int(j)): c for c, (i, j) in enumerate(zip(I, J))}
    o60 = W[:, (J - I) == 1].sum(1)
    from arch_compare import widths_of
    labels = sorted({k.split("|")[0] for k in z["files"] if "|seed" in k} - {REF})
    widths = {lab: [int(w) for w in widths_of(lab).split("-")] for lab in labels if widths_of(lab) != lab or "-" in lab}
    seeds = sorted({int(k.split("|")[1][4:]) for k in z["files"] if k.startswith(REF + "|seed")})
    ref = np.mean([z[f"{REF}|seed{s}|{a.metric}"] for s in seeds], 0)
    D = z["D"]
    rows = []
    for lab in labels:
        if lab not in widths:
            continue
        cuts = np.concatenate([[0], np.cumsum(widths[lab])])
        o = sum(W[:, col[(int(cuts[c]), int(cuts[c + 1]))]] for c in range(len(cuts) - 1))
        dO = np.maximum(o - o60, 0.0)
        have = [s for s in seeds if f"{lab}|seed{s}|{a.metric}" in z["files"]]
        if have != seeds:           # the same seeds as the reference, so that the differences pair up
            continue
        d = np.mean([z[f"{lab}|seed{s}|{a.metric}"] for s in seeds], 0) - ref
        for kind, edges, x in (("dO", DO_BINS, dO), ("D", D_BINS, D)):
            for lo, hi in zip(edges[:-1], edges[1:]):
                m = (x >= lo) & (x < hi)
                if m.sum() < 30:
                    continue
                mean, clo, chi = boot(d[m])
                rows.append(dict(partition=lab, bin_kind=kind, lo=lo, hi=hi, events=int(m.sum()), mean_dO=float(dO[m].mean()),
                                 d_mae_w=mean, ci_lo=clo, ci_hi=chi))
        r = np.corrcoef(dO, d)[0, 1]
        print(f"{lab:36s} events with dO = 0: {np.mean(dO == 0):.3f}; corr(dO, d) {r:+.3f}; d at dO = 0: {d[dO == 0].mean():+.4f}, "
              f"at dO > 0.01: {d[dO > 0.01].mean():+.4f}", flush=True)
    df = pd.DataFrame(rows)
    out = RES / a.set / (a.out or a.frozen.split("+")[0])
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"decomposition_{a.metric}.csv", index=False, float_format="%.6g")
    lines = [f"Seeds {seeds}; metric {a.metric}; Δ = partition minus the 60-layer reference, per event, seeds averaged.", "",
             f"| partition | ΔO bin | events | mean ΔO | Δ{a.metric} [95 %] |", "|---|---|---|---|---|"]
    for r in df[df.bin_kind == "dO"].itertuples():
        lines.append(f"| {r.partition} | [{r.lo:g}, {r.hi:g}) | {r.events} | {r.mean_dO:.4f} | {r.d_mae_w:+.4f} [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}] |")
    (out / f"decomposition_{a.metric}.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
