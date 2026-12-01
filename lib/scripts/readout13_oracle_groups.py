"""Particle issue #3 on the balanced pairs: the oracle optimum per overlap class and per momentum range (train pairs).

The per-event interval costs of readout13_oracle.py (W_ov) are grouped by the cell-Jaccard class of the pair and by
the larger momentum of the two showers. For each group, the exact 13-channel optimum is found, and its eta is
computed (relative to the group's own O60 and O1). The shortlist is checked against each group: the eta of every
shortlisted partition in every group. Runs on the CPU (torch), so that it does not compete with the trainings for
GPU memory.

    python lib/scripts/readout13_oracle_groups.py [--set pp_k0.2]
Output: lib/readout/results/readout13/<set>/oracle_groups.csv
"""

import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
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

L, C = 60, 13


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", default="pp_k0.2")
    a = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(64)
    P, cells, _, _ = ro.side_cells(a.set, ("train",))
    per, E_tot, _ = costs(cells, len(P), device="cpu")
    print(f"[{time.time() - t0:.0f} s] per-event costs on the CPU", flush=True)
    W = per["ov"]
    I, J, _ = pt.intervals(L)
    is1 = (J - I) == 1
    full = (I == 0) & (J == L)
    pmax = np.maximum(P.momentum_a.to_numpy(), P.momentum_b.to_numpy())
    groups = {"all": np.ones(len(P), bool)}
    for c in (0, 10, 20, 30, 40):
        groups[f"class {c} %"] = P.overlap.to_numpy() == c
    for lo, hi in ((0, 20), (20, 40), (40, 80.01)):
        groups[f"larger p {lo}-{hi:g} GeV/c"] = (pmax >= lo) & (pmax < hi)
    sl = pd.read_csv(RES / a.set / "shortlist.csv")
    short = {r.name: pt.cuts_from_widths([int(w) for w in r.widths.split()]) for r in sl.itertuples()}
    rows = []
    for g, m in groups.items():
        w = W[m].mean(0)
        o60, o1 = w[is1].sum(), w[full][0]
        cost, cuts = pt.optimal_partitions(w, L, C)[C]
        row = dict(group=g, events=int(m.sum()), O60=o60, O1=o1, eta_opt=(cost - o60) / (o1 - o60) if o1 > o60 else np.nan,
                   widths_opt=" ".join(map(str, np.diff(cuts))), share_no_shared_tower=float((W[m][:, full][:, 0] == 0).mean()))
        for name, sc in short.items():
            v = sum(pt.partition_cost(w, sc, L) for _ in [0])
            row[f"eta | {name}"] = (v - o60) / (o1 - o60) if o1 > o60 else np.nan
        rows.append(row)
        print(f"{g:24s} {int(m.sum()):6d} events: optimum {row['widths_opt']:32s} eta {row['eta_opt']:.3f}", flush=True)
    out = RES / a.set / "oracle_groups.csv"
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.5g")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
