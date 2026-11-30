"""Particle issue #3: which overlap classes drive the oracle optimum of a combined dataset.

For every overlap class of the combined file: the number of events, O60 and O1, the class's share of the dataset's total
range sum(O1 - O60) (the part of the mixing that a partition can influence), the optimum computed on that class alone,
and the eta of the dataset's overall optimum within the class.
Output: results/<dataset>/overlap_class_optima.csv

    python lib/scripts/readout_oracle_classes.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))

from lib.readout import partitions as pt  # noqa: E402

CACHE = HERE.parents[1] / "cache"
RES = HERE.parents[1] / "readout" / "results"
L = 60


def main():
    for name in ("combined_20k_v3_coords", "combined_20k_v3_coords_pion", "combined_20k_v3_coords_electron",
                 "combined_20k_v3_coords_muon"):
        z = np.load(CACHE / f"readout_{name}.npz")
        Wm, o60, o1, ov = z["Wm"], z["O60_direct"], z["O1_direct"], np.minimum(z["overlap"], 40)
        best = pt.optimal_partitions(Wm.mean(0), L, 13)[13][1]
        total = (o1 - o60).sum()
        rows = []
        for v in np.unique(ov):
            m = ov == v
            W = Wm[m].mean(0)
            own = pt.optimal_partitions(W, L, 13)[13][1]
            rng_ = o1[m].mean() - o60[m].mean()
            eta = lambda cuts: (pt.partition_cost(W, cuts, L) - o60[m].mean()) / rng_ if rng_ > 0 else np.nan  # noqa: E731
            rows.append(dict(overlap_class=f"{v}+" if v == 40 else str(v), events=int(m.sum()), O60=o60[m].mean(), O1=o1[m].mean(),
                             share_of_total_range=(o1[m] - o60[m]).sum() / total, own_optimum_widths=" ".join(map(str, np.diff(own))),
                             eta_own_optimum=eta(own), eta_overall_optimum=eta(best)))
        t = pd.DataFrame(rows)
        t.to_csv(RES / name / "overlap_class_optima.csv", index=False, float_format="%.5g")
        print(f"== {name} (overall optimum {' '.join(map(str, np.diff(best)))})")
        print(t.to_string(index=False))


if __name__ == "__main__":
    main()
