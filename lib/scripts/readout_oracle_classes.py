"""Particle issue #3: which overlap classes drive the oracle optimum of a combined dataset, and how A and B separate
with depth.

For every overlap class of the combined file: the number of events, O60 and O1, the class's share of the dataset's total
range sum(O1 - O60) (the part of the mixing that a partition can influence), the optimum computed on that class alone,
and the eta of the dataset's overall optimum within the class.
Second table, per overlap class and layer group: the energy-weighted distance (in towers) between the centroids of A
and B in events where both deposit in that group, and the share of the group's energy that is mixed (min(E_A, E_B) of
cells hit by both).
Output: results/<dataset>/overlap_class_optima.csv and separation_by_depth.csv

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
        separation(name).to_csv(RES / name / "separation_by_depth.csv", index=False, float_format="%.4g")
        print(f"== {name} (overall optimum {' '.join(map(str, np.diff(best)))})")
        print(t.to_string(index=False))


def separation(name, groups=((0, 6), (6, 12), (12, 24), (24, 36), (36, 60))):
    c = np.load(CACHE / f"readout_cells_{name}.npz")
    M = len(c["E_tot"])
    ev = np.repeat(np.arange(M), np.diff(c["ptr"]))
    key = ev * L + c["k"].astype(np.int64)
    ix, iy, ea, eb = c["ix"].astype(np.float64), c["iy"].astype(np.float64), c["ea"], c["eb"]
    n = M * L
    sa, sb = np.bincount(key, weights=ea, minlength=n), np.bincount(key, weights=eb, minlength=n)
    cen = lambda w, s_: (np.bincount(key, weights=w * ix, minlength=n) / np.maximum(s_, 1e-30),  # noqa: E731
                         np.bincount(key, weights=w * iy, minlength=n) / np.maximum(s_, 1e-30))
    (xa, ya), (xb, yb) = cen(ea, sa), cen(eb, sb)
    dist = np.hypot(xa - xb, ya - yb)
    mixed = np.bincount(key, weights=np.minimum(ea, eb), minlength=n)
    ov = np.minimum(c["overlap"], 40)
    rows = []
    for v in np.unique(ov):
        evs = np.flatnonzero(ov == v)
        for lo, hi in groups:
            idx = (evs[:, None] * L + np.arange(lo, hi)[None]).ravel()
            both = (sa[idx] > 0) & (sb[idx] > 0)
            w = (sa + sb)[idx]
            rows.append(dict(overlap_class=f"{v}+" if v == 40 else str(v), layers=f"{lo}-{hi}", layer_slices_with_both=int(both.sum()),
                             centroid_distance_towers=np.average(dist[idx][both], weights=w[both]) if both.any() else np.nan,
                             mixed_share=mixed[idx].sum() / max(w.sum(), 1e-30)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
