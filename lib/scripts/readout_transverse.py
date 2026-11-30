"""Particle issue #3, other detector resolutions: the overlap oracle when a readout cell spans several towers.

A readout cell is (group of gx x gy towers on the lattice, channel). For every grouping the per-event interval costs are
computed on the GPU exactly as for single towers (lib/readout/oracle.py), and the exact optimum is found for every number
of channels C. Since O60 changes with the grouping, the absolute mixing O (share of the event energy mixed inside readout
cells) is the comparable quantity across groupings.

    python lib/scripts/readout_transverse.py [--datasets ...]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))

from lib.readout import oracle as orc  # noqa: E402
from lib.readout import partitions as pt  # noqa: E402

GROUPINGS = ((1, 1), (2, 1), (1, 2), (2, 2), (4, 2))
CACHE = HERE.parents[1] / "cache"
OUT = HERE.parents[1] / "readout" / "results" / "transverse"
L = 60


def grouped_arrays(c, gx, gy):
    """The oracle's column arrays with columns = (event, ix // gx, iy // gy)."""
    M = len(c["E_tot"])
    ev = np.repeat(np.arange(M), np.diff(c["ptr"]))
    gx_i, gy_i = c["ix"].astype(np.int64) // gx, c["iy"].astype(np.int64) // gy
    col_key = (ev * 128 + gx_i) * 128 + gy_i
    ukey, col = np.unique(col_key, return_inverse=True)
    col_event = ukey // (128 * 128)
    a_col = np.bincount(col, weights=c["ea"], minlength=len(ukey))
    b_col = np.bincount(col, weights=c["eb"], minlength=len(ukey))
    shared = (a_col > 0) & (b_col > 0)
    sc = np.full(len(ukey), -1)
    sc[shared] = np.arange(shared.sum())
    rows = sc[col] >= 0
    k = c["k"].astype(np.int64)
    EA = np.zeros((shared.sum(), L))
    EB = np.zeros((shared.sum(), L))
    np.add.at(EA, (sc[col[rows]], k[rows]), c["ea"][rows])
    np.add.at(EB, (sc[col[rows]], k[rows]), c["eb"][rows])
    cell = col * L + k
    a_cell = np.bincount(cell, weights=c["ea"], minlength=len(ukey) * L)
    b_cell = np.bincount(cell, weights=c["eb"], minlength=len(ukey) * L)
    O60 = np.bincount(np.repeat(col_event, L), weights=np.minimum(a_cell, b_cell), minlength=M) / c["E_tot"]
    return dict(EA=EA, EB=EB, sc_event=col_event[shared], E_tot=c["E_tot"], O60_direct=O60, n_shared=int(shared.sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--datasets", nargs="+", default=["combined_20k_v3_coords", "combined_20k_v3_coords_pion"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    rows, curves = [], {}
    for name in a.datasets:
        c = dict(np.load(CACHE / f"readout_cells_{name}.npz"))
        _, _, flat = pt.intervals(L)
        for gx, gy in GROUPINGS:
            arr = grouped_arrays(c, gx, gy)
            Wm = orc.per_event_costs(arr)
            W = Wm.mean(0).cpu().numpy()
            o60 = float(W[flat[np.arange(L), np.arange(1, L + 1)]].sum())
            assert abs(o60 - arr["O60_direct"].mean()) < 1e-12, "O60 paths disagree"
            o1 = float(W[flat[0, L]])
            dp = pt.optimal_partitions(W, L, L)
            curves[(name, gx, gy)] = {C: v[0] for C, v in dp.items()}
            epic7 = pt.partition_cost(W, pt.cuts_from_widths([5, 5, 10, 10, 10, 10, 10]), L)
            rows.append(dict(dataset=name, towers=f"{gx}x{gy}", cell_mm=f"{gx * 50.5:.0f} x {gy * 50.5:.0f}", shared_columns=arr["n_shared"],
                             O60=o60, O1=o1, O_opt13=dp[13][0], widths_opt13=" ".join(map(str, np.diff(dp[13][1]))),
                             O_opt7=dp[7][0], O_epic7=epic7, O_uniform13=pt.partition_cost(W, pt.near_uniform(L, 13), L)))
            print(f"{name} {gx}x{gy}: O60 {o60:.4f}, O1 {o1:.4f}, O*(13) {dp[13][0]:.4f}, ePIC-7 {epic7:.4f}", flush=True)
            del Wm
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "transverse.csv", index=False, float_format="%.6g")
    (OUT / "curves.json").write_text(json.dumps({f"{n}|{gx}x{gy}": v for (n, gx, gy), v in curves.items()}, indent=0))
    figure(curves, a.datasets)


def figure(curves, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    colours = {(1, 1): "#0072B2", (2, 1): "#56B4E9", (1, 2): "#009E73", (2, 2): "#E69F00", (4, 2): "#D55E00"}
    fig, axs = plt.subplots(1, len(names), figsize=(5.5 * len(names), 4), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, name in zip(axs, names):
        for (gx, gy), col in colours.items():
            cv = curves[(name, gx, gy)]
            Cs = sorted(cv)
            ax.plot(Cs, [cv[C] for C in Cs], color=col, lw=1.8, label=f"{gx} x {gy} towers")
        ax.axvline(13, color="0.75", lw=1, ls=":")
        ax.set(xlabel="number of channels C (optimal partition)", title=name, xlim=(1, 60))
    axs[0].set_ylabel("O: share of the event energy mixed in readout cells")
    axs[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "transverse_curves.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
