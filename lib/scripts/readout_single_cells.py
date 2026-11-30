"""Particle issue #3: cells of single-particle showers from the 2M-event 0-80 GeV/c samples, for readout studies.

The r1 CSV files are 0.75-0.9 TB, so they are streamed once; a deterministic share of the events (hash of the event
number) is kept. Each kept event becomes cells (tower lattice index, layer, energy) with the momentum, theta and phi of
the particle. The tower lattice is the one of the combined dataset of the same particle (lib/readout/towers.py); every
hit must map onto it, which also checks that both samples have the same tower geometry.

    python lib/scripts/readout_single_cells.py --particle proton --keep 0.05
Output: lib/cache/readout_single_<particle>_k<keep>.npz
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as pv

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))

from lib.readout import oracle, towers  # noqa: E402

FILES = {
    "proton": "/home/user/data/simulations/regression-proton/balanced/standalone/proton_standalone_N2000000_M0_80GeV_reg_balanced_r1.csv",
    "pion": "/home/user/data/simulations/regression-pion/balanced/standalone/pion_standalone_N2000000_M0_80GeV_reg_balanced_r1.csv",
}
COMBINED = {"proton": "combined_20k_v3_coords", "pion": "combined_20k_v3_coords_pion"}
COLS = ["event_number", "x", "y", "z", "energy", "incoming_momentum", "incoming_theta", "incoming_phi"]


def keep_mask(event_number, keep):
    u = ((event_number.astype(np.uint64) * np.uint64(2654435761)) % np.uint64(2 ** 32)).astype(np.float64) / 2 ** 32
    return u < keep


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--particle", choices=tuple(FILES), default="proton")
    ap.add_argument("--keep", type=float, default=0.05)
    a = ap.parse_args()
    cells = np.load(HERE.parents[1] / "cache" / f"readout_cells_{COMBINED[a.particle]}.npz")
    pos = cells["pos"]                                  # (2, L, L) lattice-point positions in mm, from the combined set
    df_c, _, _ = oracle.load_combined(COMBINED[a.particle])
    xs, cl, ys, _ = towers.lattice(df_c.x.to_numpy(np.float64), df_c.y.to_numpy(np.float64))
    del df_c
    reader = pv.open_csv(FILES[a.particle], read_options=pv.ReadOptions(block_size=1 << 28),
                         convert_options=pv.ConvertOptions(include_columns=COLS,
                                                           column_types={c: pa.float64() for c in COLS[1:]}))
    parts, n_rows, t0 = [], 0, time.time()
    for i, batch in enumerate(reader):
        ev = batch.column("event_number").to_numpy()
        m = keep_mask(ev, a.keep)
        n_rows += len(ev)
        if m.any():
            sel = {c: batch.column(c).to_numpy()[m] for c in COLS}
            x, y, z = sel["x"], sel["y"], sel["z"]
            ix = towers.to_index(x, xs, cl).astype(np.int16)
            iy = towers.to_index(y, ys, np.arange(len(ys))).astype(np.int16)
            kf = (z - 3662.4) / 20.5
            k = np.rint(kf).astype(np.int64)
            if np.abs(kf - k).max() > 1e-3 or k.min() < 0 or k.max() > 59:
                raise ValueError("a hit is not on one of the 60 layers")
            parts.append(dict(ev=sel["event_number"].astype(np.int64), ix=ix, iy=iy, k=k.astype(np.int8),
                              e=sel["energy"].astype(np.float32), p=sel["incoming_momentum"], t=sel["incoming_theta"],
                              f=sel["incoming_phi"]))
        if i % 40 == 0:
            print(f"[{time.time() - t0:6.0f} s] {n_rows:,} rows read, {sum(len(q['ev']) for q in parts):,} kept", flush=True)
    d = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    # one cell per (event, tower, layer): rows of the same cell are summed (several hits per tile are possible)
    order = np.lexsort((d["k"], d["iy"], d["ix"], d["ev"]))
    d = {k: v[order] for k, v in d.items()}
    key = ((d["ev"] * 128 + d["ix"]) * 128 + d["iy"]) * 64 + d["k"]
    first = np.concatenate([[True], key[1:] != key[:-1]])
    cid = np.cumsum(first) - 1
    e = np.bincount(cid, weights=d["e"].astype(np.float64)).astype(np.float32)
    ev_cell = d["ev"][first]
    evs, start = np.unique(ev_cell, return_index=True)
    ptr = np.append(start, len(ev_cell))
    row_first = np.flatnonzero(first)
    ev_row_first = np.searchsorted(d["ev"], evs)
    kin = {c: d[c][ev_row_first] for c in ("p", "t", "f")}
    for c in ("p", "t", "f"):                           # kinematics must be constant within an event
        if not np.all(d[c] == np.repeat(kin[c], np.bincount(np.searchsorted(evs, d["ev"]), minlength=len(evs)))):
            raise ValueError(f"incoming {c} varies within an event")
    out = HERE.parents[1] / "cache" / f"readout_single_{a.particle}_k{a.keep:g}.npz"
    np.savez(out, event_number=evs, ptr=ptr, ix=d["ix"][row_first], iy=d["iy"][row_first], k=d["k"][row_first], e=e,
             momentum=kin["p"], theta=kin["t"], phi=kin["f"], pos=pos, exists=cells["exists"],
             rows_read=n_rows, keep=a.keep)
    print(f"done in {time.time() - t0:.0f} s: {len(evs):,} events, {len(e):,} cells, {n_rows:,} rows read -> {out}")


if __name__ == "__main__":
    main()
