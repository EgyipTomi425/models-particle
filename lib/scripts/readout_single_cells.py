"""Particle issue #3: cells of single-particle showers from the 2M-event 0-80 GeV/c samples, for readout studies.

The r1 CSV files are 0.75-0.9 TB. They are read once, in parallel byte ranges that start at line boundaries, and a
deterministic share of the events (hash of the event number) is kept. Each kept event becomes cells (tower lattice
index, layer, energy) with the momentum, theta and phi of the particle. The tower lattice is the one of the combined
dataset of the same particle (lib/readout/towers.py). Every hit must map onto it, which also checks that both samples
have the same tower geometry.

The output does not depend on the number of workers:
- the ranges are concatenated in file order;
- the cells are sorted stably by (event, ix, iy, layer);
- rows of the same cell are summed in file order.
numpy's huge-page advice is switched off (NUMPY_MADVISE_HUGEPAGE=0). With the large page cache of this machine,
allocations with that advice stalled in kernel memory compaction.

    python lib/scripts/readout_single_cells.py --particle proton --keep 0.2 [--workers 48]
Output: lib/cache/readout_single_<particle>_k<keep>.npz
"""

import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")    # must be set before numpy is imported

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.csv as pv  # noqa: E402

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))

from lib.readout import oracle, towers  # noqa: E402

FILES = {
    "proton": "/home/user/data/simulations/regression-proton/balanced/standalone/proton_standalone_N2000000_M0_80GeV_reg_balanced_r1.csv",
    "pion": "/home/user/data/simulations/regression-pion/balanced/standalone/pion_standalone_N2000000_M0_80GeV_reg_balanced_r1.csv",
    "electron": "/home/user/data/simulations/regression-electron/balanced/standalone/electron_standalone_N2000000_M0_80GeV_reg_balanced_r1.csv",
}
# the combined set whose tower lattice and lattice-point positions are used. The detector is the same for all particles:
# electrons use the proton lattice, and every electron hit must still map onto it (else the run stops).
COMBINED = {"proton": "combined_20k_v3_coords", "pion": "combined_20k_v3_coords_pion", "electron": "combined_20k_v3_coords"}
COLS = ["event_number", "x", "y", "z", "energy", "incoming_momentum", "incoming_theta", "incoming_phi"]
BLOCK = 1 << 28


def keep_mask(event_number, keep):
    u = ((event_number.astype(np.uint64) * np.uint64(2654435761)) % np.uint64(2 ** 32)).astype(np.float64) / 2 ** 32
    return u < keep


def ranges(path, n):
    """The header line and n byte ranges [start, end) of the data lines, each starting at a line start."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        header = f.readline()
        starts = [len(header)]
        for i in range(1, n):
            f.seek(max(len(header), size * i // n))
            f.readline()
            starts.append(f.tell())
    starts.append(size)
    return header, [(s, e) for s, e in zip(starts[:-1], starts[1:]) if e > s]


def read_range(args):
    """Kept rows of one byte range: (ev, ix, iy, k, e) per row, (ev, p, theta, phi) per event and block, rows read."""
    path, start, end, header, keep, xs, cl, ys = args
    conv = pv.ConvertOptions(include_columns=COLS, column_types={c: pa.float64() for c in COLS[1:]})
    ro = pv.ReadOptions(use_threads=False, block_size=BLOCK + len(header) + (1 << 20))
    rows = {c: [] for c in ("ev", "ix", "iy", "k", "e")}
    kin = {c: [] for c in ("ev", "p", "t", "f")}
    n_rows, pos, rest = 0, start, b""
    with open(path, "rb") as fh:
        fh.seek(start)
        while pos < end or rest:
            chunk = fh.read(min(BLOCK, end - pos)) if pos < end else b""
            pos += len(chunk)
            buf = rest + chunk
            if pos < end:
                cut = buf.rfind(b"\n") + 1
                buf, rest = buf[:cut], buf[cut:]
            else:
                rest = b""
            if not buf:
                continue
            t = pv.read_csv(pa.py_buffer(header + buf), read_options=ro, convert_options=conv)
            ev = t.column("event_number").to_numpy()
            n_rows += len(ev)
            m = keep_mask(ev, keep)
            if not m.any():
                continue
            sel = {c: t.column(c).to_numpy()[m] for c in COLS}
            x, y, z = sel["x"], sel["y"], sel["z"]
            ix = towers.to_index(x, xs, cl).astype(np.int16)
            iy = towers.to_index(y, ys, np.arange(len(ys))).astype(np.int16)
            kf = (z - 3662.4) / 20.5
            k = np.rint(kf).astype(np.int64)
            if np.abs(kf - k).max() > 1e-3 or k.min() < 0 or k.max() > 59:
                raise ValueError("a hit is not on one of the 60 layers")
            evs = sel["event_number"].astype(np.int64)
            rows["ev"].append(evs)
            rows["ix"].append(ix)
            rows["iy"].append(iy)
            rows["k"].append(k.astype(np.int8))
            rows["e"].append(sel["energy"].astype(np.float32))
            u, first, inv = np.unique(evs, return_index=True, return_inverse=True)
            kin["ev"].append(u)
            for c, name in (("incoming_momentum", "p"), ("incoming_theta", "t"), ("incoming_phi", "f")):
                v = sel[c]
                if not np.array_equal(v, v[first][inv]):
                    raise ValueError(f"incoming {name} varies within an event")
                kin[name].append(v[first])
    cat = lambda lst, dt: np.concatenate(lst) if lst else np.zeros(0, dt)  # noqa: E731
    return ({c: cat(rows[c], dt) for c, dt in (("ev", np.int64), ("ix", np.int16), ("iy", np.int16), ("k", np.int8), ("e", np.float32))},
            {c: cat(kin[c], np.int64 if c == "ev" else np.float64) for c in kin}, n_rows)


def lattice(particle):
    """Tower lattice keys of the combined dataset (cached in lib/cache/readout_lattice_<particle>.npz)."""
    f = HERE.parents[1] / "cache" / f"readout_lattice_{particle}.npz"
    if f.exists():
        z = np.load(f)
        return z["xs"], z["cl"], z["ys"]
    df_c, _, _ = oracle.load_combined(COMBINED[particle])
    xs, cl, ys, _ = towers.lattice(df_c.x.to_numpy(np.float64), df_c.y.to_numpy(np.float64))
    np.savez(f, xs=xs, cl=cl, ys=ys)
    return xs, cl, ys


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--particle", choices=tuple(FILES), default="proton")
    ap.add_argument("--keep", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=48)
    a = ap.parse_args()
    t0 = time.time()
    cells = np.load(HERE.parents[1] / "cache" / f"readout_cells_{COMBINED[a.particle]}.npz")
    pos = cells["pos"]                                  # (2, L, L) lattice-point positions in mm, from the combined set
    xs, cl, ys = lattice(a.particle)
    header, rng = ranges(FILES[a.particle], a.workers)
    print(f"[{time.time() - t0:6.0f} s] lattice ready; {len(rng)} byte ranges", flush=True)
    jobs = [(FILES[a.particle], s, e, header, a.keep, xs, cl, ys) for s, e in rng]
    with get_context("fork").Pool(len(jobs)) as pool:
        res = pool.map(read_range, jobs, chunksize=1)  # results in file order
    n_rows = sum(r[2] for r in res)
    print(f"[{time.time() - t0:6.0f} s] {n_rows:,} rows read, {sum(len(r[0]['ev']) for r in res):,} kept", flush=True)
    d = {c: np.concatenate([r[0][c] for r in res]) for c in ("ev", "ix", "iy", "k", "e")}
    kin = {c: np.concatenate([r[1][c] for r in res]) for c in ("ev", "p", "t", "f")}
    del res
    # one cell per (event, tower, layer): rows of the same cell are summed (several hits per tile are possible)
    key = ((d["ev"] * 128 + d["ix"]) * 128 + d["iy"]) * 64 + d["k"]
    order = np.argsort(key, kind="stable")
    key = key[order]
    d = {c: v[order] for c, v in d.items()}
    del order
    first = np.concatenate([[True], key[1:] != key[:-1]])
    cid = np.cumsum(first) - 1
    e = np.bincount(cid, weights=d["e"].astype(np.float64)).astype(np.float32)
    ev_cell = d["ev"][first]
    evs, start = np.unique(ev_cell, return_index=True)
    ptr = np.append(start, len(ev_cell))
    row_first = np.flatnonzero(first)
    # kinematics per event: the same values in every block and range that holds the event
    ku, kfirst, kinv = np.unique(kin["ev"], return_index=True, return_inverse=True)
    for c in ("p", "t", "f"):
        if not np.array_equal(kin[c], kin[c][kfirst][kinv]):
            raise ValueError(f"incoming {c} differs between the parts of an event")
    if not np.array_equal(ku, evs):
        raise ValueError("the events of the cells and of the kinematics differ")
    out = HERE.parents[1] / "cache" / f"readout_single_{a.particle}_k{a.keep:g}.npz"
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez(tmp, event_number=evs, ptr=ptr, ix=d["ix"][row_first], iy=d["iy"][row_first], k=d["k"][row_first], e=e,
             momentum=kin["p"][kfirst], theta=kin["t"][kfirst], phi=kin["f"][kfirst], pos=pos, exists=cells["exists"],
             rows_read=n_rows, keep=a.keep)
    os.replace(tmp, out)
    print(f"done in {time.time() - t0:.0f} s: {len(evs):,} events, {len(e):,} cells, {n_rows:,} rows read -> {out}")


if __name__ == "__main__":
    main()
