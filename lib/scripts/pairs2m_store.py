"""Inputs of the pair generator (lib/pairgen/plan_pairs) from the shower datasets written by pack_showers.py.

The overlap of two showers is counted on the physical cell: its position (x, y) and layer. Not on cellID: in these
samples one cell (the same x, y, z) can carry one of two cellIDs, which differ by 2^25 or 79 * 2^25 (proton sample:
393,840 of the 525,120 positions, 75 %; 612,640 distinct cellIDs). An event uses only one of the two encodings (below 20
GeV/c, 98,862 proton, 86,317 pion and 133,079 electron events use the other one), so a cellID comparison misses shared
cells. A cell's key is tower * 64 + layer; the towers are the distinct (x, y) float32 positions, numbered by one
dictionary shared by all species (<out>/_towers.npy: the (x bits << 32 | y bits) codes in index order; a species packed
later only appends its new towers, so earlier numbers never change), and the layer is rint((z - 3662.4 mm) / 20.5 mm).
Per species <out>/_store_<species>/:
    event_number.npy int64 (n)    ascending, the order of the shower dataset
    momentum.npy     float64 (n)  the stored float32 incoming momentum, GeV/c
    bin.npy          int8 (n)     the momentum bin of the source CSV (incoming_momentum_bin, or floor of the momentum
                                  where the dataset does not store it because the rule holds for every event)
    cx.npy, cy.npy   float32 (n)  unweighted centroid of the shower's cells, mm (for the impact tiles)
    ptr.npy          int64 (n+1)  the cells of shower i are key[ptr[i]:ptr[i+1]]
    key.npy          int32        tower * 64 + layer, strictly increasing within a shower
These are temporary files of the generation; delete them afterwards.

    python lib/scripts/pairs2m_store.py --out lib/cache/pairs2m --species proton [--workers 8]
"""

import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

NKEY = 1 << 20
LOOKUP = {}   # sorted tower codes and their numbers, inherited by the forked workers
Z_FIRST, PITCH = 3662.4, 20.5


def tower_code(x, y):
    """(x bits << 32 | y bits) of float32 positions; -0.0 is stored as +0.0 by pack_showers.py."""
    return (x.astype(np.float32).view(np.uint32).astype(np.uint64) << np.uint64(32)) | y.astype(np.float32).view(np.uint32).astype(np.uint64)


def part_store(args):
    """One part file: per event (in file order) the sorted dense keys, cell counts, centroid, momentum and bin."""
    path, tmp = args
    cols = ["event_number", "x", "y", "z", "incoming_momentum"]
    has_bin = "incoming_momentum_bin" in pq.read_schema(path).names
    t = pq.read_table(path, columns=cols + (["incoming_momentum_bin"] if has_bin else []))
    ev = t.column("event_number").to_numpy()
    x = t.column("x").to_numpy()
    y = t.column("y").to_numpy()
    code = tower_code(x, y)
    pos = np.searchsorted(LOOKUP["sorted"], code)
    if (pos >= len(LOOKUP["sorted"])).any() or not np.array_equal(LOOKUP["sorted"][np.minimum(pos, len(LOOKUP["sorted"]) - 1)], code):
        raise ValueError(f"{path}: a tower missing from the dictionary")
    z = t.column("z").to_numpy().astype(np.float64)
    kf = (z - Z_FIRST) / PITCH
    k = np.rint(kf).astype(np.int64)
    if np.abs(kf - k).max() > 1e-3 or k.min() < 0 or k.max() > 59:
        raise ValueError(f"{path}: a hit off the 60 layers")
    dense = LOOKUP["index"][pos].astype(np.int64) * 64 + k
    start = np.flatnonzero(np.concatenate([[True], ev[1:] != ev[:-1]]))
    n = np.diff(np.append(start, len(ev)))
    local = np.repeat(np.arange(len(start), dtype=np.int64), n)
    key = np.sort((local << 20) | dense)
    keys = (key & (NKEY - 1)).astype(np.int32)
    if np.any(np.diff(key) == 0):
        raise ValueError(f"{path}: a cell twice in one shower")
    cx = (np.add.reduceat(x.astype(np.float64), start) / n).astype(np.float32)
    cy = (np.add.reduceat(y.astype(np.float64), start) / n).astype(np.float32)
    p32 = t.column("incoming_momentum").to_numpy()[start]
    b = (t.column("incoming_momentum_bin").to_numpy()[start].astype(np.int8) if has_bin
         else np.minimum(np.floor(p32.astype(np.float64)), 79).astype(np.int8))
    np.savez(tmp, event_number=ev[start].astype(np.int64), n=n, keys=keys, cx=cx, cy=cy, p=p32.astype(np.float64), bin=b)
    return str(tmp)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--species", required=True, help="comma-separated, e.g. proton,pion,electron")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out)
    dict_path = out / "_towers.npy"
    cells = np.load(dict_path) if dict_path.exists() else np.zeros(0, np.uint64)
    for sp in a.species.split(","):
        ds = out / f"{sp}_showers_2m"
        man = json.loads((ds / "_manifest.json").read_text())
        parts = [ds / p["file"] for p in man["parts"]]
        # the dictionary: new towers of this species appended in ascending code order
        new = []
        for f in parts:
            t = pq.read_table(f, columns=["x", "y"])
            new.append(np.unique(tower_code(t.column("x").to_numpy(), t.column("y").to_numpy())))
        u = np.unique(np.concatenate(new))
        add = np.setdiff1d(u, cells, assume_unique=False)
        cells = np.concatenate([cells, add])
        if len(cells) * 64 > NKEY:
            raise ValueError(f"{len(cells)} towers do not fit the generator's key range {NKEY}")
        np.save(dict_path, cells)
        order = np.argsort(cells, kind="stable")
        LOOKUP["sorted"], LOOKUP["index"] = cells[order], order.astype(np.int32)
        print(f"[{time.time() - t0:6.0f} s] {sp}: {len(u):,} towers, {len(add):,} new; dictionary {len(cells):,}", flush=True)
        store = out / f"_store_{sp}"
        store.mkdir(parents=True, exist_ok=True)
        jobs = [(str(f), store / f"_part{i}.npz") for i, f in enumerate(parts)]
        with get_context("fork").Pool(min(a.workers, len(jobs))) as pool:
            tmps = pool.map(part_store, jobs, chunksize=1)
        d = [np.load(t) for t in tmps]
        ev = np.concatenate([x["event_number"] for x in d])
        if np.any(np.diff(ev) <= 0):
            raise ValueError("events not in ascending order across the parts")
        n = np.concatenate([x["n"] for x in d])
        np.save(store / "event_number.npy", ev)
        np.save(store / "momentum.npy", np.concatenate([x["p"] for x in d]))
        np.save(store / "bin.npy", np.concatenate([x["bin"] for x in d]))
        np.save(store / "cx.npy", np.concatenate([x["cx"] for x in d]))
        np.save(store / "cy.npy", np.concatenate([x["cy"] for x in d]))
        np.save(store / "ptr.npy", np.concatenate([[0], np.cumsum(n)]).astype(np.int64))
        np.save(store / "key.npy", np.concatenate([x["keys"] for x in d]))
        del d
        for t in tmps:
            Path(t).unlink()
        if len(ev) != man["events"] or int(n.sum()) != man["rows"]:
            raise ValueError("events or cells differ from the manifest")
        b = np.load(store / "bin.npy")
        cnt = np.bincount(b, minlength=80)
        print(f"[{time.time() - t0:6.0f} s] {sp}: {len(ev):,} showers, {int(n.sum()):,} cells, showers per bin {cnt.min()}-{cnt.max()} "
              f"-> {store}", flush=True)


if __name__ == "__main__":
    main()
