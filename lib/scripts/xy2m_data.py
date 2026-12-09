"""Inputs of the v3 x-y networks: the cells of the 2M single showers on the tower lattice, from the Parquet shower
tables (pack_showers.py), with the event split of the 2M pair sets (pairs2m_tables.py: events_<species>).

Per species, lib/cache/xy2m/<species>/ (the order of the shower table: ascending event_number):
    event_number.npy int64 (n)   split.npy int8 (n: 0 train, 1 val, 2 test)   bin.npy int8 (n: the CSV's momentum bin)
    momentum.npy, theta.npy, phi.npy float64 (n: the stored float32 values; GeV/c, rad)
    ptr.npy int64 (n + 1)        cells of shower i: [ptr[i], ptr[i+1])
    ix.npy, iy.npy int16, k.npy int8, e.npy float32 (GeV)   per cell; within a shower sorted by (ix, iy, k)
    pos.npy float32 (2, 112, 112): lattice-point positions (mm), exists.npy float32 (112, 112)
The lattice is readout/towers' (keys in lib/cache/readout_lattice_<species>.npz, positions as in the readout caches).
Checks (the run stops otherwise): every hit on a lattice point and one of the 60 layers; no two hits of a shower in
one cell; the hit's (x, y) within 0.01 mm of its lattice point's position; every shower in the events table.

    python lib/scripts/xy2m_data.py --species proton [--workers 4]
"""

import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))

from lib.readout import towers  # noqa: E402

LIB = HERE.parents[1]
SRC = LIB / "cache" / "pairs2m"
OUT = LIB / "cache" / "xy2m"
Z_FIRST, PITCH = 3662.4, 20.5
G = {}


def part(args):
    i, path, tmp = args
    names = pq.read_schema(path).names
    cols = ["event_number", "x", "y", "z", "energy", "incoming_momentum", "incoming_theta", "incoming_phi"]
    t = pq.read_table(path, columns=cols + (["incoming_momentum_bin"] if "incoming_momentum_bin" in names else []))
    ev = t.column("event_number").to_numpy()
    x = t.column("x").to_numpy().astype(np.float64)
    y = t.column("y").to_numpy().astype(np.float64)
    ix = towers.to_index(x, G["xs"], G["cl"]).astype(np.int64)
    iy = towers.to_index(y, G["ys"], np.arange(len(G["ys"]))).astype(np.int64)
    dx = np.abs(G["pos"][0][ix, iy] - x).max()
    dy = np.abs(G["pos"][1][ix, iy] - y).max()
    if max(dx, dy) > 0.01:
        raise ValueError(f"{path}: a hit {max(dx, dy):.3f} mm off its lattice point")
    if not G["exists"][ix, iy].all():
        raise ValueError(f"{path}: a hit on a lattice point without a tower")
    kf = (t.column("z").to_numpy().astype(np.float64) - Z_FIRST) / PITCH
    k = np.rint(kf).astype(np.int64)
    if np.abs(kf - k).max() > 1e-3 or k.min() < 0 or k.max() > 59:
        raise ValueError(f"{path}: a hit off the 60 layers")
    start = np.flatnonzero(np.concatenate([[True], ev[1:] != ev[:-1]]))
    n = np.diff(np.append(start, len(ev)))
    local = np.repeat(np.arange(len(start), dtype=np.int64), n)
    key = (ix * 128 + iy) * 64 + k
    order = np.argsort((local << 21) | key, kind="stable")
    ks = ((local << 21) | key)[order]
    if np.any(np.diff(ks) == 0):
        raise ValueError(f"{path}: two hits of one shower in one cell")
    e = t.column("energy").to_numpy()
    p = t.column("incoming_momentum").to_numpy()[start]
    b = (t.column("incoming_momentum_bin").to_numpy()[start].astype(np.int8) if "incoming_momentum_bin" in names
         else np.minimum(np.floor(p.astype(np.float64)), 79).astype(np.int8))
    np.savez(tmp, event_number=ev[start].astype(np.int64), n=n, ix=ix[order].astype(np.int16), iy=iy[order].astype(np.int16),
             k=k[order].astype(np.int8), e=e[order].astype(np.float32), p=p.astype(np.float64),
             t=t.column("incoming_theta").to_numpy()[start].astype(np.float64),
             f=t.column("incoming_phi").to_numpy()[start].astype(np.float64), b=b, dx=dx, dy=dy)
    return str(tmp)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--species", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    sp = a.species
    lat = np.load(LIB / "cache" / f"readout_lattice_{sp}.npz")
    ref = np.load(LIB / "cache" / f"readout_single_{sp}_k0.2.npz")
    G.update(xs=lat["xs"], cl=lat["cl"], ys=lat["ys"], pos=ref["pos"].astype(np.float64), exists=ref["exists"] > 0)
    man = json.loads((SRC / f"{sp}_showers_2m" / "_manifest.json").read_text())
    out = OUT / sp
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(i, str(SRC / f"{sp}_showers_2m" / q["file"]), out / f"_part{i}.npz") for i, q in enumerate(man["parts"])]
    with get_context("fork").Pool(min(a.workers, len(jobs))) as pool:
        tmps = pool.map(part, jobs, chunksize=1)
    d = [np.load(t) for t in tmps]
    ev = np.concatenate([x["event_number"] for x in d])
    if np.any(np.diff(ev) <= 0):
        raise ValueError("showers not in ascending event order")
    n = np.concatenate([x["n"] for x in d])
    if len(ev) != man["events"] or int(n.sum()) != man["rows"]:
        raise ValueError("showers or cells differ from the manifest")
    events = pq.read_table(SRC / f"events_{sp}" / "part-00000.parquet").to_pandas()
    events = events.set_index("event_number").reindex(ev)
    if events.split.isna().any():
        raise ValueError("a shower without a set")
    split = events.split.map({"train": 0, "val": 1, "test": 2}).to_numpy(np.int8)
    np.save(out / "event_number.npy", ev)
    np.save(out / "split.npy", split)
    np.save(out / "ptr.npy", np.concatenate([[0], np.cumsum(n)]).astype(np.int64))
    for name, key in (("ix", "ix"), ("iy", "iy"), ("k", "k"), ("e", "e"), ("momentum", "p"), ("theta", "t"), ("phi", "f"), ("bin", "b")):
        np.save(out / f"{name}.npy", np.concatenate([x[key] for x in d]))
    np.save(out / "pos.npy", ref["pos"])
    np.save(out / "exists.npy", ref["exists"])
    dmax = max(float(max(x["dx"], x["dy"])) for x in d)
    del d
    for t in tmps:
        Path(t).unlink()
    b = np.load(out / "bin.npy")
    per = np.bincount(b.astype(np.int64) * 3 + split, minlength=240).reshape(80, 3)
    print(f"[{time.time() - t0:6.0f} s] {sp}: {len(ev):,} showers, {int(n.sum()):,} cells; largest hit-to-lattice distance "
          f"{dmax:.4f} mm; per bin train/val/test {per.min(0).tolist()}-{per.max(0).tolist()} -> {out}", flush=True)


if __name__ == "__main__":
    main()
