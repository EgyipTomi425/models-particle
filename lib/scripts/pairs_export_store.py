"""Shower store for the C++/CUDA pair generator (lib/pairgen): one directory of .npy files per particle.

Reads lib/cache/readout_single_<particle>_k<keep>.npz (scripts/readout_single_cells.py: one row per hit cell of a
single shower of the balanced 0-80 GeV/c files) and writes lib/cache/pairgen_store/<particle>_k<keep>/ with
    event_number.npy  int64   (n,)
    momentum.npy      float64 (n,)    GeV/c
    ptr.npy           int64   (n + 1,) the cells of shower i are key[ptr[i]:ptr[i+1]]
    key.npy           int32   (ptr[-1],) cell key (ix * 128 + iy) * 64 + layer, strictly increasing within a shower
No GPU work is done here; the generator reads these arrays.

    python lib/scripts/pairs_export_store.py --particle proton --keep 0.2
"""

import argparse
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
CACHE = HERE.parents[1] / "cache"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--particle", default="proton")
    ap.add_argument("--keep", default="0.2")
    a = ap.parse_args()
    d = np.load(CACHE / f"readout_single_{a.particle}_k{a.keep}.npz")
    ptr = d["ptr"].astype(np.int64)
    ix, iy, k = d["ix"].astype(np.int64), d["iy"].astype(np.int64), d["k"].astype(np.int64)
    if ix.min() < 0 or ix.max() > 127 or iy.min() < 0 or iy.max() > 127 or k.min() < 0 or k.max() > 63:
        raise ValueError("a lattice index or layer is outside the key range")
    key = ((ix * 128 + iy) * 64 + k).astype(np.int32)
    n = len(ptr) - 1
    # within a shower the keys must be strictly increasing (sorted and unique cells), across showers they restart
    step_ok = np.diff(key) > 0
    first = np.zeros(len(key), bool)
    first[ptr[:-1][np.diff(ptr) > 0]] = True
    bad = np.flatnonzero(~step_ok & ~first[1:])
    if len(bad):
        raise ValueError(f"{len(bad)} cell keys are not strictly increasing within their shower")
    if np.any(np.diff(ptr) <= 0):
        raise ValueError("a shower without cells")
    out = CACHE / "pairgen_store" / f"{a.particle}_k{a.keep}"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "event_number.npy", d["event_number"].astype(np.int64))
    np.save(out / "momentum.npy", d["momentum"].astype(np.float64))
    np.save(out / "ptr.npy", ptr)
    np.save(out / "key.npy", key)
    print(f"{a.particle} keep {a.keep}: {n:,} showers, {len(key):,} cells, "
          f"momentum {d['momentum'].min():.3f}-{d['momentum'].max():.3f} GeV/c -> {out}")


if __name__ == "__main__":
    main()
