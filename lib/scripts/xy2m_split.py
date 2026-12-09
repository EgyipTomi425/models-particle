"""The random event split of the v3 data (particle issue #5 rule 1), as lib/pairgen/plan_pairs.cu --split-mode random
makes it: per species and momentum bin, the showers ordered by splitmix64(seed ^ event_number) with seed = 20261206 ^
0x5D1F; the first round(0.15 n) go to val, the next round(0.15 n) to test, the rest to train. Writes
lib/cache/xy2m/<species>/split.npy (0 train, 1 val, 2 test); the generator's events tables are checked against it.

    python lib/scripts/xy2m_split.py
"""
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "cache" / "xy2m"
M = np.uint64


def splitmix64(x):
    with np.errstate(over="ignore"):
        x = x + M(0x9E3779B97F4A7C15)
        x = (x ^ (x >> M(30))) * M(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> M(27))) * M(0x94D049BB133111EB)
        return x ^ (x >> M(31))


def main():
    seed = M(20261206 ^ 0x5D1F)
    for sp in ("proton", "pion", "electron"):
        d = DATA / sp
        ev = np.load(d / "event_number.npy").astype(np.uint64)
        b = np.load(d / "bin.npy").astype(np.int64)
        h = splitmix64(seed ^ ev)
        split = np.zeros(len(ev), np.int8)
        for k in range(80):
            idx = np.flatnonzero(b == k)
            idx = idx[np.argsort(h[idx], kind="stable")]
            q = int(np.floor(0.15 * len(idx) + 0.5))
            split[idx[:q]] = 1
            split[idx[q:2 * q]] = 2
        np.save(d / "split.npy", split)
        print(sp, np.bincount(split, minlength=3).tolist())


if __name__ == "__main__":
    main()
