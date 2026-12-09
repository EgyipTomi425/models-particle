"""The overlap oracle of particle issue #3 for the v3 readouts, on the 2M pair sets (CPU; the GPU trains meanwhile).

For a pair and a readout P (channels = layer intervals), in every tower and channel S_A, S_B are the energies of A and B
summed over the channel's layers; O(P) = sum over towers and channels of min(S_A, S_B) / E_tot, averaged over the pairs
(readout13_oracle.py: W_ov). O60: every layer its own channel; O1: one channel. eta = (O(P) - O60) / (O1 - O60): the
share of the avoidable mixing that the readout adds (0: as the 60 layers, 1: as one channel). Also per overlap class.

    python lib/scripts/v3_oracle.py [--split train] [--workers 64]
Output: lib/readout/results/v3/oracle_<split>.csv
"""

import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import argparse  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

LIB = Path(__file__).resolve().parents[1]
DATA = LIB / "cache" / "xy2m"
PAIRS = LIB / "cache" / "pairs2m"
RES = LIB / "readout" / "results" / "v3"
READOUTS = {"60": [1] * 60, "hw1": [3, 2, 2, 2, 2, 3, 3, 3, 8, 8, 8, 8, 8], "epic7": [5, 5, 10, 10, 10, 10, 10],
            "f7": [5, 5, 5, 5, 10, 15, 15], "1": [60]}
PAIR_SET = {"proton": "pp", "pion": "pipi", "electron": "ee"}
G = {}


def rows(ids):
    ptr = G["ptr"]
    s, e = ptr[ids], ptr[ids + 1]
    n = e - s
    owner = np.repeat(np.arange(len(ids)), n)
    r = np.repeat(s, n) + (np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n))
    return owner, r


def chunk(args):
    a, b = args
    oa, ra = rows(a)
    ob, rb = rows(b)
    owner = np.concatenate([oa, ob])
    r = np.concatenate([ra, rb])
    src = np.concatenate([np.zeros(len(ra), bool), np.ones(len(rb), bool)])
    tower = G["ix"][r].astype(np.int64) * 128 + G["iy"][r]
    k = G["k"][r].astype(np.int64)
    e = G["e"][r].astype(np.float64)
    n = len(a)
    etot = np.bincount(owner, e, minlength=n)
    out = {}
    for name, widths in READOUTS.items():
        lut = np.repeat(np.arange(len(widths)), widths)
        key = (owner * 16384 + tower) * len(widths) + lut[k]
        u, inv = np.unique(key, return_inverse=True)
        sa = np.bincount(inv, np.where(src, 0.0, e), minlength=len(u))
        sb = np.bincount(inv, np.where(src, e, 0.0), minlength=len(u))
        out[name] = np.bincount(u // (16384 * len(widths)), np.minimum(sa, sb), minlength=n) / etot
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="train")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=20000)
    a = ap.parse_args()
    t0 = time.time()
    rowsout = []
    for sp, ds in PAIR_SET.items():
        d = DATA / sp
        G.update(ptr=np.load(d / "ptr.npy"), ix=np.load(d / "ix.npy", mmap_mode="r"), iy=np.load(d / "iy.npy", mmap_mode="r"),
                 k=np.load(d / "k.npy", mmap_mode="r"), e=np.load(d / "e.npy", mmap_mode="r"))
        ev = np.load(d / "event_number.npy")
        tab = pq.read_table(PAIRS / f"pairs_{ds}" / "part-00000.parquet").to_pandas()
        tab = tab[tab.split == a.split]
        ia, ib = np.searchsorted(ev, tab.event_a.to_numpy()), np.searchsorted(ev, tab.event_b.to_numpy())
        assert np.array_equal(ev[ia], tab.event_a.to_numpy()) and np.array_equal(ev[ib], tab.event_b.to_numpy())
        jobs = [(ia[s:s + a.chunk], ib[s:s + a.chunk]) for s in range(0, len(ia), a.chunk)]
        with get_context("fork").Pool(a.workers) as pool:
            parts = pool.map(chunk, jobs, chunksize=1)
        per = {name: np.concatenate([p[name] for p in parts]) for name in READOUTS}
        ov = tab.overlap.to_numpy()
        for cls in [None, 0, 10, 20, 30, 40]:
            m = np.ones(len(ov), bool) if cls is None else ov == cls
            O60, O1 = per["60"][m].mean(), per["1"][m].mean()
            for name in ("60", "hw1", "epic7", "f7"):
                O = per[name][m].mean()
                rowsout.append(dict(species=sp, split=a.split, overlap="all" if cls is None else cls, readout=name,
                                    widths=" ".join(map(str, READOUTS[name])), pairs=int(m.sum()), O=O, O60=O60, O1=O1,
                                    eta=(O - O60) / (O1 - O60) if O1 > O60 else np.nan))
        r = [x for x in rowsout if x["species"] == sp and x["overlap"] == "all"]
        print(f"[{time.time() - t0:6.0f} s] {sp}: {len(ia):,} {a.split} pairs; O60 {r[0]['O60']:.5f}, O1 {r[0]['O1']:.5f}; eta "
              + ", ".join(f"{x['readout']} {x['eta']:.3f}" for x in r), flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rowsout).to_csv(RES / f"oracle_{a.split}.csv", index=False, float_format="%.6g")
    print(f"written to {RES / f'oracle_{a.split}.csv'}")


if __name__ == "__main__":
    main()
