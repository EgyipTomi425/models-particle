"""The overlap oracle's optimum over all 13-channel partitions on the v3 pair sets (particle issue #6, slide "13 channels
out of 60 layers"), as an independent check of the values on that slide.

The oracle O(P) of v3_oracle.py adds up over the channels: O(P) = sum over channels c of C(c), where C(i, j) is the mean
over the pairs of sum over towers of min(S_A, S_B) / E_tot for the layer interval i..j. All 1830 interval costs are
computed from the cells (only towers hit by both showers contribute), then the exact 13-channel optimum by dynamic
programming. Reported: eta of the optimum, of hw#1, of the near-uniform 5 4 5 4 5 5 4 5 5 4 5 4 5 and of ePIC 7 (not a
13-channel partition), with O60 and O1 from the same costs.

    python lib/scripts/v3_oracle_dp.py [--species pion] [--split test] [--workers 8]
Output: lib/readout/results/v3/oracle_dp_<species>_<split>.json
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

LIB = Path(__file__).resolve().parents[1]
DATA = LIB / "cache" / "xy2m"
PAIRS = LIB / "cache" / "pairs2m"
RES = LIB / "readout" / "results" / "v3"
PAIR_SET = {"proton": "pp", "pion": "pipi", "electron": "ee"}
NL, C = 60, 13
I, J = np.triu_indices(NL)                     # 1830 intervals i <= j
G = {}


def chunk(args):
    a, b = args
    ptr = G["ptr"]
    out = np.zeros(len(I))
    for k, (sa, sb) in enumerate(zip(a, b)):
        rows = [np.arange(ptr[s], ptr[s + 1]) for s in (sa, sb)]
        cells = []
        for r in rows:
            tw = G["ix"][r].astype(np.int64) * 128 + G["iy"][r]
            cells.append((tw, G["k"][r].astype(np.int64), G["e"][r].astype(np.float64)))
        etot = cells[0][2].sum() + cells[1][2].sum()
        shared = np.intersect1d(cells[0][0], cells[1][0])
        if len(shared) == 0:
            continue
        idx = {t: n for n, t in enumerate(shared)}
        E = np.zeros((2, len(shared), NL))
        for s, (tw, kk, ee) in enumerate(cells):
            m = np.isin(tw, shared)
            np.add.at(E[s], (np.array([idx[t] for t in tw[m]]), kk[m]), ee[m])
        P = np.concatenate([np.zeros((2, len(shared), 1)), np.cumsum(E, axis=2)], axis=2)
        SA = P[0][:, J + 1] - P[0][:, I]
        SB = P[1][:, J + 1] - P[1][:, I]
        out += np.minimum(SA, SB).sum(0) / etot
    return out, len(a)


def best(cost, nch):
    """Exact minimum of sum of cost over nch contiguous intervals covering the 60 layers."""
    c = np.full((NL, NL), np.inf)
    c[I, J] = cost
    f = np.full((nch + 1, NL + 1), np.inf)
    arg = np.zeros((nch + 1, NL + 1), int)
    f[0, 0] = 0
    for m in range(1, nch + 1):
        for e in range(1, NL + 1):
            cand = f[m - 1, :e] + c[np.arange(e), e - 1]
            arg[m, e] = int(np.argmin(cand))
            f[m, e] = cand[arg[m, e]]
    cuts, e = [], NL
    for m in range(nch, 0, -1):
        s = arg[m, e]
        cuts.append(e - s)
        e = s
    return f[nch, NL], cuts[::-1]


def value(cost, widths):
    c = np.zeros((NL, NL))
    c[I, J] = cost
    s, tot = 0, 0.0
    for w in widths:
        tot += c[s, s + w - 1]
        s += w
    return tot


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--species", default="pion")
    ap.add_argument("--split", default="test")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=2000)
    a = ap.parse_args()
    t0 = time.time()
    d = DATA / a.species
    G.update(ptr=np.load(d / "ptr.npy"), ix=np.load(d / "ix.npy", mmap_mode="r"), iy=np.load(d / "iy.npy", mmap_mode="r"),
             k=np.load(d / "k.npy", mmap_mode="r"), e=np.load(d / "e.npy", mmap_mode="r"))
    ev = np.load(d / "event_number.npy")
    tab = pq.read_table(PAIRS / f"pairs_{PAIR_SET[a.species]}" / "part-00000.parquet").to_pandas()
    tab = tab[tab.split == a.split]
    ia, ib = np.searchsorted(ev, tab.event_a.to_numpy()), np.searchsorted(ev, tab.event_b.to_numpy())
    assert np.array_equal(ev[ia], tab.event_a.to_numpy()) and np.array_equal(ev[ib], tab.event_b.to_numpy())
    jobs = [(ia[s:s + a.chunk], ib[s:s + a.chunk]) for s in range(0, len(ia), a.chunk)]
    tot, n = np.zeros(len(I)), 0
    with get_context("fork").Pool(a.workers) as pool:
        for k, (o, m) in enumerate(pool.imap_unordered(chunk, jobs)):
            tot += o
            n += m
            if k % 20 == 0:
                print(f"[{time.time() - t0:6.0f} s] {n:,} / {len(ia):,} pairs", flush=True)
    cost = tot / n
    O60 = value(cost, [1] * NL)
    O1 = value(cost, [NL])
    eta = lambda O: (O - O60) / (O1 - O60)  # noqa: E731
    Oopt, wopt = best(cost, C)
    parts = {"optimum (DP)": wopt, "hw#1": [3, 2, 2, 2, 2, 3, 3, 3, 8, 8, 8, 8, 8],
             "near uniform": [5, 4, 5, 4, 5, 5, 4, 5, 5, 4, 5, 4, 5], "ePIC 7": [5, 5, 10, 10, 10, 10, 10]}
    res = {name: dict(widths=[int(x) for x in w], eta=float(eta(value(cost, w)))) for name, w in parts.items()}
    out = dict(species=a.species, split=a.split, pairs=n, O60=float(O60), O1=float(O1), partitions=res)
    (RES / f"oracle_dp_{a.species}_{a.split}.json").write_text(json.dumps(out, indent=1))
    for name, r in res.items():
        print(f"{name}: eta {r['eta']:.3f}  {' '.join(map(str, r['widths']))}")


if __name__ == "__main__":
    main()
