"""Independent check of balanced_pairs: exact pair counts per (momentum cell, overlap class) on a subsample.

Recomputes, on the CPU with a sparse matrix product, the shared-cell count of every pair of showers of each split and
compares the (bin A, bin B, class) table with the generator's availability.csv. Also checks the selected pairs
(pairs.csv): their split, momentum bins, shared counts and Jaccard values.

    python lib/pairgen/tests/check_counts.py --store-a lib/cache/pairgen_store/proton_k0.05 [--store-b ...] --out DIR --subsample 0.05
"""

import argparse
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp

M64 = (1 << 64) - 1


def splitmix64(x):
    x = (x + 0x9E3779B97F4A7C15) & M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M64
    return x ^ (x >> 31)


def unit(h):
    return (h >> 11) / 2 ** 53


def load(d, pmin, subsample):
    ev = np.load(f"{d}/event_number.npy")
    p = np.load(f"{d}/momentum.npy")
    ptr = np.load(f"{d}/ptr.npy")
    key = np.load(f"{d}/key.npy")
    split = np.array([0 if u < 0.70 else (1 if u < 0.85 else 2) for u in (unit(splitmix64(int(e) & M64)) for e in ev)])
    keep = (p >= pmin) & np.array([subsample >= 1 or unit(splitmix64((int(e) ^ 0xA5A5A5A5) & M64)) < subsample for e in ev])
    b = np.minimum(np.floor(p).astype(int), 79)
    return dict(ev=ev, p=p, ptr=ptr, key=key, split=split, keep=keep, bin=b)


def matrix(s, idx):
    n = np.diff(s["ptr"])[idx]
    rows = np.repeat(np.arange(len(idx)), n)
    cols = np.concatenate([s["key"][s["ptr"][i]:s["ptr"][i + 1]] for i in idx])
    return sp.csr_matrix((np.ones(len(cols), np.int32), (rows, cols)), shape=(len(idx), 1 << 20)), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store-a", required=True)
    ap.add_argument("--store-b")
    ap.add_argument("--out", required=True)
    ap.add_argument("--subsample", type=float, default=1.0)
    ap.add_argument("--pmin", type=float, default=0.0)
    a = ap.parse_args()
    same = a.store_b is None or a.store_b == a.store_a
    A = load(a.store_a, a.pmin, a.subsample)
    B = A if same else load(a.store_b, a.pmin, a.subsample)
    av = pd.read_csv(f"{a.out}/availability.csv")
    ok = True
    for s, name in enumerate(("train", "val", "test")):
        ia = np.flatnonzero(A["keep"] & (A["split"] == s))
        ib = np.flatnonzero(B["keep"] & (B["split"] == s))
        Ma, na = matrix(A, ia)
        Mb, nb = matrix(B, ib)
        I = (Ma @ Mb.T).toarray().astype(np.int64)
        U = na[:, None] + nb[None, :] - I
        cls = np.where(I == 0, 0, (10 * I + U - 1) // U)
        ba, bb = A["bin"][ia][:, None], B["bin"][ib][None, :]
        if same:
            m = np.triu(np.ones_like(I, bool), 1)
            lo, hi = np.minimum(ba, bb), np.maximum(ba, bb)
        else:
            m = np.ones_like(I, bool)
            lo, hi = np.broadcast_to(ba, I.shape), np.broadcast_to(bb, I.shape)
        t = pd.DataFrame(dict(bin_a=lo[m], bin_b=hi[m], overlap=10 * cls[m])).value_counts().rename("ref").reset_index()
        g = av[av.split == name].merge(t, on=["bin_a", "bin_b", "overlap"], how="outer").fillna(0)
        diff = (g.pairs != g.ref).sum()
        print(f"{name}: {len(ia)} x {len(ib)} showers, {int(m.sum())} pairs; table rows differing: {diff}; "
              f"class totals {g.groupby('overlap').ref.sum().astype(int).to_dict()}")
        ok &= diff == 0
    pr = pd.read_csv(f"{a.out}/pairs.csv")
    pos_a = {e: i for i, e in enumerate(A["ev"])}
    pos_b = pos_a if same else {e: i for i, e in enumerate(B["ev"])}
    bad = 0
    for r in pr.itertuples():
        i, j = r.index_a, r.index_b
        SA, SB = (A, A) if same else (A, B)
        ka = SA["key"][SA["ptr"][i]:SA["ptr"][i + 1]]
        kb = SB["key"][SB["ptr"][j]:SB["ptr"][j + 1]]
        I = len(np.intersect1d(ka, kb))
        J = I / (len(ka) + len(kb) - I)
        c = 0 if I == 0 else 10 * ((10 * I + len(ka) + len(kb) - I - 1) // (len(ka) + len(kb) - I))
        bad += (I != r.shared) or abs(J - r.jaccard) > 1e-5 or c != r.overlap or SA["event"if False else "ev"][i] != r.event_a \
            or SB["ev"][j] != r.event_b or ("train", "val", "test")[SA["split"][i]] != r.split or SA["split"][i] != SB["split"][j] \
            or SA["bin"][i] != r.bin_a or SB["bin"][j] != r.bin_b
    print(f"selected pairs: {len(pr)}, inconsistent: {bad}; duplicated pairs: "
          f"{pr.assign(lo=np.minimum(pr.index_a, pr.index_b), hi=np.maximum(pr.index_a, pr.index_b)).duplicated(['split', 'lo', 'hi']).sum() if same else pr.duplicated(['index_a', 'index_b']).sum()}")
    ok &= bad == 0
    print("OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
