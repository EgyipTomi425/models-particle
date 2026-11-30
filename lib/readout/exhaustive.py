"""Every partition of L layers into C channels, evaluated on the GPU (numba CUDA).

All C(L-1, C-1) partitions are enumerated, for L = 60, C = 13 that is 1 119 487 075 980. Each GPU thread takes one
combination of the first C - 5 cuts (lexicographic unranking) and loops over the last four cuts, adding the interval
costs incrementally. The kernel returns the exact minimum and maximum, a histogram of the partition costs between them,
and the number of partitions within given distances of a reference cost (e.g. the optimum of the dynamic programme).
Used to check the dynamic programme on the full problem and to describe the whole cost landscape.
"""

import math
import os

import numpy as np

os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-13.1")
from numba import cuda, float64, int32, int64, uint64  # noqa: E402

MAX_L = 60
SW_SIZE = (MAX_L + 1) * (MAX_L + 1)
NBINS = 1024
N_DELTAS = 4
BLOCK = 256


@cuda.jit
def _kernel(Wg, L, k, V, n_prefix, binom, lo, inv_bw, ref, deltas, hist, near, best):
    sW = cuda.shared.array(SW_SIZE, float64)
    sH = cuda.shared.array(NBINS, int32)
    sN = cuda.shared.array(N_DELTAS, int64)
    sMin = cuda.shared.array(BLOCK, float64)
    sMax = cuda.shared.array(BLOCK, float64)
    tid = cuda.threadIdx.x
    S1 = L + 1
    for t in range(tid, S1 * S1, BLOCK):
        sW[t] = Wg[t]
    for t in range(tid, NBINS, BLOCK):
        sH[t] = 0
    if tid < N_DELTAS:
        sN[tid] = 0
    cuda.syncthreads()
    vmin = 1e300
    vmax = -1e300
    n0 = 0
    n1 = 0
    n2 = 0
    n3 = 0
    r = cuda.grid(1)
    if r < n_prefix:
        # lexicographic unranking of the first k cuts from the values 1..V
        rem = r
        x = 1
        prev = 0
        S = 0.0
        for i in range(k):
            while True:
                cnt = binom[V - x, k - i - 1]
                if rem < cnt:
                    break
                rem -= cnt
                x += 1
            S += sW[prev * S1 + x]
            prev = x
            x += 1
        d0 = deltas[0]
        d1 = deltas[1]
        d2 = deltas[2]
        d3 = deltas[3]
        for a in range(prev + 1, L - 3):
            Sa = S + sW[prev * S1 + a]
            for b in range(a + 1, L - 2):
                Sb = Sa + sW[a * S1 + b]
                for c in range(b + 1, L - 1):
                    Sc = Sb + sW[b * S1 + c]
                    for d in range(c + 1, L):
                        v = Sc + sW[c * S1 + d] + sW[d * S1 + L]
                        if v < vmin:
                            vmin = v
                        if v > vmax:
                            vmax = v
                        bi = int((v - lo) * inv_bw)
                        if bi < 0:
                            bi = 0
                        if bi >= NBINS:
                            bi = NBINS - 1
                        cuda.atomic.add(sH, bi, 1)
                        dv = v - ref
                        if dv <= d0:
                            n0 += 1
                        if dv <= d1:
                            n1 += 1
                        if dv <= d2:
                            n2 += 1
                        if dv <= d3:
                            n3 += 1
    sMin[tid] = vmin
    sMax[tid] = vmax
    cuda.atomic.add(sN, 0, n0)
    cuda.atomic.add(sN, 1, n1)
    cuda.atomic.add(sN, 2, n2)
    cuda.atomic.add(sN, 3, n3)
    cuda.syncthreads()
    s = BLOCK // 2
    while s > 0:
        if tid < s:
            if sMin[tid + s] < sMin[tid]:
                sMin[tid] = sMin[tid + s]
            if sMax[tid + s] > sMax[tid]:
                sMax[tid] = sMax[tid + s]
        cuda.syncthreads()
        s //= 2
    if tid == 0:
        cuda.atomic.min(best, 0, sMin[0])
        cuda.atomic.max(best, 1, sMax[0])
    for t in range(tid, NBINS, BLOCK):
        if sH[t] > 0:
            cuda.atomic.add(hist, t, uint64(sH[t]))
    if tid < N_DELTAS:
        cuda.atomic.add(near, tid, uint64(sN[tid]))


def exhaustive(w_matrix, C, lo, hi, ref, deltas):
    """Evaluate all partitions of L = w_matrix.shape[0] - 1 layers into C >= 5 channels.

    w_matrix: (L+1, L+1) interval costs (W[i, j] for i < j). lo, hi: histogram range (use the exact minimum and maximum
    from the dynamic programme). ref, deltas: count the partitions with cost - ref <= delta for each of 4 deltas.
    Returns dict(n, min, max, hist (NBINS,), edges (NBINS+1,), near (4,)).
    """
    L = w_matrix.shape[0] - 1
    assert L <= MAX_L and C >= 5 and len(deltas) == N_DELTAS
    k, V = C - 5, L - 5
    binom = np.array([[math.comb(n, m) for m in range(C + 1)] for n in range(L + 1)], dtype=np.int64)
    n_prefix = math.comb(V, k)
    Wg = np.where(np.isfinite(w_matrix), w_matrix, 0.0).astype(np.float64).ravel()
    inv_bw = NBINS / (hi - lo) * (1 - 1e-12) if hi > lo else 0.0
    hist = cuda.to_device(np.zeros(NBINS, dtype=np.uint64))
    near = cuda.to_device(np.zeros(N_DELTAS, dtype=np.uint64))
    best = cuda.to_device(np.array([np.inf, -np.inf]))
    grid = (n_prefix + BLOCK - 1) // BLOCK
    _kernel[grid, BLOCK](cuda.to_device(Wg), L, k, V, n_prefix, cuda.to_device(binom), float(lo), float(inv_bw), float(ref),
                         cuda.to_device(np.asarray(deltas, dtype=np.float64)), hist, near, best)
    cuda.synchronize()
    h = hist.copy_to_host().astype(np.int64)
    b = best.copy_to_host()
    return dict(n=int(h.sum()), min=float(b[0]), max=float(b[1]), hist=h, edges=np.linspace(lo, hi, NBINS + 1),
                near=near.copy_to_host().astype(np.int64))
