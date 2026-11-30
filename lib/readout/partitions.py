"""Contiguous partitions of L ordered layers into C channels, and the exact optimum of an additive cost.

A partition is given by its cuts 0 = a_0 < a_1 < ... < a_C = L; channel c holds the layers [a_c, a_{c+1}) and has the width
w_c = a_{c+1} - a_c. An additive cost gives every interval [i, j) a value; the cost of a partition is the sum over its
channels. Costs are stored as a vector over the L(L+1)/2 intervals in the order of `intervals(L)`, or as an (L+1, L+1)
matrix with +inf where i >= j. The optimum over all partitions is found exactly by dynamic programming over the intervals
(W. D. Fisher, JASA 53 (1958) 789; R. Bellman, Commun. ACM 4 (1961) 284).
"""

from functools import lru_cache
from itertools import combinations

import numpy as np


@lru_cache(maxsize=None)
def intervals(L):
    """(I, J, flat): the intervals 0 <= i < j <= L as two index vectors, and flat[i, j] = their position (-1 if i >= j)."""
    I, J = np.triu_indices(L + 1, k=1)
    flat = np.full((L + 1, L + 1), -1, dtype=np.int64)
    flat[I, J] = np.arange(I.size)
    return I, J, flat


def cost_matrix(w, L):
    """(L+1, L+1) float64 matrix: W[i, j] = w[flat[i, j]] for i < j, +inf otherwise."""
    I, J, _ = intervals(L)
    W = np.full((L + 1, L + 1), np.inf)
    W[I, J] = np.asarray(w, dtype=np.float64)
    return W


def cuts_from_widths(widths):
    return np.concatenate([[0], np.cumsum(widths)]).astype(np.int64)


def check_partition(cuts, L, C=None):
    cuts = np.asarray(cuts)
    assert cuts[0] == 0 and cuts[-1] == L, cuts
    assert np.all(np.diff(cuts) >= 1), cuts
    if C is not None:
        assert len(cuts) == C + 1, (len(cuts), C)
    return cuts


def partition_cost(w, cuts, L):
    """Cost of one partition (cuts) under the interval cost vector w."""
    _, _, flat = intervals(L)
    cuts = check_partition(cuts, L)
    return float(np.sum(np.asarray(w)[flat[cuts[:-1], cuts[1:]]]))


def optimal_partitions(w, L, C_max, allowed_widths=None):
    """Exact minimum cost and one optimal partition for every number of channels C = 1 .. C_max.

    allowed_widths: optional set of permitted channel widths (e.g. {2, 3, 8}, or range(1, 11) for at most 10 layers).
    Ties are broken towards the earliest previous cut (np.argmin returns the first minimum).
    Returns {C: (cost, cuts)} for every C that has at least one permitted partition.
    """
    W = cost_matrix(w, L)
    if allowed_widths is not None:
        width = np.arange(L + 1)[None, :] - np.arange(L + 1)[:, None]
        W[~np.isin(width, sorted(allowed_widths))] = np.inf
    D = np.full((C_max + 1, L + 1), np.inf)
    D[0, 0] = 0.0
    back = np.full((C_max + 1, L + 1), -1, dtype=np.int64)
    cols = np.arange(L + 1)
    for c in range(1, C_max + 1):
        cand = D[c - 1][:, None] + W                     # cand[i, j]: best cost of [0, i) in c-1 channels plus [i, j)
        back[c] = np.argmin(cand, axis=0)
        D[c] = cand[back[c], cols]
    out = {}
    for C in range(1, C_max + 1):
        if not np.isfinite(D[C, L]):
            continue
        cuts, j = [L], L
        for c in range(C, 0, -1):
            j = int(back[c, j])
            cuts.append(j)
        cuts = np.array(cuts[::-1], dtype=np.int64)
        check_partition(cuts, L, C)
        out[C] = (float(D[C, L]), cuts)
    return out


def brute_force(w, L, C, allowed_widths=None):
    """Minimum over all C(L-1, C-1) partitions by enumeration (for checks on small L)."""
    best, best_cuts = np.inf, None
    for inner in combinations(range(1, L), C - 1):
        cuts = np.array((0, *inner, L))
        if allowed_widths is not None and not set(np.diff(cuts)) <= set(allowed_widths):
            continue
        v = partition_cost(w, cuts, L)
        if v < best:
            best, best_cuts = v, cuts
    return best, best_cuts


def multiset_width_sequences(counts):
    """All distinct orderings of a multiset of widths, e.g. {2: 4, 3: 4, 8: 5} -> 13!/(4! 4! 5!) = 90 090 sequences.

    Returns an (n, sum(counts)) int64 array, in lexicographic order of the widths.
    """
    keys = sorted(counts)
    n = sum(counts.values())
    out, seq, left = [], [0] * n, dict(counts)

    def rec(pos):
        if pos == n:
            out.append(tuple(seq))
            return
        for k in keys:
            if left[k]:
                left[k] -= 1
                seq[pos] = k
                rec(pos + 1)
                left[k] += 1

    rec(0)
    return np.array(out, dtype=np.int64)


def width_compositions(L, C, allowed):
    """All multisets {width: count} of permitted widths with C channels and total L (to see how rigid a constraint is)."""
    allowed = sorted(allowed)
    res = []

    def rec(k, c_left, l_left, cur):
        if k == len(allowed):
            if c_left == 0 and l_left == 0:
                res.append(dict(cur))
            return
        w = allowed[k]
        for m in range(0, c_left + 1):
            if m * w > l_left:
                break
            cur[w] = m
            rec(k + 1, c_left - m, l_left - m * w, cur)
        cur.pop(w, None)

    rec(0, C, L, {})
    return [{w: m for w, m in r.items() if m} for r in res]


def near_uniform(L, C):
    """Cuts round(L c / C): the most even partition."""
    return check_partition(np.rint(np.arange(C + 1) * L / C).astype(np.int64), L, C)


def geometric(L, C, ratio):
    """Widths growing by `ratio` per channel (front fine for ratio > 1), rounded to integers >= 1 summing to L."""
    raw = ratio ** np.arange(C)
    raw = raw / raw.sum() * L
    w = np.maximum(1, np.floor(raw).astype(np.int64))
    while w.sum() < L:                                   # largest remainder first
        w[np.argmax(raw - w)] += 1
    while w.sum() > L:
        i = np.argmax(np.where(w > 1, w - raw, -np.inf))
        w[i] -= 1
    return cuts_from_widths(w)


def equal_quantiles(profile, C):
    """Cuts where the cumulative mean longitudinal profile crosses c/C (each channel holds about 1/C of the energy).

    profile: mean energy per layer (length L). Cuts are made strictly increasing.
    """
    L = len(profile)
    cdf = np.concatenate([[0.0], np.cumsum(profile)]) / np.sum(profile)
    cuts = [0]
    for c in range(1, C):
        j = int(np.searchsorted(cdf, c / C))
        j = min(max(j, cuts[-1] + 1), L - (C - c))
        cuts.append(j)
    cuts.append(L)
    return check_partition(np.array(cuts, dtype=np.int64), L, C)
