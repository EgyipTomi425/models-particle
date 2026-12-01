"""Variants of the readout of lib/pairgen/readout.py, used as robustness checks and for the readout-aware model.

- readout_merged_w: the channel energy is spread over the channel's layers with given layer weights instead of
  uniformly. For example, the weights can be the train-mean depth profile ("profile broadcast"), which uses only
  population information, nothing of the event. With all weights equal it is the issue's Uniform Broadcast.
- readout_merged_multi: every pair (owner) has its own partition. This is used to train the old segmentation
  architecture on readouts of many partitions (readout-aware model), so that a channel plateau is not out of
  distribution at evaluation time.
Both return the same dictionary as readout.readout_merged, so readout.table and the evaluation code work unchanged.
"""

import numpy as np

from . import readout as ro

L = ro.L


def _per_owner_tables(cuts_per_owner):
    """For partitions given per owner as (n_owner, C+1) cut arrays (padded with L after the last cut): the channel of
    every layer (n_owner, L), the start layer and width of every channel (n_owner, L)."""
    cuts = np.asarray(cuts_per_owner, dtype=np.int64)
    n = len(cuts)
    k = np.arange(L)
    chan = (cuts[:, None, 1:] <= k[None, :, None]).sum(2)            # number of cuts above 0 at or below k
    start = np.full((n, L), L, dtype=np.int64)
    width = np.zeros((n, L), dtype=np.int64)
    C = cuts.shape[1] - 1
    start[:, :C] = cuts[:, :-1]
    width[:, :C] = np.diff(cuts, axis=1)
    return chan, start, width


def _merged_sums(cells, chan_of_row):
    owner = np.concatenate([cells["A"]["owner"], cells["B"]["owner"]])
    tower = np.concatenate([cells[s]["ix"] * 128 + cells[s]["iy"] for s in ("A", "B")])
    ea = np.concatenate([cells["A"]["e"], np.zeros(len(cells["B"]["e"]))])
    eb = np.concatenate([np.zeros(len(cells["A"]["e"])), cells["B"]["e"]])
    return ro._group(owner, tower, chan_of_row, (ea, eb))


def readout_merged_w(cells, cuts, layer_weights, threshold=0.0):
    """Like readout.readout_merged, but layer l of a channel gets E_chan * w_l / sum of w over the channel."""
    cuts = np.asarray(cuts)
    ch = ro.channel_of(cuts)
    kk = np.concatenate([cells["A"]["k"], cells["B"]["k"]])
    c_owner, c_tower, c_chan, (EA, EB) = _merged_sums(cells, ch[kk])
    E = EA + EB
    keep = E > threshold
    c_owner, c_tower, c_chan, EA, EB, E = (v[keep] for v in (c_owner, c_tower, c_chan, EA, EB, E))
    rep, k, w = ro._expand(c_owner, c_tower, c_chan, cuts)
    lw = np.asarray(layer_weights, dtype=np.float64)
    if np.any(lw <= 0):
        raise ValueError("layer weights must be positive")
    ch_sum = np.bincount(ch, lw, minlength=len(cuts) - 1)            # sum of the weights over every channel
    share = lw[k] / ch_sum[c_chan[rep]]
    return dict(owner=c_owner[rep], ix=c_tower[rep] >> 7, iy=c_tower[rep] & 127, k=k, energy=E[rep] * share,
                frac_a=(EA / E).astype(np.float32)[rep], cell=rep, c_owner=c_owner, c_tower=c_tower, c_chan=c_chan,
                c_EA=EA, c_EB=EB, c_w=w)


def readout_merged_multi(cells, cuts_per_owner, threshold=0.0):
    """Like readout.readout_merged (uniform broadcast), with its own partition for every owner."""
    chan_t, start_t, width_t = _per_owner_tables(cuts_per_owner)
    owner = np.concatenate([cells["A"]["owner"], cells["B"]["owner"]])
    kk = np.concatenate([cells["A"]["k"], cells["B"]["k"]])
    c_owner, c_tower, c_chan, (EA, EB) = _merged_sums(cells, chan_t[owner, kk])
    E = EA + EB
    keep = E > threshold
    c_owner, c_tower, c_chan, EA, EB, E = (v[keep] for v in (c_owner, c_tower, c_chan, EA, EB, E))
    w = width_t[c_owner, c_chan]
    rep = np.repeat(np.arange(len(c_chan)), w)
    k = start_t[c_owner, c_chan][rep] + (np.arange(int(w.sum())) - np.repeat(np.cumsum(w) - w, w))
    return dict(owner=c_owner[rep], ix=c_tower[rep] >> 7, iy=c_tower[rep] & 127, k=k, energy=(E / w)[rep],
                frac_a=(EA / E).astype(np.float32)[rep], cell=rep, c_owner=c_owner, c_tower=c_tower, c_chan=c_chan,
                c_EA=EA, c_EB=EB, c_w=w)


def random_partitions(n, rng, C=13, p_identity=0.25, alpha=0.6):
    """Cut arrays (n, 61), padded with L: with probability p_identity the 60 single layers, otherwise C channels with
    widths drawn from a symmetric Dirichlet(alpha) (heavy-tailed: long channels such as 20-35 layers occur), at least
    one layer each."""
    out = np.full((n, L + 1), L, dtype=np.int64)
    ident = rng.random(n) < p_identity
    out[ident] = np.arange(L + 1)
    for i in np.flatnonzero(~ident):
        x = rng.dirichlet(np.full(C, alpha)) * (L - C)
        w = 1 + np.floor(x).astype(np.int64)
        rest = L - w.sum()
        if rest > 0:
            w[np.argsort(x - np.floor(x))[::-1][:rest]] += 1
        out[i, :C + 1] = np.concatenate([[0], np.cumsum(w)])
    return out


def candidate_pool(set_name):
    """Widths of the partitions evaluated so far (shortlist, hardware shortlist): a part of the readout-aware model's
    training readouts, so that the model has seen every family it will be asked about."""
    import pandas as pd
    res = ro.hits.LIB / "readout" / "results" / "readout13" / set_name
    pool = []
    for f in (res / "shortlist.csv", res / "hw238" / "shortlist.csv"):
        if f.exists():
            pool += [[int(w) for w in r.widths.split()] for r in pd.read_csv(f).itertuples()]
    return pool


def mixed_partitions(n, rng, pool, p=(0.2, 0.3, 0.2, 0.3)):
    """Cut arrays (n, 61) padded with L. Per pair, with probabilities p:
    - the 60 single layers;
    - a Dirichlet(0.6) 13-channel partition;
    - a random ordering of the 2/3/8 multiset (4 x 2, 4 x 3, 5 x 8);
    - a partition of the pool, with each of its cuts moved by -1, 0 or +1 where valid (so neighbours are seen too)."""
    out = random_partitions(n, rng, p_identity=0.0)
    kind = rng.choice(4, size=n, p=np.asarray(p) / np.sum(p))
    out[kind == 0] = np.arange(L + 1)
    hw = np.array([2] * 4 + [3] * 4 + [8] * 5)
    for i in np.flatnonzero(kind == 2):
        out[i] = L
        out[i, :14] = np.concatenate([[0], np.cumsum(rng.permutation(hw))])
    for i in np.flatnonzero(kind == 3):
        w = np.asarray(pool[rng.integers(len(pool))])
        cuts = np.concatenate([[0], np.cumsum(w)])
        for c in rng.permutation(np.arange(1, len(cuts) - 1)):
            d = rng.integers(-1, 2)
            if cuts[c - 1] < cuts[c] + d < cuts[c + 1]:
                cuts[c] += d
        out[i] = L
        out[i, :len(cuts)] = cuts
    return out
