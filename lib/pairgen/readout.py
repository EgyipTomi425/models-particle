"""The readout of a partition of the 60 layers into channels, applied to a pair set before the old models.

This is particle issue #3, phase I, the "Uniform Broadcast" of the issue. For a partition given by its cuts
0 = a_0 < ... < a_C = 60:
1. Per tower and channel, the linear energies of the channel's layers are summed: A and B separately, so the
   energy-weighted truth f_A of the channel cell is kept. An optional zero-suppression threshold acts on the sum
   only.
2. The channel energy is spread uniformly over the channel's layers. Every layer of the channel gets E_chan / w_c,
   also the layers without a hit, because the position within the channel is lost.
3. Only then do the model's own input transformations run (standardised coordinates, 32³ voxels, energy scaling),
   in the old models' pipelines, unchanged.
All 60 layers have the same sampling structure (15.2 mm steel + 4 mm scintillator), so no per-layer calibration
is applied before the sum.

The cells and the pairs come from lib/pairgen/hits.py (shower store + pairs.csv). With cuts = 0, 1, ..., 60 every
function returns the untransformed cells; the identity check of the issue relies on this.
"""

import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..common.coords import local_from_translated  # noqa: E402
from . import hits  # noqa: E402

L = 60
IDENTITY = np.arange(L + 1)


def side_cells(set_name, splits, keep="0.2", limit=None, seed=0):
    """The pairs of the splits and, per side ('A', 'B'), the cells (owner = row in the pairs, ix, iy, k, e)."""
    sa, sb = hits.species(set_name)
    A, B = hits.store(sa, keep), hits.store(sb, keep)
    P = hits.pairs(set_name, splits)
    if limit:
        rng = np.random.default_rng(seed)
        keep_rows = [np.sort(rng.permutation(np.flatnonzero(P.split.to_numpy() == s))[:limit]) for s in splits]
        P = P.iloc[np.sort(np.concatenate(keep_rows))].reset_index(drop=True)
    out = {}
    for side, S, col in (("A", A, "index_a"), ("B", B, "index_b")):
        idx = P[col].to_numpy(np.int64)
        rows, owner = hits.gather(S["ptr"], idx)
        out[side] = dict(owner=owner, ix=S["ix"][rows].astype(np.int64), iy=S["iy"][rows].astype(np.int64),
                         k=S["k"][rows].astype(np.int64), e=S["e"][rows].astype(np.float64))
    return P, out, A, B


def channel_of(cuts):
    """Channel index of every layer."""
    cuts = np.asarray(cuts)
    assert cuts[0] == 0 and cuts[-1] == L and np.all(np.diff(cuts) > 0), cuts
    return np.searchsorted(cuts, np.arange(L), side="right") - 1


def _group(owner, tower, chan, values):
    """Sums of values per (owner, tower, channel), sorted by that key; returns the keys' parts and the sums."""
    key = (owner << 20) | (tower << 6) | chan
    order = np.argsort(key, kind="stable")
    key = key[order]
    starts = np.flatnonzero(np.concatenate([[True], key[1:] != key[:-1]]))
    sums = [np.add.reduceat(v[order], starts) for v in values]
    uk = key[starts]
    return uk >> 20, (uk >> 6) & ((1 << 14) - 1), uk & 63, sums


def _expand(owner, tower, chan, cuts, *per_cell):
    """Each (owner, tower, channel) cell becomes w_c rows, one per layer of the channel."""
    w = np.diff(np.asarray(cuts))[chan]
    rep = np.repeat(np.arange(len(chan)), w)
    k = np.asarray(cuts)[chan][rep] + (np.arange(int(w.sum())) - np.repeat(np.cumsum(w) - w, w))
    return rep, k, w


def readout_merged(cells, cuts, threshold=0.0):
    """The A+B event as the readout delivers it, broadcast back to 60 layers.

    Returns a dict of per-row arrays: owner, ix, iy, k, energy (E_chan / w), frac_a (energy-weighted truth of the channel
    cell), cell (index of the row's channel cell) and per channel cell: c_owner, c_tower, c_chan, c_EA, c_EB.
    """
    ch = channel_of(cuts)
    owner = np.concatenate([cells["A"]["owner"], cells["B"]["owner"]])
    tower = np.concatenate([cells[s]["ix"] * 128 + cells[s]["iy"] for s in ("A", "B")])
    kk = np.concatenate([cells["A"]["k"], cells["B"]["k"]])
    ea = np.concatenate([cells["A"]["e"], np.zeros(len(cells["B"]["e"]))])
    eb = np.concatenate([np.zeros(len(cells["A"]["e"])), cells["B"]["e"]])
    c_owner, c_tower, c_chan, (EA, EB) = _group(owner, tower, ch[kk], (ea, eb))
    E = EA + EB
    keep = E > threshold
    c_owner, c_tower, c_chan, EA, EB, E = (v[keep] for v in (c_owner, c_tower, c_chan, EA, EB, E))
    rep, k, w = _expand(c_owner, c_tower, c_chan, cuts)
    return dict(owner=c_owner[rep], ix=c_tower[rep] >> 7, iy=c_tower[rep] & 127, k=k, energy=(E / w)[rep],
                frac_a=(EA / E).astype(np.float32)[rep], cell=rep, c_owner=c_owner, c_tower=c_tower, c_chan=c_chan,
                c_EA=EA, c_EB=EB, c_w=w)


def readout_side(cells_side, cuts, threshold=0.0):
    """One particle's cells as the readout delivers them, broadcast back to 60 layers: owner, ix, iy, k, e."""
    ch = channel_of(cuts)
    s = cells_side
    c_owner, c_tower, c_chan, (E,) = _group(s["owner"], s["ix"] * 128 + s["iy"], ch[s["k"]], (s["e"],))
    keep = E > threshold
    c_owner, c_tower, c_chan, E = (v[keep] for v in (c_owner, c_tower, c_chan, E))
    rep, k, w = _expand(c_owner, c_tower, c_chan, cuts)
    return dict(owner=c_owner[rep], ix=c_tower[rep] >> 7, iy=c_tower[rep] & 127, k=k, e=(E / w)[rep])


def frames(side, pos, n_owner):
    """Robi's frame origin per particle from the given cells: energy-weighted centre of its first hit layer, z0."""
    o, k, e = side["owner"], side["k"], side["e"]
    kmin = np.full(n_owner, L, dtype=np.int64)
    np.minimum.at(kmin, o, k)
    first = k == kmin[o]
    x = pos[0][side["ix"], side["iy"]].astype(np.float64)
    y = pos[1][side["ix"], side["iy"]].astype(np.float64)
    W = np.bincount(o, np.where(first, e, 0.0), minlength=n_owner)
    cnt = np.bincount(o, first.astype(np.float64), minlength=n_owner)
    xw, yw = np.bincount(o, np.where(first, e * x, 0.0), minlength=n_owner), np.bincount(o, np.where(first, e * y, 0.0), minlength=n_owner)
    xm, ym = np.bincount(o, np.where(first, x, 0.0), minlength=n_owner), np.bincount(o, np.where(first, y, 0.0), minlength=n_owner)
    x0 = np.where(W > 0, xw / np.where(W > 0, W, 1), xm / np.maximum(cnt, 1))
    y0 = np.where(W > 0, yw / np.where(W > 0, W, 1), ym / np.maximum(cnt, 1))
    return x0, y0, hits.Z_FIRST + hits.Z_PITCH * kmin


def table(P, rows, A, B, layout, frame="absolute", as_val=(), side_rows=None):
    """The lib's hit table (pandas) from merged rows (layout 'merged') or per-side rows (layout 'separate')."""
    pos = A["pos"]
    if layout == "merged":
        owner, ix, iy, k = rows["owner"], rows["ix"], rows["iy"], rows["k"]
        EA_row = rows["frac_a"].astype(np.float64)
        origin = np.where(EA_row == 1.0, "A", np.where(EA_row == 0.0, "B", "A+B"))
        cols = dict(x=pos[0][ix, iy].astype(np.float64), y=pos[1][ix, iy].astype(np.float64),
                    z=hits.Z_FIRST + hits.Z_PITCH * k, energy=rows["energy"], frac_a=rows["frac_a"])
        # exact origin from the channel sums (frac_a is float32)
        cA, cB = rows["c_EA"][rows["cell"]], rows["c_EB"][rows["cell"]]
        origin = np.where(cB == 0, "A", np.where(cA == 0, "B", "A+B"))
    else:
        parts = []
        for side in ("A", "B"):
            s = side_rows[side]
            part = dict(owner=s["owner"], ix=s["ix"], iy=s["iy"], k=s["k"], e=s["e"],
                        origin=np.full(len(s["owner"]), side))
            if frame in ("trans", "local"):
                x0, y0, z0 = frames(s, pos, len(P))
                x = pos[0][s["ix"], s["iy"]].astype(np.float64)
                y = pos[1][s["ix"], s["iy"]].astype(np.float64)
                z = hits.Z_FIRST + hits.Z_PITCH * s["k"]
                dx, dy, dz = x - x0[s["owner"]], y - y0[s["owner"]], z - z0[s["owner"]]
                if frame == "trans":
                    part.update(x_trans=dx, y_trans=dy, z_trans=dz)
                else:
                    S = A if side == "A" else B
                    sidx = P["index_a" if side == "A" else "index_b"].to_numpy(np.int64)[s["owner"]]
                    xl, yl, zl = local_from_translated(dx, dy, dz, S["theta"][sidx], S["phi"][sidx])
                    part.update(x_local=xl, y_local=yl, z_local=zl)
            parts.append(part)
        cat = lambda c: np.concatenate([p[c] for p in parts])  # noqa: E731
        owner = cat("owner")
        order = np.argsort(owner, kind="stable")
        owner, origin = owner[order], cat("origin")[order]
        ix, iy, k = cat("ix")[order], cat("iy")[order], cat("k")[order]
        cols = dict(x=pos[0][ix, iy].astype(np.float64), y=pos[1][ix, iy].astype(np.float64),
                    z=hits.Z_FIRST + hits.Z_PITCH * k, energy=cat("e")[order])
        for c in ("x_trans", "y_trans", "z_trans", "x_local", "y_local", "z_local"):
            if c in parts[0]:
                cols[c] = cat(c)[order]
    split = P["split"].to_numpy().astype(object)
    split = np.where(np.isin(split, list(as_val)), "val", split)
    df = pd.DataFrame({"event_number": P["pair"].to_numpy(np.int64)[owner], "split": pd.Categorical(split[owner]),
                       **cols, "particle_origin": pd.Categorical(origin, categories=["A", "B", "A+B"])})
    for c, src in (("incoming_momentum_A", "momentum_a"), ("incoming_momentum_B", "momentum_b")):
        df[c] = P[src].to_numpy(np.float64)[owner]
    for name, S, col in (("A", A, "index_a"), ("B", B, "index_b")):
        sidx = P[col].to_numpy(np.int64)[owner]
        df[f"incoming_theta_{name}"] = S["theta"][sidx]
        df[f"incoming_phi_{name}"] = S["phi"][sidx]
    df["overlap"] = P["overlap"].to_numpy(np.int64)[owner]
    return df
