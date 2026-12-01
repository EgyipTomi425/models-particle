"""Hit tables of a balanced pair set (lib/pairgen) for the lib's old models, built in memory (no large CSV).

The cells of every shower come from the shower store (lib/cache/readout_single_<particle>_k<keep>.npz), the pairs
from lib/cache/pairgen_out/<set>/pairs.csv. Positions are the tile centres of the tower lattice (exact to 0.01 mm),
z = 3662.4 + 20.5 * layer. Two layouts:

- "merged": one row per hit cell of the A+B event, as a readout sees it. A cell reached by both showers holds
  E_A + E_B, particle_origin "A+B" and frac_a = E_A / (E_A + E_B) (frac_a is 1 or 0 elsewhere). Used for the
  segmentation model in detector (absolute) coordinates.
- "separate": the cells of A and of B as separate rows (a cell of both appears twice, with its A and its B energy).
  This is the layout of the old combined files after their A+B rows were split. It adds the translated and local
  coordinates of each particle's own frame (Robi's formula, lib/common/coords.py and lib/common/combine.py):
  - origin: the energy-weighted centre of the particle's first (lowest) hit layer;
  - local: then rotated by its incident (theta, phi).
  Used for the angle and energy models and for segmentation in the trans/local frames. Those segmentation
  frames place every hit in the frame of the particle that made it, i.e. they need the truth labels as input.

Columns: event_number (the pair id), split, x, y, z, [x_trans, y_trans, z_trans], [x_local, y_local, z_local], energy,
particle_origin, [frac_a], incoming_momentum_A/B, incoming_theta_A/B, incoming_phi_A/B, overlap. There is no
contribution time: it must never be a model input.
"""

import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..common.coords import local_from_translated  # noqa: E402

LIB = Path(__file__).resolve().parents[1]
CACHE = LIB / "cache"
STORE = {"p": "proton", "pi": "pion", "e": "electron"}
Z_FIRST, Z_PITCH = 3662.4, 20.5
_STORES = {}


def species(set_name):
    """('proton', 'pion') for 'ppi_k0.2' etc."""
    s = set_name.split("_k")[0]
    for a in ("pi", "p", "e"):
        if s.startswith(a) and s[len(a):] in ("pi", "p", "e"):
            return STORE[a], STORE[s[len(a):]]
    raise ValueError(f"unknown pair set {set_name}")


def store(particle, keep):
    """The shower store with the per-shower frame origin (x0, y0, z0) of Robi's translated frame."""
    key = (particle, keep)
    if key not in _STORES:
        d = dict(np.load(CACHE / f"readout_single_{particle}_k{keep}.npz"))
        ptr = d["ptr"]
        n = np.diff(ptr)
        if (n <= 0).any():
            raise ValueError("a shower without cells")
        sh = np.repeat(np.arange(len(n)), n)
        k = d["k"].astype(np.int64)
        kmin = np.minimum.reduceat(k, ptr[:-1])
        x = d["pos"][0][d["ix"], d["iy"]].astype(np.float64)
        y = d["pos"][1][d["ix"], d["iy"]].astype(np.float64)
        w = np.where(k == kmin[sh], d["e"].astype(np.float64), 0.0)
        cnt = np.bincount(sh, (k == kmin[sh]).astype(np.float64), minlength=len(n))
        W = np.bincount(sh, w, minlength=len(n))
        # energy-weighted centre of the first layer; the plain mean if its energies sum to zero
        x0 = np.where(W > 0, np.bincount(sh, w * x, minlength=len(n)) / np.where(W > 0, W, 1.0),
                      np.bincount(sh, (k == kmin[sh]) * x, minlength=len(n)) / cnt)
        y0 = np.where(W > 0, np.bincount(sh, w * y, minlength=len(n)) / np.where(W > 0, W, 1.0),
                      np.bincount(sh, (k == kmin[sh]) * y, minlength=len(n)) / cnt)
        d["x0"], d["y0"], d["z0"] = x0, y0, Z_FIRST + Z_PITCH * kmin
        _STORES[key] = d
    return _STORES[key]


def gather(ptr, idx):
    """Cell rows of the showers idx (in this order) and, per row, its position in idx."""
    n = ptr[idx + 1] - ptr[idx]
    owner = np.repeat(np.arange(len(idx)), n)
    rows = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n) + np.repeat(ptr[idx], n)
    return rows, owner


def pairs(set_name, splits):
    p = pd.read_csv(CACHE / "pairgen_out" / set_name / "pairs.csv")
    return p[p.split.isin(splits)].reset_index(drop=True)


def pair_hits(set_name, splits=("train", "val"), mode="merged", frames=("absolute",), keep="0.2", limit=None,
              as_val=(), seed=0):
    """The hit table of the pairs of the given splits.

    limit: at most this many pairs per split (a reproducible random subset; for tests).
    as_val: splits whose rows are labelled "val" in the split column (e.g. ("test",) to evaluate a trained model on
    the test pairs with the lib's validation code). The other rows keep their split.
    """
    sa, sb = species(set_name)
    A, B = store(sa, keep), store(sb, keep)
    P = pairs(set_name, splits)
    if limit:
        rng = np.random.default_rng(seed)
        keep_rows = [np.sort(rng.permutation(np.flatnonzero(P.split.to_numpy() == s))[:limit]) for s in splits]
        P = P.iloc[np.sort(np.concatenate(keep_rows))].reset_index(drop=True)
    pair_id = P["pair"].to_numpy(np.int64)
    parts = []
    for side, S, col in (("A", A, "index_a"), ("B", B, "index_b")):
        idx = P[col].to_numpy(np.int64)
        rows, owner = gather(S["ptr"], idx)
        part = dict(owner=owner, ix=S["ix"][rows].astype(np.int64), iy=S["iy"][rows].astype(np.int64),
                    k=S["k"][rows].astype(np.int64), e=S["e"][rows].astype(np.float64), side=side)
        if mode == "separate" and ("trans" in frames or "local" in frames):
            sidx = idx[owner]
            pos = S["pos"]
            x = pos[0][part["ix"], part["iy"]].astype(np.float64)
            y = pos[1][part["ix"], part["iy"]].astype(np.float64)
            z = Z_FIRST + Z_PITCH * part["k"]
            dx, dy, dz = x - S["x0"][sidx], y - S["y0"][sidx], z - S["z0"][sidx]
            if "trans" in frames:
                part.update(x_trans=dx, y_trans=dy, z_trans=dz)
            if "local" in frames:
                xl, yl, zl = local_from_translated(dx, dy, dz, S["theta"][sidx], S["phi"][sidx])
                part.update(x_local=xl, y_local=yl, z_local=zl)
        parts.append(part)
    pos = A["pos"]
    if mode == "merged":
        # one row per (pair, cell); the A and B energies of a shared cell are summed
        owner = np.concatenate([parts[0]["owner"], parts[1]["owner"]])
        cell = np.concatenate([(p["ix"] * 128 + p["iy"]) * 64 + p["k"] for p in parts])
        ea = np.concatenate([parts[0]["e"], np.zeros(len(parts[1]["e"]))])
        eb = np.concatenate([np.zeros(len(parts[0]["e"])), parts[1]["e"]])
        key = owner * (1 << 20) + cell
        order = np.argsort(key, kind="stable")
        key = key[order]
        first = np.concatenate([[True], key[1:] != key[:-1]])
        starts = np.flatnonzero(first)
        EA, EB = np.add.reduceat(ea[order], starts), np.add.reduceat(eb[order], starts)
        uk = key[starts]
        owner, cell = uk >> 20, uk & ((1 << 20) - 1)
        ix, iy, k = cell >> 13, (cell >> 6) & 127, cell & 63
        E = EA + EB
        origin = np.where(EB == 0, "A", np.where(EA == 0, "B", "A+B"))
        cols = dict(x=pos[0][ix, iy].astype(np.float64), y=pos[1][ix, iy].astype(np.float64),
                    z=Z_FIRST + Z_PITCH * k, energy=E, frac_a=(EA / E).astype(np.float32))
    elif mode == "separate":
        owner = np.concatenate([p["owner"] for p in parts])
        ix = np.concatenate([p["ix"] for p in parts])
        iy = np.concatenate([p["iy"] for p in parts])
        k = np.concatenate([p["k"] for p in parts])
        origin = np.concatenate([np.full(len(p["owner"]), p["side"]) for p in parts])
        cols = dict(x=pos[0][ix, iy].astype(np.float64), y=pos[1][ix, iy].astype(np.float64),
                    z=Z_FIRST + Z_PITCH * k, energy=np.concatenate([p["e"] for p in parts]))
        for c in ("x_trans", "y_trans", "z_trans", "x_local", "y_local", "z_local"):
            if c in parts[0]:
                cols[c] = np.concatenate([p[c] for p in parts])
        order = np.argsort(owner, kind="stable")      # rows grouped by event, A rows before B rows
        owner, origin = owner[order], origin[order]
        cols = {c: v[order] for c, v in cols.items()}
    else:
        raise ValueError(mode)
    split = P["split"].to_numpy().astype(object)
    split = np.where(np.isin(split, list(as_val)), "val", split)
    ev = dict(event_number=pair_id[owner], split=pd.Categorical(split[owner]))
    df = pd.DataFrame({**ev, **cols, "particle_origin": pd.Categorical(origin, categories=["A", "B", "A+B"])})
    for c, src in (("incoming_momentum_A", "momentum_a"), ("incoming_momentum_B", "momentum_b")):
        df[c] = P[src].to_numpy(np.float64)[owner]
    for name, S, col in (("A", A, "index_a"), ("B", B, "index_b")):
        sidx = P[col].to_numpy(np.int64)[owner]
        df[f"incoming_theta_{name}"] = S["theta"][sidx]
        df[f"incoming_phi_{name}"] = S["phi"][sidx]
    df["overlap"] = P["overlap"].to_numpy(np.int64)[owner]
    return df
