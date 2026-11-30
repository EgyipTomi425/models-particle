"""Cells of the combined A+B events on the absolute tower lattice of the LFHCal (particle issue #3).

Towers get integer lattice coordinates, without any per-event shift or standardisation:
- the row index iy is the rank of the tower's y among the distinct rows (104 rows, steps 48.6 / 52.4 mm);
- the column index ix is the rank of its x among the clusters of x positions; positions within 15 mm share a column
  (module rows are staggered by 4.4 mm).
On the combined data this maps the 8,752 towers to 8,752 distinct lattice points (checked in `lattice`); neighbours in a
row are one index apart except across the beam hole. The physical position (mm) of every lattice point is kept as an
input of the network, since the tower pitch varies (46-59 mm) at module boundaries.

A cell is (event, tower, layer). A and B rows of the same cell are summed, as the detector would read them; the truth is
kept as E_A and E_B per cell.
"""

import numpy as np

from . import oracle

LATTICE = 112                       # the 104 x 104 lattice, padded for three halvings
X_CLUSTER_MM = 15.0


def lattice(xs, ys):
    """Column and row index functions from all distinct tower positions (mm), with the lattice-point positions."""
    xs, ys = np.unique(np.round(xs, 2)), np.unique(np.round(ys, 2))
    cl = np.concatenate([[0], np.cumsum(np.diff(xs) > X_CLUSTER_MM)])
    n_x, n_y = int(cl.max()) + 1, len(ys)
    assert n_x <= LATTICE and n_y <= LATTICE, (n_x, n_y)
    x_centre = np.array([xs[cl == c].mean() for c in range(n_x)])
    return xs, cl, ys, x_centre


def to_index(values, keys, index):
    """Map positions to indices by exact lookup of the rounded value (raises on an unknown position)."""
    v = np.round(values, 2)
    pos = np.searchsorted(keys, v)
    pos = np.clip(pos, 0, len(keys) - 1)
    assert np.all(keys[pos] == v), "position not on the tower lattice"
    return index[pos]


def build_cells(name):
    """Cell arrays of a combined dataset, sorted by event. Returns a dict of numpy arrays and per-event quantities."""
    df, n_ab, mismatch = oracle.load_combined(name)
    x, y, z = df.x.to_numpy(np.float64), df.y.to_numpy(np.float64), df.z.to_numpy(np.float64)
    xs, cl, ys, x_centre = lattice(x, y)
    ix = to_index(x, xs, cl).astype(np.int64)
    iy = to_index(y, ys, np.arange(len(ys))).astype(np.int64)
    # every physical tower must sit on its own lattice point
    towers = np.unique(np.stack([np.round(x, 2), np.round(y, 2)], 1), axis=0)
    t_ix = to_index(towers[:, 0], xs, cl)
    t_iy = to_index(towers[:, 1], ys, np.arange(len(ys)))
    assert len(np.unique(t_ix * LATTICE + t_iy)) == len(towers), "two towers on one lattice point"
    k = np.rint((z - oracle.Z_FIRST) / oracle.PITCH).astype(np.int64)
    assert k.min() >= 0 and k.max() < oracle.N_LAYERS and np.abs(z - (oracle.Z_FIRST + oracle.PITCH * k)).max() < 0.05
    ev_num, m = np.unique(df.event_number.to_numpy(), return_inverse=True)
    e = df.energy.to_numpy(np.float64)
    is_a = (df.particle_origin == "A").to_numpy()
    key = ((m * LATTICE + ix) * LATTICE + iy) * oracle.N_LAYERS + k
    ukey, inv = np.unique(key, return_inverse=True)          # sorted: by event, then tower, then layer
    ea = np.bincount(inv, weights=np.where(is_a, e, 0.0), minlength=len(ukey))
    eb = np.bincount(inv, weights=np.where(is_a, 0.0, e), minlength=len(ukey))
    c_k = ukey % oracle.N_LAYERS
    rest = ukey // oracle.N_LAYERS
    c_iy = rest % LATTICE
    rest //= LATTICE
    c_ix = rest % LATTICE
    c_m = rest // LATTICE
    M = len(ev_num)
    ptr = np.searchsorted(c_m, np.arange(M + 1))
    # lattice-point positions (mm) of the towers that exist; 0 elsewhere, with an existence mask
    pos = np.zeros((2, LATTICE, LATTICE), np.float32)
    exists = np.zeros((LATTICE, LATTICE), np.float32)
    pos[0, t_ix, t_iy] = towers[:, 0]
    pos[1, t_ix, t_iy] = towers[:, 1]
    exists[t_ix, t_iy] = 1.0
    first = df.groupby(m, sort=True).first()
    E_tot = np.bincount(c_m, weights=ea + eb, minlength=M)
    assert np.allclose(E_tot, np.bincount(m, weights=e, minlength=M), rtol=1e-12, atol=0)
    return dict(ev=c_m.astype(np.int32), ix=c_ix.astype(np.int16), iy=c_iy.astype(np.int16), k=c_k.astype(np.int8),
                ea=ea, eb=eb, ptr=ptr.astype(np.int64), event_number=ev_num, E_tot=E_tot,
                overlap=first.overlap.to_numpy(np.int64), pos=pos, exists=exists,
                stats=np.array([len(towers), n_ab, int(np.sum((ea > 0) & (eb > 0)))]), split_mismatch=np.array(mismatch))


def split_of(event_number):
    """Deterministic split by event number: 70 % train, 15 % val_opt, 15 % test (Knuth multiplicative hash)."""
    u = ((np.asarray(event_number, dtype=np.uint64) * np.uint64(2654435761)) % np.uint64(2 ** 32)).astype(np.float64) / 2 ** 32
    return np.where(u < 0.70, 0, np.where(u < 0.85, 1, 2))
