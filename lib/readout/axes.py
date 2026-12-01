"""A classical two-shower segmentation for any longitudinal partition: two shower axes through the interaction point.

Both particles come from the interaction point, so each shower axis is a straight line through it: at depth z (mm from
the IP) the axis of shower k is at s_k * z in x and y. A readout cell i (tower centre x_i, y_i; channel centre z_i;
energy E_i) belongs to shower k with the responsibility of a two-component mixture with a Gaussian lateral profile,
    r_ik ~ pi_k / sigma_k^2 * exp(-|(x_i, y_i) - s_k z_i|^2 / (2 sigma_k^2)),
fitted by expectation-maximisation with energy weights (the slope s_k is a weighted least-squares fit through the IP,
sigma_k the weighted lateral RMS with a floor). Several starts; the one with the highest likelihood is kept. Nothing is
trained, so the result has no seed spread; the partition enters through the depths z_i and the merged energies E_i.
"""

import numpy as np

Z0, PITCH = 3662.4, 20.5            # mm: first layer and layer pitch
SIGMA_FLOOR = 15.0                  # mm


def fit_event(x, y, z, e, starts=6, iters=40, rng=None, free=False):
    """Responsibility of component 0 for every cell of one event (x, y, z in mm, e in GeV).
    free: each axis is a free straight line (offset and slope) instead of a line through the IP."""
    if free:
        return fit_event_free(x, y, z, e, starts, iters, rng)
    rng = np.random.default_rng(0) if rng is None else rng
    pos = np.stack([x, y], 1)
    w = e / e.sum()
    order = np.argsort(-e)
    best_ll, best_r = -np.inf, None
    for s in range(starts):
        # start: the most energetic cell, and a cell far from it chosen with probability ~ energy x distance^2
        i0 = order[0] if s == 0 else rng.choice(len(e), p=w)
        d2 = ((pos / z[:, None] - pos[i0] / z[i0]) ** 2).sum(1)
        p = w * d2
        if p.sum() <= 0:
            return np.full(len(e), 0.5)
        i1 = rng.choice(len(e), p=p / p.sum())
        slopes = np.stack([pos[i0] / z[i0], pos[i1] / z[i1]])
        sig = np.array([50.0, 50.0])
        pi = np.array([0.5, 0.5])
        for _ in range(iters):
            d2k = ((pos[:, None, :] - slopes[None] * z[:, None, None]) ** 2).sum(2)          # (n, 2)
            logp = np.log(pi)[None] - np.log(sig ** 2)[None] - d2k / (2 * sig[None] ** 2)
            m = logp.max(1, keepdims=True)
            r = np.exp(logp - m)
            r /= r.sum(1, keepdims=True)
            wk = w[:, None] * r                                                                 # (n, 2)
            sw = wk.sum(0) + 1e-12
            slopes = (wk[:, :, None] * pos[:, None, :] * z[:, None, None]).sum(0) / ((wk * z[:, None] ** 2).sum(0)[:, None] + 1e-12)
            d2k = ((pos[:, None, :] - slopes[None] * z[:, None, None]) ** 2).sum(2)
            sig = np.maximum(np.sqrt((wk * d2k).sum(0) / (2 * sw)), SIGMA_FLOOR)
            pi = np.clip(sw, 1e-3, None)
            pi /= pi.sum()
        ll = (w * (m[:, 0] + np.log((np.exp(logp - m)).sum(1)))).sum()
        if ll > best_ll:
            best_ll, best_r = ll, r[:, 0].copy()
    return best_r


def fit_event_free(x, y, z, e, starts=6, iters=40, rng=None):
    """As fit_event, with axes (x, y) = a_k + b_k (z - z_mean): weighted least squares in z."""
    rng = np.random.default_rng(0) if rng is None else rng
    pos = np.stack([x, y], 1)
    w = e / e.sum()
    zm = (w * z).sum()
    dz = z - zm
    order = np.argsort(-e)
    best_ll, best_r = -np.inf, None
    for s in range(starts):
        i0 = order[0] if s == 0 else rng.choice(len(e), p=w)
        d2 = ((pos - pos[i0]) ** 2).sum(1)
        p = w * d2
        if p.sum() <= 0:
            return np.full(len(e), 0.5)
        i1 = rng.choice(len(e), p=p / p.sum())
        A = np.stack([pos[i0], pos[i1]])                       # offsets at z_mean
        Bs = np.zeros((2, 2))                                  # slopes
        sig = np.array([50.0, 50.0])
        pi = np.array([0.5, 0.5])
        for _ in range(iters):
            cen = A[None] + Bs[None] * dz[:, None, None]       # (n, 2 comps, 2 coords)
            d2k = ((pos[:, None, :] - cen) ** 2).sum(2)
            logp = np.log(pi)[None] - np.log(sig ** 2)[None] - d2k / (2 * sig[None] ** 2)
            m = logp.max(1, keepdims=True)
            r = np.exp(logp - m)
            r /= r.sum(1, keepdims=True)
            wk = w[:, None] * r
            sw = wk.sum(0) + 1e-12
            zk = (wk * dz[:, None]).sum(0) / sw                # weighted mean of dz per component
            pk = (wk[:, :, None] * pos[:, None, :]).sum(0) / sw[:, None]
            vz = (wk * (dz[:, None] - zk[None]) ** 2).sum(0) + 1e-9
            cov = (wk[:, :, None] * (dz[:, None, None] - zk[None, :, None]) * (pos[:, None, :] - pk[None])).sum(0)
            Bs = cov / vz[:, None]
            A = pk - Bs * zk[:, None]
            cen = A[None] + Bs[None] * dz[:, None, None]
            d2k = ((pos[:, None, :] - cen) ** 2).sum(2)
            sig = np.maximum(np.sqrt((wk * d2k).sum(0) / (2 * sw)), SIGMA_FLOOR)
            pi = np.clip(sw, 1e-3, None)
            pi /= pi.sum()
        ll = (w * (m[:, 0] + np.log((np.exp(logp - m)).sum(1)))).sum()
        if ll > best_ll:
            best_ll, best_r = ll, r[:, 0].copy()
    return best_r


def segment(cells, events, cuts, pos_mm, free=False):
    """Per-layer MAE (better orientation) of the axis fit for the events `events` of a cells dict, partition `cuts`."""
    C = len(cuts) - 1
    lut = np.repeat(np.arange(C), np.diff(cuts))
    zc = Z0 + PITCH * (cuts[:-1] + cuts[1:]) / 2.0                     # channel centre (mm)
    out = np.empty(len(events))
    for j, ev in enumerate(events):
        rng = np.random.default_rng(int(ev))                    # per event: independent of how events are chunked
        a, b = cells["ptr"][ev], cells["ptr"][ev + 1]
        ix, iy, k = cells["ix"][a:b].astype(np.int64), cells["iy"][a:b].astype(np.int64), cells["k"][a:b].astype(np.int64)
        ea, eb = cells["ea"][a:b], cells["eb"][a:b]
        e_cell = ea + eb
        key = (ix * 128 + iy) * 64 + lut[k]
        uk, inv = np.unique(key, return_inverse=True)
        E = np.bincount(inv, weights=e_cell)
        tx, ty, tc = (uk // 64) // 128, (uk // 64) % 128, uk % 64
        x, y, z = pos_mm[0, tx, ty], pos_mm[1, tx, ty], zc[tc]
        p = fit_event(x, y, z, E, rng=rng, free=free) if len(E) > 1 else np.full(len(E), 0.5)
        f = ea / e_cell
        wcell = e_cell / e_cell.sum()
        out[j] = min((wcell * np.abs(p[inv] - f)).sum(), (wcell * np.abs(1 - p[inv] - f)).sum())
    return out
