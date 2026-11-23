"""Physics features of single-particle showers for the surrogates, in the model's own frame."""

import numpy as np

PARTICLE_FEATURES = [
    "E_sum",
    "n_hits",
    "n_voxels",
    "centroid_x",
    "centroid_y",
    "centroid_z",
    "centroid_r",
    "centroid_theta",
    "z_first",
    "shower_depth",
    "rms_z",
    "rms_r",
    "max_hit_frac",
    "early_frac",
]
EARLY_DEPTH_MM = 250.0


def particle_features(table, store):
    """(names, matrix) with one row per single-particle event of a ParticleHitTable."""
    n = table.n_events()
    hp = table.hit_particle
    e = table.energy.astype(np.float64)
    x, y, z = table.x, table.y, table.z

    def wsum(v):
        return np.bincount(hp, weights=e * v, minlength=n)

    e_sum = np.bincount(hp, weights=e, minlength=n)
    safe = np.maximum(e_sum, 1e-30)
    n_hits = np.bincount(hp, minlength=n).astype(np.float64)
    n_voxels = store.n_occupied().astype(np.float64)
    cx, cy, cz = wsum(x) / safe, wsum(y) / safe, wsum(z) / safe
    rms_z = np.sqrt(np.maximum(wsum((z - cz[hp]) ** 2) / safe, 0.0))
    rms_r = np.sqrt(np.maximum(wsum((x - cx[hp]) ** 2 + (y - cy[hp]) ** 2) / safe, 0.0))
    z_first = np.full(n, np.inf)
    np.minimum.at(z_first, hp, z)
    e_max = np.zeros(n)
    np.maximum.at(e_max, hp, e)
    early = np.bincount(hp, weights=e * (z < z_first[hp] + EARLY_DEPTH_MM), minlength=n)
    centroid_r = np.hypot(cx, cy)
    matrix = np.stack(
        [
            e_sum,
            n_hits,
            n_voxels,
            cx,
            cy,
            cz,
            centroid_r,
            np.arctan2(centroid_r, cz),
            z_first,
            cz - z_first,
            rms_z,
            rms_r,
            e_max / safe,
            early / safe,
        ],
        axis=1,
    )
    return list(PARTICLE_FEATURES), matrix
