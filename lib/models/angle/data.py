"""Hit tables, voxelization, batches and lattice augmentation."""

import numpy as np
import pandas as pd
import torch

from ...common.batches import lazy_batches
from ...common.coords import D4
from ...common.voxels import SparseVoxels
from . import config as cfg


class ParticleHitTable:

    def __init__(self, df):
        if not df.index.equals(pd.RangeIndex(len(df))):
            df = df.reset_index(drop=True)
        is_b = df["particle_origin"].to_numpy() != "A"
        event_ids = df["event_number"].to_numpy(np.int64)
        order = np.lexsort((is_b.astype(np.int8), event_ids))
        take = lambda col, dt: df[col].to_numpy(dt)[order]
        if "src_row" in df.columns:
            self.orig_row = take("src_row", np.int64)
            self.export_row = take("export_row", bool)
        else:
            self.orig_row = order.astype(np.int64)
            self.export_row = np.ones(len(order), dtype=bool)
        self.n_source_rows = int(self.export_row.sum())
        self.energy = take("energy", np.float32)
        self.x_std = take("x_std", np.float32)
        self.y_std = take("y_std", np.float32)
        self.z_std = take("z_std", np.float32)
        self.x = take("x", np.float64)
        self.y = take("y", np.float64)
        self.z = take("z", np.float64)
        self.ix = take("ix", np.int64)
        self.iy = take("iy", np.int64)
        self.iz = take("iz", np.int64)
        is_b = is_b[order]
        self.time = (
            np.where(
                is_b,
                take("earliest_contribution_time_B", np.float64),
                take("earliest_contribution_time_A", np.float64),
            )
            if cfg.USE_TIME_CHANNEL
            else None
        )
        event_ids = event_ids[order]
        self.combined_events = np.unique(event_ids)
        self.hit_combined_local = np.searchsorted(self.combined_events, event_ids)
        pkey = event_ids * 2 + is_b.astype(np.int64)
        uniq, self.start_idx, counts = np.unique(pkey, return_index=True, return_counts=True)
        self.end_idx = self.start_idx + counts
        self.particle_event_number = uniq // 2
        self.particle_is_b = (uniq % 2).astype(bool)
        self.particle_combined_local = np.searchsorted(
            self.combined_events, self.particle_event_number
        )
        self.hit_particle = np.repeat(np.arange(len(uniq), dtype=np.int64), counts)
        first = self.start_idx

        def per_particle(prefix):
            a = take(prefix + "A", np.float64)[first]
            b = take(prefix + "B", np.float64)[first]
            return np.where(self.particle_is_b, b, a)

        self.theta = per_particle(cfg.TARGET_COLUMN_PREFIX)
        self.phi = per_particle("incoming_phi_")
        self.momentum = per_particle("incoming_momentum_")

    def n_events(self):
        return len(self.start_idx)

    def slice_for(self, local_id):
        return slice(self.start_idx[local_id], self.end_idx[local_id])


def hit_polar_angle(x, y, z):
    return np.arctan2(np.hypot(x, y), z)


class VoxelStore(SparseVoxels):
    """Occupied voxels of every single-particle event (common/voxels.py) with the channels
    energy, extra (hit count, spread, max-hit share, energy-weighted dx, dy, dz) and geo
    (voxel polar angle seen from the origin, its spread, time since the first voxel)."""

    DENSE = ("energy", "occ", "extra", "geo")

    def __init__(self, table, grid_size, limit):
        g = grid_size
        g3 = g**3
        n = table.n_events()
        bin_size = 2.0 * limit / g
        vox = (table.ix * g + table.iy) * g + table.iz
        key = table.hit_particle * g3 + vox
        ukey, inv = np.unique(key, return_inverse=True)
        m = ukey.size
        e = table.energy.astype(np.float64)
        e_sum = np.bincount(inv, weights=e, minlength=m)
        e_safe = np.maximum(e_sum, 1e-12)
        n_hit = np.bincount(inv, minlength=m).astype(np.float64)

        def centre(idx):
            return (idx.astype(np.float64) + 0.5) * bin_size - limit

        off_x = table.x_std.astype(np.float64) - centre(table.ix)
        off_y = table.y_std.astype(np.float64) - centre(table.iy)
        off_z = table.z_std.astype(np.float64) - centre(table.iz)
        v_dx = np.bincount(inv, weights=e * off_x, minlength=m) / e_safe
        v_dy = np.bincount(inv, weights=e * off_y, minlength=m) / e_safe
        v_dz = np.bincount(inv, weights=e * off_z, minlength=m) / e_safe
        r2 = np.bincount(inv, weights=e * (off_x * off_x + off_y * off_y), minlength=m) / e_safe
        v_spread = np.sqrt(np.maximum(r2 - (v_dx * v_dx + v_dy * v_dy), 0.0)) / bin_size
        sort_idx = np.argsort(inv, kind="stable")
        group_start = np.searchsorted(inv[sort_idx], np.arange(m))
        max_e = np.maximum.reduceat(e[sort_idx], group_start)
        v_emax = max_e / e_safe
        theta_hit = hit_polar_angle(table.x, table.y, table.z)
        theta_v = np.bincount(inv, weights=e * theta_hit, minlength=m) / e_safe
        theta2 = np.bincount(inv, weights=e * theta_hit * theta_hit, minlength=m) / e_safe
        theta_spread = np.sqrt(np.maximum(theta2 - theta_v * theta_v, 0.0))
        pid = ukey // g3
        if cfg.USE_TIME_CHANNEL:
            t_vox = np.minimum.reduceat(table.time[sort_idx], group_start)
            t_event = np.full(n, np.inf)
            np.minimum.at(t_event, pid, t_vox)
            t_rel = np.clip(t_vox - t_event[pid], 0.0, cfg.TIME_CLIP_NS)
        else:
            t_rel = np.zeros(m)                         # not an input (USE_TIME_CHANNEL off)
        super().__init__(
            pid,
            ukey % g3,
            n,
            g,
            bin_size,
            dict(
                energy=e_sum,
                extra=np.column_stack(
                    (n_hit, v_spread, v_emax, v_dx / bin_size, v_dy / bin_size, v_dz / bin_size)
                ),
                geo=np.column_stack((theta_v, theta_spread, t_rel)),
            ),
        )
        self.hit_voxel = vox
        self.hit_theta = theta_hit
        occ_count = self.n_occupied()
        print(
            f"Voxelized {n:,} single-particle events: {m:,} occupied voxels, {occ_count.mean():.1f} per event (min {occ_count.min()}, max {occ_count.max()}), {table.energy.size / m:.1f} hits per occupied voxel"
        )


def compute_training_stats(store, train_ids):
    e = store.values("energy", train_ids)[:, 0].astype(np.float64)
    t = store.values("geo", train_ids)[:, 0].astype(np.float64)
    return dict(
        energy_mean=float(e.mean()),
        energy_std=float(e.std()),
        theta_v_mean=float(t.mean()),
        theta_v_std=float(t.std()),
    )


def total_input_channels():
    return (
        5
        + (cfg.N_EXTRA_CHANNELS if cfg.USE_SUBVOXEL_CHANNELS else 0)
        + (cfg.N_GEO_CHANNELS if cfg.USE_GEOMETRIC_ANGLE_CHANNELS else 0)
        + (1 if cfg.USE_TIME_CHANNEL else 0)
    )


def extra_channel_offset():
    return 5


def geo_channel_offset():
    return 5 + (cfg.N_EXTRA_CHANNELS if cfg.USE_SUBVOXEL_CHANNELS else 0)


def build_features(energy, occ, extra, geo, coord_grids, stats):
    bsz = energy.shape[0]
    g = energy.shape[2]
    std_energy = (energy - float(stats["energy_mean"])) / float(stats["energy_std"])
    xg, yg, zg = (grid.to(energy.device) for grid in coord_grids)
    shape = (bsz, 1, g, g, g)
    channels = [std_energy, occ, xg.expand(shape), yg.expand(shape), zg.expand(shape)]
    if cfg.USE_SUBVOXEL_CHANNELS:
        scaled = extra.clone()
        scaled[:, 0:1] = scaled[:, 0:1] / float(cfg.NHIT_SCALE)
        channels.append(scaled)
    if cfg.USE_GEOMETRIC_ANGLE_CHANNELS:
        theta_std = (geo[:, 0:1] - float(stats["theta_v_mean"])) / float(stats["theta_v_std"]) * occ
        spread = geo[:, 1:2] / float(cfg.THETA_SPREAD_SCALE)
        channels.append(theta_std)
        channels.append(spread)
    if cfg.USE_TIME_CHANNEL:
        t = geo[:, 2:3]
        t = torch.where(occ > 0.5, t, torch.full_like(t, cfg.TIME_CLIP_NS))
        channels.append(t / float(cfg.TIME_SCALE_NS))
    return torch.cat(channels, dim=1)


def build_batches(store, table, event_ids, batch_size, shuffle, seed, coord_grids, stats):
    """Lazy batches: the inputs are built from the device rows when batch["x"] is read."""

    def build(ids):
        return build_features(*store.dense(ids, VoxelStore.DENSE), coord_grids, stats)

    return lazy_batches(
        build, table.theta, event_ids, batch_size, shuffle, seed, store.gpu["vidx"].device
    )


def d4_forward_features(x, k, flip, coord_grids):
    if k == 0 and (not flip):
        return x
    out = x
    if k:
        out = torch.rot90(out, k, dims=(2, 3))
    if flip:
        out = torch.flip(out, dims=[2])
    out = out.clone()
    if cfg.USE_SUBVOXEL_CHANNELS:
        ix = extra_channel_offset() + cfg.EXTRA_DX_INDEX
        iy = extra_channel_offset() + cfg.EXTRA_DY_INDEX
        dx = out[:, ix].clone()
        dy = out[:, iy].clone()
        if k == 1:
            dx, dy = (-dy, dx)
        elif k == 2:
            dx, dy = (-dx, -dy)
        elif k == 3:
            dx, dy = (dy, -dx)
        if flip:
            dx = -dx
        out[:, ix] = dx
        out[:, iy] = dy
    g = out.shape[2]
    shape = (out.shape[0], 1, g, g, g)
    xg, yg, zg = (c.to(out.device, out.dtype) for c in coord_grids)
    out[:, 2:3] = xg.expand(shape)
    out[:, 3:4] = yg.expand(shape)
    out[:, 4:5] = zg.expand(shape)
    return out


def apply_xy_lattice_augmentation(x, rng, coord_grids, symmetry=D4):
    bsz = x.shape[0]
    elem = rng.integers(0, len(symmetry), size=bsz)
    out = x.clone()
    for e, (k, flip) in enumerate(symmetry):
        sel = np.nonzero(elem == e)[0]
        if sel.size == 0 or (k == 0 and not flip):
            continue
        idx = torch.from_numpy(sel)
        out[idx] = d4_forward_features(x[idx], k, flip, coord_grids)
    return out


def assert_linear_energy_channel(features, dense_energy, stats):
    expected = (dense_energy - float(stats["energy_mean"])) / float(stats["energy_std"])
    actual = features[:, 0:1]
    max_dev = float((actual - expected).abs().max())
    if not max_dev < 1e-05:
        raise RuntimeError(
            f"Input energy channel is NOT the linearly standardized raw voxel energy (max deviation {max_dev:.3e})."
        )
    log_variant = (torch.log1p(dense_energy.clamp_min(0.0)) - float(stats["energy_mean"])) / float(
        stats["energy_std"]
    )
    sqrt_variant = (torch.sqrt(dense_energy.clamp_min(0.0)) - float(stats["energy_mean"])) / float(
        stats["energy_std"]
    )
    print(
        f"Input energy channel verified LINEAR (deviation {max_dev:.2e}; distance from sqrt variant {float((actual - sqrt_variant).abs().max()):.4f}; from log1p variant {float((actual - log_variant).abs().max()):.4f})"
    )
