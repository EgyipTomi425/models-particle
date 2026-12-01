"""Hit tables, voxelization, batches and lattice augmentation."""

import numpy as np
import pandas as pd
import torch

from ...common.batches import lazy_batches
from ...common.coords import D4
from ...common.layers import hit_slots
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
        # each hit's own particle time; relative to the particle's first hit it is shower
        # structure (late neutron energy), the absolute value would be a time of flight
        self.time = (
            np.where(
                is_b,
                take("earliest_contribution_time_B", np.float64),
                take("earliest_contribution_time_A", np.float64),
            )
            if cfg.USE_TIME_FEATURE and "earliest_contribution_time_A" in df.columns
            else None
        )
        event_ids = event_ids[order]
        self.combined_events = np.unique(event_ids)
        self.hit_combined_local = np.searchsorted(self.combined_events, event_ids)
        pkey = event_ids * 2 + is_b.astype(np.int64)
        uniq, self.start_idx, counts = np.unique(pkey, return_index=True, return_counts=True)
        self.end_idx = self.start_idx + counts
        self.n_hits_per_event = counts.astype(np.int64)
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

        self.momentum = per_particle(cfg.TARGET_COLUMN_PREFIX)
        self.theta = per_particle("incoming_theta_")
        self.overlap = take("overlap", np.int64)[first] if "overlap" in df.columns else None
        self.energy_sum = np.bincount(
            self.hit_particle, weights=self.energy.astype(np.float64), minlength=len(uniq)
        )

    def n_events(self):
        return len(self.start_idx)

    def slice_for(self, local_id):
        return slice(self.start_idx[local_id], self.end_idx[local_id])


class VoxelStore(SparseVoxels):
    """Occupied voxels of every single-particle event (common/voxels.py): the voxel energy
    and, with n_slots > 0, the n_slots most energetic hits of the voxel as slot features: hit
    energy / hit_scale, in-voxel xy radius and z offset, time since the particle's first hit."""

    N_HIT_FEATURES = 4

    def __init__(self, table, grid_size, limit, n_slots=0, hit_scale=1.0):
        g = grid_size
        g3 = g**3
        n = table.n_events()
        bin_size = 2.0 * limit / g
        vox = (table.ix * g + table.iy) * g + table.iz
        key = table.hit_particle * g3 + vox
        ukey, inv = np.unique(key, return_inverse=True)
        m = ukey.size
        e = table.energy.astype(np.float64)
        channels = dict(energy=np.bincount(inv, weights=e, minlength=m))
        self.n_slots = int(n_slots)
        if self.n_slots:
            centre = lambda idx: (idx.astype(np.float64) + 0.5) * bin_size - limit
            off_x = table.x_std - centre(table.ix)
            off_y = table.y_std - centre(table.iy)
            off_z = table.z_std - centre(table.iz)
            feats = [e / float(hit_scale), np.hypot(off_x, off_y) / bin_size, off_z / bin_size]
            if cfg.USE_TIME_FEATURE:
                t_first = np.full(n, np.inf)
                np.minimum.at(t_first, table.hit_particle, table.time)
                t_rel = np.clip(table.time - t_first[table.hit_particle], 0.0, cfg.TIME_CLIP_NS)
                feats.append(t_rel / cfg.TIME_SCALE_NS)
            hits = np.column_stack(feats).astype(np.float32)
            _, channels["slots"] = hit_slots(key, e, hits, self.n_slots)
        super().__init__(ukey // g3, ukey % g3, n, g, bin_size, channels)
        self.hit_voxel = vox
        occ_count = self.n_occupied()
        print(
            f"Voxelized {n:,} single-particle events: {m:,} occupied voxels, {occ_count.mean():.1f} per event (min {occ_count.min()}, max {occ_count.max()}), {table.energy.size / m:.1f} hits per occupied voxel, {self.n_slots} hit slots"
        )


def compute_training_stats(store, train_ids):
    e = store.values("energy", train_ids)[:, 0].astype(np.float64)
    return dict(
        energy_mean=float(e.mean()),
        energy_std=float(e.std()),
        energy_max=float(e.max()),
        energy_input_scale=float(cfg.ENERGY_INPUT_SCALE),
    )


def build_features(energy):
    if cfg.ENERGY_INPUT_SCALE == 1.0:
        return energy.clone()
    return energy * float(cfg.ENERGY_INPUT_SCALE)


def build_batches(store, table, event_ids, batch_size, shuffle, seed):
    """Lazy batches: energy grid (and hit slot channels) built on the device when read."""
    names = ("energy", "slots") if store.n_slots else ("energy",)

    def build(ids):
        grids = store.dense(ids, names)
        return torch.cat([build_features(grids[0])] + grids[1:], dim=1)

    return lazy_batches(
        build, table.momentum, event_ids, batch_size, shuffle, seed, store.gpu["vidx"].device
    )


def d4_forward_features(x, k, flip):
    if k == 0 and (not flip):
        return x
    out = x
    if k:
        out = torch.rot90(out, k, dims=(2, 3))
    if flip:
        out = torch.flip(out, dims=[2])
    return out.contiguous()


def apply_xy_lattice_augmentation(x, rng, symmetry=D4):
    bsz = x.shape[0]
    elem = rng.integers(0, len(symmetry), size=bsz)
    out = x.clone()
    for e, (k, flip) in enumerate(symmetry):
        sel = np.nonzero(elem == e)[0]
        if sel.size == 0 or (k == 0 and not flip):
            continue
        idx = torch.from_numpy(sel)
        out[idx] = d4_forward_features(x[idx], k, flip)
    return out


def assert_linear_energy_channel(features, dense_energy):
    expected = dense_energy * float(cfg.ENERGY_INPUT_SCALE)
    actual = features[:, :1]
    max_dev = float((actual - expected).abs().max())
    if not max_dev < 1e-09:
        raise RuntimeError(
            f"Input energy channel is NOT the raw linear voxel energy (max deviation {max_dev:.3e})."
        )
    log_variant = torch.log1p(dense_energy.clamp_min(0.0))
    sqrt_variant = torch.sqrt(dense_energy.clamp_min(0.0))
    print(
        f"Input energy channel verified RAW LINEAR (deviation {max_dev:.2e}; distance from sqrt variant {float((actual - sqrt_variant).abs().max()):.6f}; from log1p variant {float((actual - log_variant).abs().max()):.6f})"
    )
