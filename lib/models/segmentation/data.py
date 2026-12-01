"""Hit tables, voxelization, batches and lattice augmentation."""

import numpy as np
import pandas as pd
import torch

from ...common.coords import D4
from ...common.layers import hit_slots
from . import config as cfg


class HitTable:

    def __init__(self, df):
        if not df.index.equals(pd.RangeIndex(len(df))):
            df = df.reset_index(drop=True)
        df = df.sort_values("event_number", kind="stable")
        if "src_row" in df.columns:
            self.orig_row = df["src_row"].to_numpy(np.int64)
            self.export_row = df["export_row"].to_numpy(bool)
        else:
            self.orig_row = df.index.to_numpy(np.int64)
            self.export_row = np.ones(len(df), dtype=bool)
        self.n_source_rows = int(self.export_row.sum())
        df = df.reset_index(drop=True)
        self.energy = df["energy"].to_numpy(np.float32)
        self.x_std = df["x_std"].to_numpy(np.float32)
        self.y_std = df["y_std"].to_numpy(np.float32)
        self.z_std = df["z_std"].to_numpy(np.float32)
        # frac_a: energy share of A in a hit whose cell both showers reached (cells merged as a
        # readout sees them); without it every hit belongs to A or B by particle_origin
        if "frac_a" in df.columns:
            self.is_a = df["frac_a"].to_numpy(np.float32)
        else:
            self.is_a = (df["particle_origin"].to_numpy() == "A").astype(np.float32)
        self.ix = df["ix"].to_numpy(np.int64)
        self.iy = df["iy"].to_numpy(np.int64)
        self.iz = df["iz"].to_numpy(np.int64)
        event_ids = df["event_number"].to_numpy(np.int64)
        self.unique_events, self.start_idx, counts = np.unique(
            event_ids, return_index=True, return_counts=True
        )
        self.end_idx = self.start_idx + counts

    def n_events(self):
        return len(self.unique_events)

    def slice_for(self, local_id):
        return slice(self.start_idx[local_id], self.end_idx[local_id])


class VoxelTable:
    """Every occupied voxel of every event, aggregated once and kept on the device.

    Per voxel: energy, A fraction (target), the six hand-made sub-voxel channels and, when
    n_slots > 0, the n_slots most energetic hits as slot features for the network's hit
    encoder (hit energy / hit_scale, in-voxel xy radius, in-voxel z offset). The voxels of an
    event are the rows ptr[e]:ptr[e + 1].
    """

    N_HIT_FEATURES = 3

    def __init__(self, table, grid_size, limit, subvoxel_offsets, n_slots, hit_scale, device):
        g = grid_size
        g3 = g**3
        bin_size = 2.0 * limit / g
        n_events = table.n_events()
        hit_event = np.repeat(np.arange(n_events), table.end_idx - table.start_idx)
        key = hit_event * g3 + (table.ix * g + table.iy) * g + table.iz
        ukey, inv = np.unique(key, return_inverse=True)
        m = ukey.size
        e = table.energy.astype(np.float64)
        e_sum = np.bincount(inv, weights=e, minlength=m)
        e_safe = np.maximum(e_sum, 1e-12)
        a_sum = np.bincount(inv, weights=e * table.is_a, minlength=m)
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
        spread = np.sqrt(np.maximum(r2 - (v_dx * v_dx + v_dy * v_dy), 0.0)) / bin_size
        order = np.argsort(inv, kind="stable")
        e_max = np.maximum.reduceat(e[order], np.searchsorted(inv[order], np.arange(m)))
        offsets = np.stack((v_dx, v_dy, v_dz), axis=1) / bin_size
        if not subvoxel_offsets:
            offsets[:] = 0.0
        extra = np.column_stack((n_hit, spread, e_max / e_safe, offsets))

        self.grid_size = g
        self.limit = limit
        self.bin_size = bin_size
        self.device = device
        self.n_slots = int(n_slots)
        event = ukey // g3
        self.ptr = np.searchsorted(event, np.arange(n_events + 1))
        self.vox_np = (ukey % g3).astype(np.int64)
        self.energy_np = e_sum.astype(np.float32)
        self.frac_np = np.clip(a_sum / e_safe, 0.0, 1.0).astype(np.float32)
        to_dev = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=device)
        self.vox = to_dev(self.vox_np, torch.long)
        self.energy = to_dev(self.energy_np)
        self.frac = to_dev(self.frac_np)
        self.extra = to_dev(extra)
        self.slots = None
        if self.n_slots:
            radius = np.hypot(off_x, off_y) / bin_size if subvoxel_offsets else np.zeros_like(e)
            depth = off_z / bin_size if subvoxel_offsets else np.zeros_like(e)
            hits = np.column_stack((e / float(hit_scale), radius, depth)).astype(np.float32)
            _, slots = hit_slots(key, e, hits, self.n_slots)
            self.slots = to_dev(slots)
        print(
            f"Voxel table: {m:,} occupied voxels in {n_events:,} events "
            f"({m / max(n_events, 1):.1f} per event), {self.n_slots} hit slots per voxel, on {device}"
        )

    def batch(self, ids):
        return VoxelBatch(self, np.asarray(ids, dtype=np.int64))

    def batches(self, event_ids, batch_size, shuffle, seed):
        ids = np.asarray(event_ids, dtype=np.int64).copy()
        if shuffle:
            np.random.default_rng(seed).shuffle(ids)
        return [self.batch(ids[s : s + batch_size]) for s in range(0, len(ids), batch_size)]

    def energy_stats(self, event_ids):
        rows = np.concatenate([np.arange(self.ptr[i], self.ptr[i + 1]) for i in event_ids])
        values = self.energy_np[rows].astype(np.float64)
        if values.size < 2:
            raise RuntimeError("Not enough occupied voxels.")
        return float(values.mean()), float(values.std())


class VoxelBatch:
    """A fixed set of events; dense() builds its g³ tensors on the table's device."""

    def __init__(self, voxels, ids):
        self.voxels = voxels
        self.ids = ids

    def __len__(self):
        return len(self.ids)

    def rows(self):
        v = self.voxels
        starts = v.ptr[self.ids]
        counts = v.ptr[self.ids + 1] - starts
        rows = np.repeat(starts - np.cumsum(counts) + counts, counts) + np.arange(counts.sum())
        return rows, np.repeat(np.arange(len(self.ids)), counts)

    def dense(self, coord_grids, energy_mean, energy_std, meta=False):
        """(features, target, energy, occ, meta) on the device; meta also holds the numpy
        per-voxel arrays (coords, energy, frac, mask, ijk) when meta=True."""
        v = self.voxels
        g = v.grid_size
        rows, owner = self.rows()
        rows_t = torch.as_tensor(rows, device=v.device)
        b = torch.as_tensor(owner, device=v.device)
        vid = v.vox[rows_t]
        i, j, k = vid // (g * g), (vid // g) % g, vid % g
        shape = (len(self.ids), 1, g, g, g)
        dense_energy = torch.zeros(shape, device=v.device)
        dense_target = torch.zeros(shape, device=v.device)
        dense_occ = torch.zeros(shape, device=v.device)
        dense_energy[b, 0, i, j, k] = v.energy[rows_t]
        dense_target[b, 0, i, j, k] = v.frac[rows_t]
        dense_occ[b, 0, i, j, k] = 1.0
        dense_extra = torch.zeros((len(self.ids), v.extra.shape[1], g, g, g), device=v.device)
        dense_extra[b, :, i, j, k] = v.extra[rows_t]
        dense_slots = None
        if v.slots is not None:
            dense_slots = torch.zeros((len(self.ids), v.slots.shape[1], g, g, g), device=v.device)
            dense_slots[b, :, i, j, k] = v.slots[rows_t]
        features = build_features_from_dense(
            dense_energy, dense_occ, coord_grids, energy_mean, energy_std, dense_extra, dense_slots
        )
        info = dict(dense_extra=dense_extra, dense_slots=dense_slots)
        if meta:
            info.update(self._numpy_meta(rows, owner))
        return features, dense_target, dense_energy, dense_occ, info

    def _numpy_meta(self, rows, owner):
        v = self.voxels
        g = v.grid_size
        counts = np.bincount(owner, minlength=len(self.ids))
        nmax = max(int(counts.max()), 1)
        slot = np.arange(len(rows)) - np.repeat(np.cumsum(counts) - counts, counts)
        vid = v.vox_np[rows]
        ijk_flat = np.stack((vid // (g * g), (vid // g) % g, vid % g), axis=1)
        bsz = len(self.ids)
        ijk = np.zeros((bsz, nmax, 3), dtype=np.int64)
        coords = np.zeros((bsz, nmax, 3), dtype=np.float32)
        energy = np.zeros((bsz, nmax), dtype=np.float32)
        frac = np.zeros((bsz, nmax), dtype=np.float32)
        mask = np.zeros((bsz, nmax), dtype=bool)
        ijk[owner, slot] = ijk_flat
        coords[owner, slot] = (ijk_flat + 0.5) * v.bin_size - v.limit
        energy[owner, slot] = v.energy_np[rows]
        frac[owner, slot] = v.frac_np[rows]
        mask[owner, slot] = True
        return dict(coords=coords, energy=energy, frac=frac, mask=mask, ijk=ijk)


def build_features_from_dense(
    dense_energy,
    dense_occ,
    coord_grids,
    energy_mean,
    energy_std,
    dense_extra=None,
    dense_slots=None,
):
    bsz = dense_energy.shape[0]
    grid_size = dense_energy.shape[2]
    standardized_energy = (dense_energy - float(energy_mean)) / float(energy_std)
    shape = (bsz, 1, grid_size, grid_size, grid_size)
    xg, yg, zg = (g.to(dense_energy.device) for g in coord_grids)
    channels = [standardized_energy, dense_occ]
    channels += [xg.expand(shape), yg.expand(shape), zg.expand(shape)]
    if cfg.USE_SUBVOXEL_CHANNELS:
        if dense_extra is None:
            raise ValueError("USE_SUBVOXEL_CHANNELS is on but dense_extra was not supplied")
        scaled = dense_extra.clone()
        scaled[:, 0:1] = scaled[:, 0:1] / float(cfg.NHIT_SCALE)
        channels.append(scaled)
    if dense_slots is not None:
        channels.append(dense_slots)
    return torch.cat(channels, dim=1)


def apply_xy_lattice_augmentation(
    dense_target,
    dense_energy,
    dense_occ,
    coord_grids,
    energy_mean,
    energy_std,
    rng,
    dense_extra=None,
    symmetry=D4,
    dense_slots=None,
):
    """A random symmetry element per event; the hit slots are scalars and turn with the grid."""
    energy_out = dense_energy.clone()
    target_out = dense_target.clone()
    occ_out = dense_occ.clone()
    extra_out = dense_extra.clone() if dense_extra is not None else None
    slots_out = dense_slots.clone() if dense_slots is not None else None
    for b in range(dense_energy.shape[0]):
        k, do_flip = symmetry[int(rng.integers(0, len(symmetry)))]
        if k == 0 and (not do_flip):
            continue
        energy_out[b] = d4_forward(dense_energy[b : b + 1], k, do_flip)[0]
        target_out[b] = d4_forward(dense_target[b : b + 1], k, do_flip)[0]
        occ_out[b] = d4_forward(dense_occ[b : b + 1], k, do_flip)[0]
        if extra_out is not None:
            extra_out[b] = d4_forward_extra(dense_extra[b : b + 1], k, do_flip)[0]
        if slots_out is not None:
            slots_out[b] = d4_forward(dense_slots[b : b + 1], k, do_flip)[0]
    features_out = build_features_from_dense(
        energy_out, occ_out, coord_grids, energy_mean, energy_std, extra_out, slots_out
    )
    return (features_out, target_out, energy_out, occ_out, extra_out, slots_out)


def d4_forward_extra(extra, k, flip):
    out = extra
    if k:
        out = torch.rot90(out, k, dims=(2, 3))
        dx = out[:, cfg.EXTRA_DX_INDEX : cfg.EXTRA_DX_INDEX + 1]
        dy = out[:, cfg.EXTRA_DY_INDEX : cfg.EXTRA_DY_INDEX + 1]
        if k == 1:
            new_dx, new_dy = (-dy, dx)
        elif k == 2:
            new_dx, new_dy = (-dx, -dy)
        else:
            new_dx, new_dy = (dy, -dx)
        out = out.clone()
        out[:, cfg.EXTRA_DX_INDEX : cfg.EXTRA_DX_INDEX + 1] = new_dx
        out[:, cfg.EXTRA_DY_INDEX : cfg.EXTRA_DY_INDEX + 1] = new_dy
    if flip:
        out = torch.flip(out, dims=[2])
        out = out.clone()
        out[:, cfg.EXTRA_DX_INDEX : cfg.EXTRA_DX_INDEX + 1] = -out[
            :, cfg.EXTRA_DX_INDEX : cfg.EXTRA_DX_INDEX + 1
        ]
    return out


def d4_forward(tensor, k, flip):
    if k:
        tensor = torch.rot90(tensor, k, dims=(2, 3))
    if flip:
        tensor = torch.flip(tensor, dims=[2])
    return tensor


def d4_inverse(tensor, k, flip):
    if flip:
        tensor = torch.flip(tensor, dims=[2])
    if k:
        tensor = torch.rot90(tensor, -k, dims=(2, 3))
    return tensor


def align_orientation_to_reference(pred, reference, weight):
    diff_same = (weight * torch.abs(pred - reference)).flatten(1).sum(dim=1)
    diff_flipped = (weight * torch.abs(1.0 - pred - reference)).flatten(1).sum(dim=1)
    should_flip = (diff_flipped < diff_same).view(-1, 1, 1, 1, 1)
    return torch.where(should_flip, 1.0 - pred, pred)


def coordinate_grids_to_device(coord_grids, device):
    return tuple((g.to(device) for g in coord_grids))


def assert_linear_energy_channel(features, dense_energy, energy_mean, energy_std):
    expected = (dense_energy - float(energy_mean)) / float(energy_std)
    actual = features[:, 0:1]
    max_dev = float((actual - expected).abs().max().item())
    if not max_dev < 1e-05:
        raise RuntimeError(
            f"Input energy channel is NOT the linearly standardized raw voxel energy (max deviation {max_dev:.3e}). The model input must never be a sqrt or logarithmic energy transform."
        )
    sqrt_variant = (torch.sqrt(dense_energy.clamp_min(0.0)) - float(energy_mean)) / float(
        energy_std
    )
    log_variant = (torch.log1p(dense_energy.clamp_min(0.0)) - float(energy_mean)) / float(
        energy_std
    )
    sqrt_gap = float((actual - sqrt_variant).abs().max().item())
    log_gap = float((actual - log_variant).abs().max().item())
    print(
        f"Input energy channel verified LINEAR (deviation from (E-mean)/std: {max_dev:.2e}; distance from a sqrt variant: {sqrt_gap:.4f}; from a log1p variant: {log_gap:.4f})"
    )


def total_input_channels():
    return 5 + (cfg.N_EXTRA_CHANNELS if cfg.USE_SUBVOXEL_CHANNELS else 0)
