"""Occupied voxels of every event as CSR rows; dense grids exist only per batch.

A dense grid for every event would not fit at 32³: 40k single-particle events x 32³ voxels
x 11 channels is ~60 GB. The store keeps one row per occupied voxel (sorted by event, then
by flat voxel index, the order np.nonzero gives on a dense grid) and scatters the rows of a
batch into a (B, C, g, g, g) tensor on the device.
"""

import numpy as np
import torch

from .batches import csr_rows


def voxelize(df, grid_size, limit, stats):
    """Adds x_std, y_std, z_std (standardized with coords.standardization_stats) and the voxel
    indices ix, iy, iz of a grid_size³ grid over [-limit, limit]³."""
    bin_size = 2.0 * limit / grid_size
    for c in "xyz":
        std = (df[c].to_numpy(np.float64) - stats[f"{c}_mean"]) / stats[f"{c}_std"]
        df[f"{c}_std"] = std.astype(np.float32)
        df[f"i{c}"] = np.clip(np.floor((std + limit) / bin_size).astype(np.int64), 0, grid_size - 1)
    return df


def coordinate_grids(grid_size, limit):
    """Standardized voxel-centre coordinates as broadcastable (1, 1, g, 1, 1)-shaped tensors."""
    bin_size = 2.0 * limit / grid_size
    centres = torch.from_numpy((np.arange(grid_size, dtype=np.float32) + 0.5) * bin_size - limit)
    return (
        centres.view(1, 1, grid_size, 1, 1),
        centres.view(1, 1, 1, grid_size, 1),
        centres.view(1, 1, 1, 1, grid_size),
    )


class SparseVoxels:
    """Rows ptr[e]:ptr[e + 1] are the occupied voxels of event e.

    channels: {name: (voxels,) or (voxels, C) array}; "occ" (all ones) is added.
    """

    def __init__(self, voxel_event, voxel_idx, n_events, grid_size, bin_size, channels):
        self.n = int(n_events)
        self.grid_size = int(grid_size)
        self.bin_size = float(bin_size)
        self.voxel_pid = np.asarray(voxel_event, dtype=np.int64)
        self.voxel_idx = np.asarray(voxel_idx, dtype=np.int64)
        self.voxel_ptr = np.searchsorted(self.voxel_pid, np.arange(self.n + 1))
        m = self.voxel_idx.size
        self.channels = {"occ": np.ones((m, 1), dtype=np.float32)}
        for name, values in channels.items():
            self.channels[name] = np.asarray(values, dtype=np.float32).reshape(m, -1)
        self.gpu = None

    def to_device(self, device):
        """Device copies of the rows; dense() then builds its grids there."""
        self.gpu = {name: torch.as_tensor(v, device=device) for name, v in self.channels.items()}
        self.gpu["vidx"] = torch.as_tensor(self.voxel_idx, device=device)
        return self

    def n_occupied(self):
        return np.diff(self.voxel_ptr)

    def rows(self, ids):
        return csr_rows(self.voxel_ptr, np.asarray(ids, dtype=np.int64))

    def values(self, name, ids):
        """(rows, C) values of the occupied voxels of ids, in dense-grid order."""
        return self.channels[name][self.rows(ids)[0]]

    def dense(self, ids, names):
        """[(len(ids), C, g, g, g) tensor per name], on the device after to_device()."""
        rows, owner = self.rows(ids)
        if self.gpu is not None:
            dev = self.gpu["vidx"].device
            rows_t = torch.as_tensor(rows, device=dev)
            take = lambda name: self.gpu[name][rows_t]
        else:
            dev = torch.device("cpu")
            take = lambda name: torch.from_numpy(
                (self.voxel_idx if name == "vidx" else self.channels[name])[rows]
            )
        vidx = take("vidx")
        owner = torch.as_tensor(owner, device=dev)
        g = self.grid_size
        out = []
        for name in names:
            values = take(name)
            grid = torch.zeros((len(ids), values.shape[1], g**3), device=dev)
            grid[owner, :, vidx] = values
            out.append(grid.view(len(ids), -1, g, g, g))
        return out

    def voxels_of(self, pid, names=("energy",)):
        """(ijk (r, 3), {name: (r,) or (r, C)}) of one event, for figures."""
        rows = slice(self.voxel_ptr[pid], self.voxel_ptr[pid + 1])
        g = self.grid_size
        vid = self.voxel_idx[rows]
        ijk = np.stack((vid // (g * g), (vid // g) % g, vid % g), axis=1)
        values = {n: self.channels[n][rows] for n in names}
        return ijk, {n: v[:, 0] if v.shape[1] == 1 else v for n, v in values.items()}
