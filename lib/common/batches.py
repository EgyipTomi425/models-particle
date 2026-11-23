"""Batches of single-particle events whose inputs are built on the GPU when read.

No DataLoader: the voxel data lives on the device, a batch only remembers its event ids
and target, and batch["x"] assembles the network input there.
"""

import numpy as np
import torch


class LazyBatch(dict):
    def __init__(self, build, ids, y):
        super().__init__(ids=ids, y=y)
        self._build = build

    def __getitem__(self, key):
        if key == "x":
            return self._build(super().__getitem__("ids"))
        return super().__getitem__(key)


def lazy_batches(build, targets, event_ids, batch_size, shuffle, seed, device):
    """build(ids) -> input tensor; targets: one value per single-particle event."""
    ids = np.asarray(event_ids, dtype=np.int64).copy()
    if shuffle:
        np.random.default_rng(seed).shuffle(ids)
    return [
        LazyBatch(
            build,
            chunk,
            torch.as_tensor(targets[chunk], dtype=torch.float32, device=device),
        )
        for chunk in (ids[s : s + batch_size] for s in range(0, len(ids), batch_size))
    ]


def csr_rows(ptr, ids):
    """Row indices of the CSR groups ids (ptr[i]:ptr[i + 1]) and the owning position in ids."""
    starts = ptr[ids]
    counts = ptr[ids + 1] - starts
    rows = np.repeat(starts - np.cumsum(counts) + counts, counts) + np.arange(counts.sum())
    return rows, np.repeat(np.arange(len(ids)), counts)
