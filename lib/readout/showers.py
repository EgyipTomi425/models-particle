"""Source showers of a combined A+B dataset: identity, a split without shared showers, and new A+B pairs.

Robert's combined files reuse single-particle events (lib/common/splits.py: 40,650 A/B slots hold ~28,000 distinct
showers), so a split by combined event puts showers of the validation events into training as well. Here a shower is
identified by its (momentum, theta, phi). The combined events are split by the connected components of the graph
"two events share a shower" (as lib/common/splits.py does, extended to three parts); the largest component stays in
training, so no shower is on two sides.

The cells of each distinct shower are taken from its first occurrence (the A or B part of a combined event); every
other occurrence is checked to have the same cells and energies. New A+B pairs are formed on the GPU from the training
showers only: a random partner or one of the nearest training showers by energy centroid, so that overlapping pairs are
common. Pairs are overlays of two showers at their simulated positions, as the combined events are.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.csv as pv
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..common import datasets
from .train import gather_rows, tokens

KEYS = ("incoming_momentum", "incoming_theta", "incoming_phi")
CACHE = Path(__file__).resolve().parents[1] / "cache"


def event_showers(name):
    """(event_number, shower id of A, shower id of B) per combined event, sorted by event number."""
    path = CACHE / f"readout_showers_{name}.npz"
    if path.exists():
        d = np.load(path)
        return d["event_number"], d["sa"], d["sb"]
    cols = ["event_number"] + [f"{k}_{s}" for s in "AB" for k in KEYS]
    df = pd.concat([pv.read_csv(p, convert_options=pv.ConvertOptions(include_columns=cols)).to_pandas()
                    for p in datasets.get(name).paths], ignore_index=True)
    if int(df.groupby("event_number")[cols[1:]].nunique().to_numpy().max()) != 1:
        raise ValueError("shower keys are not constant within a combined event")
    first = df.groupby("event_number", sort=True)[cols[1:]].first()
    keys = pd.concat([pd.DataFrame({k: first[f"{k}_{s}"].to_numpy() for k in KEYS}) for s in "AB"], ignore_index=True)
    sid = pd.MultiIndex.from_frame(keys).factorize()[0]
    n = len(first)
    out = dict(event_number=first.index.to_numpy(), sa=sid[:n], sb=sid[n:])
    np.savez(path, **out)
    return out["event_number"], out["sa"], out["sb"]


def grouped_split(sa, sb, cls=None, val=0.15, test=0.15, seed=0):
    """0 = train, 1 = val_opt, 2 = test per event; whole components of "shares a shower", the largest in training.

    Without `cls`, components are visited in a random order and put into val_opt, else test, while they fit the target
    sizes (the greedy rule of lib/common/splits.py). With an event class (e.g. the overlap class), the target is per class
    (val and test fractions of each class), and components holding the rarest classes are placed first, so that the
    held-out parts keep the class mix of the whole file as far as the components allow.
    """
    n_sh = int(max(sa.max(), sb.max())) + 1
    g = coo_matrix((np.ones(len(sa)), (sa, sb)), shape=(n_sh, n_sh))
    _, lab = connected_components(g, directed=False)
    comp = lab[sa]
    labels, inv, sizes = np.unique(comp, return_inverse=True, return_counts=True)
    big = int(np.argmax(sizes))
    rng = np.random.default_rng(seed)
    if cls is None:
        cls = np.zeros(len(sa), np.int64)
    classes, ci = np.unique(cls, return_inverse=True)
    counts = np.zeros((len(labels), len(classes)), np.int64)
    np.add.at(counts, (inv, ci), 1)
    total = counts.sum(0)
    room = np.stack([np.round(f * total).astype(np.int64) for f in (val, test)])
    rarity = (counts / np.maximum(total, 1)).max(1) / np.maximum(sizes, 1)          # share of a rare class per event
    order = np.lexsort((rng.random(len(labels)), -rarity))
    part = np.zeros(len(labels), np.int8)
    for i in order:
        if i == big:
            continue
        has = counts[i] > 0                         # the part with more room left in this component's classes first
        first = int(np.argmax([room[j][has].min() for j in (0, 1)]))
        for j in (first, 1 - first):
            if np.all(counts[i] <= room[j]):
                part[i] = j + 1
                room[j] -= counts[i]
                break
    split = part[inv]
    stats = dict(showers=n_sh, components=len(labels), largest_component_events=int(sizes[big]))
    return split, stats


def shared_shower_fraction(split, sa, sb, side):
    """Share of the events of `side` that contain a shower also present in a training event (split == 0)."""
    tr = np.zeros(int(max(sa.max(), sb.max())) + 1, bool)
    tr[sa[split == 0]] = True
    tr[sb[split == 0]] = True
    sel = split == side
    return float((tr[sa[sel]] | tr[sb[sel]]).mean())


class ShowerStore:
    """The distinct showers' cells on the device (CSR) and A+B pairs of training showers."""

    def __init__(self, cells, sa, sb, split, n_synth, near_frac=0.75, k_near=64, device="cuda"):
        dev = torch.device(device)
        self.dev = dev
        ptr, ea, eb = cells["ptr"], cells["ea"], cells["eb"]
        n_ev = len(ptr) - 1
        ev = np.repeat(np.arange(n_ev), np.diff(ptr))
        ra, rb = np.flatnonzero(ea > 0), np.flatnonzero(eb > 0)
        rows = np.concatenate([ra, rb])
        slot = np.concatenate([2 * ev[ra], 2 * ev[rb] + 1])
        e = np.concatenate([ea[ra], eb[rb]])
        slot_shower = np.empty(2 * n_ev, np.int64)
        slot_shower[0::2], slot_shower[1::2] = sa, sb
        n_sh = int(slot_shower.max()) + 1
        self.check = self._check_occurrences(cells, rows, slot, e, slot_shower, n_sh)
        first = np.full(n_sh, np.iinfo(np.int64).max)
        np.minimum.at(first, slot_shower, np.arange(2 * n_ev))
        keep = slot == first[slot_shower[slot]]
        sh = slot_shower[slot[keep]]
        order = np.argsort(sh, kind="stable")
        r = rows[keep][order]
        self.ptr = torch.as_tensor(np.concatenate([[0], np.cumsum(np.bincount(sh, minlength=n_sh))]), device=dev)
        self.ix = torch.as_tensor(cells["ix"][r].astype(np.int64), device=dev)
        self.iy = torch.as_tensor(cells["iy"][r].astype(np.int64), device=dev)
        self.k = torch.as_tensor(cells["k"][r].astype(np.int64), device=dev)
        self.e = torch.as_tensor(e[keep][order], device=dev)
        self.pos = torch.as_tensor(cells["pos"] / 1000.0, device=dev)
        self.exists = torch.as_tensor(cells["exists"], device=dev)
        # training showers, their centroids on the lattice and nearest neighbours among them
        tr = np.unique(np.concatenate([sa[split == 0], sb[split == 0]]))
        self.pool = torch.as_tensor(tr, device=dev)
        shw = torch.repeat_interleave(torch.arange(n_sh, device=dev), self.ptr.diff())
        esum = torch.zeros(n_sh, dtype=torch.float64, device=dev).index_add_(0, shw, self.e)
        cx = torch.zeros(n_sh, dtype=torch.float64, device=dev).index_add_(0, shw, self.e * self.ix) / esum
        cy = torch.zeros(n_sh, dtype=torch.float64, device=dev).index_add_(0, shw, self.e * self.iy) / esum
        cen = torch.stack([cx, cy], 1).float()[self.pool]
        nn_idx = []
        for s in range(0, len(tr), 4096):
            d = torch.cdist(cen[s:s + 4096], cen)
            d[torch.arange(d.shape[0], device=dev), torch.arange(s, s + d.shape[0], device=dev)] = float("inf")
            nn_idx.append(d.topk(k_near, largest=False).indices)
        self.near = torch.cat(nn_idx)                              # (n_pool, k_near) positions in self.pool
        self.base = torch.as_tensor(np.stack([sa[split == 0], sb[split == 0]], 1), device=dev)
        self.n_synth, self.near_frac = n_synth, near_frac
        self.pairs = self.base

    @staticmethod
    def _check_occurrences(cells, rows, slot, e, slot_shower, n_sh):
        """Every occurrence of a shower must have the same cells (set hash, count) and energies (sum, sum of squares)."""
        key = ((cells["ix"][rows].astype(np.uint64) * np.uint64(128) + cells["iy"][rows].astype(np.uint64)) * np.uint64(64)
               + cells["k"][rows].astype(np.uint64))
        h = key * np.uint64(0x9E3779B97F4A7C15)
        h ^= h >> np.uint64(29)
        h *= np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(32)
        n_slot = len(slot_shower)
        hs = np.zeros(n_slot, np.uint64)
        np.add.at(hs, slot, h)
        cnt = np.bincount(slot, minlength=n_slot)
        s1 = np.bincount(slot, weights=e, minlength=n_slot)
        s2 = np.bincount(slot, weights=e * e, minlength=n_slot)
        first = np.full(n_sh, np.iinfo(np.int64).max)
        np.minimum.at(first, slot_shower, np.arange(n_slot))
        ref = first[slot_shower]
        same_cells = (hs == hs[ref]) & (cnt == cnt[ref])
        rel = np.maximum(np.abs(s1 - s1[ref]) / np.maximum(s1[ref], 1e-300), np.abs(s2 - s2[ref]) / np.maximum(s2[ref], 1e-300))
        repeated = np.arange(n_slot) != ref
        return dict(slots=n_slot, showers=n_sh, repeated_slots=int(repeated.sum()),
                    repeated_with_other_cells=int((repeated & ~same_cells).sum()),
                    max_rel_energy_difference=float(rel[repeated].max()) if repeated.any() else 0.0,
                    empty_slots=int((cnt == 0).sum()))

    def resample(self, rng):
        """The training pairs of the combined events plus n_synth new pairs of training showers."""
        n, P = self.n_synth, len(self.pool)
        if n == 0:
            return
        i = rng.integers(P, size=n)
        j = np.where(rng.random(n) < self.near_frac, -1, rng.integers(P, size=n))
        i_t, j_t = torch.as_tensor(i, device=self.dev), torch.as_tensor(j, device=self.dev)
        near = self.near[i_t, torch.as_tensor(rng.integers(self.near.shape[1], size=n), device=self.dev)]
        j_t = torch.where(j_t < 0, near, j_t)
        j_t = torch.where(j_t == i_t, (j_t + 1) % P, j_t)
        synth = torch.stack([self.pool[i_t], self.pool[j_t]], 1)
        self.pairs = torch.cat([self.base, synth])

    def batch(self, ids, cuts):
        """Tokens of the pairs `ids` (rows of self.pairs); A and B stay separate rows at the cell level."""
        p = self.pairs[ids]
        ba, ia = gather_rows(self.ptr, p[:, 0])
        bb, ib = gather_rows(self.ptr, p[:, 1])
        b, idx = torch.cat([ba, bb]), torch.cat([ia, ib])
        zero_a, zero_b = torch.zeros_like(self.e[ia]), torch.zeros_like(self.e[ib])
        return tokens(b, self.ix[idx], self.iy[idx], self.k[idx], torch.cat([self.e[ia], zero_b]),
                      torch.cat([zero_a, self.e[ib]]), len(ids), cuts)
