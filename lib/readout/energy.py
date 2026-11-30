"""Momentum of a single shower from the readout channels (particle issue #3, second criterion besides the overlap).

The same longitudinal partition that decides how much two showers mix also decides what is left of a single shower's
depth profile. This module measures that with a regression network per partition: the incident momentum p of an
isolated shower (0-80 GeV/c samples) from its channel energies, as in Torales Acosta et al., arXiv:2310.04442, where
the reconstruction is a network so that differences come from the segmentation rather than from a fixed algorithm.

Tokens are the occupied (tower, channel) cells, with native inputs: energy and energy per layer in MeV, the channel's
depth and width (layers / 60) and the tower position in m. Each block mixes the channels of a tower (attention with
depth positions) and the towers of a channel (3x3 lattice convolution on occupied cells), as in net3.py; the event is
then pooled (sum, energy-weighted mean and max) and an MLP gives p. Training without DataLoader: all cells on the GPU.
"""

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .net import mlp
from .net3 import DepthAttention, SliceConv, SparseFactorisedSegNet
from .train import gather_rows, tokens


class SingleStore:
    """Cells of single showers (CSR) on the device, with the momentum per shower."""

    def __init__(self, d, device="cuda"):
        dev = torch.device(device)
        self.dev = dev
        self.ptr = torch.as_tensor(d["ptr"].astype(np.int64), device=dev)
        self.ix = torch.as_tensor(d["ix"].astype(np.int64), device=dev)
        self.iy = torch.as_tensor(d["iy"].astype(np.int64), device=dev)
        self.k = torch.as_tensor(d["k"].astype(np.int64), device=dev)
        self.e = torch.as_tensor(d["e"].astype(np.float64), device=dev)
        self.p = torch.as_tensor(d["momentum"].astype(np.float32), device=dev)
        self.pos = torch.as_tensor(d["pos"] / 1000.0, device=dev).float()
        self.exists = torch.as_tensor(d["exists"], device=dev)

    def batch(self, ids, cuts):
        b, idx = gather_rows(self.ptr, ids)
        tb = tokens(b, self.ix[idx], self.iy[idx], self.k[idx], self.e[idx], torch.zeros_like(self.e[idx]), len(ids), cuts)
        tb["p"] = self.p[ids]
        return tb


class EnergyNet(nn.Module):
    def __init__(self, d=96, blocks=3):
        super().__init__()
        self.d = d
        self.token = mlp(6, d, d)
        self.depth = nn.ModuleList([DepthAttention(d) for _ in range(blocks)])
        self.xy = nn.ModuleList([SliceConv(d) for _ in range(blocks)])
        self.out = nn.Sequential(nn.LayerNorm(3 * d + 1), mlp(3 * d + 1, 2 * d, 1))

    def forward(self, tb, pos, exists):
        tw = tb["tower"]
        ix, iy = tb["tower_ix"], tb["tower_iy"]
        xy = pos[:, ix[tw], iy[tw]].T                                         # (T, 2) tower position in m
        geo = torch.stack([tb["z"], tb["w"]], 1)
        h = self.token(torch.cat([torch.stack([tb["E"], tb["dens"], tb["z"], tb["w"]], 1), xy], 1))
        idx = (tw, tb["tok_c"], int(tb["n_towers"]), int(tb["C"]))
        nbr = SparseFactorisedSegNet.neighbours(tb, tw)
        for dep, conv in zip(self.depth, self.xy):
            h = conv(dep(h, idx, geo), nbr, geo)
        B, b = int(tb["B"]), tb["tok_b"]
        e = tb["E"].float()
        e_sum = torch.zeros(B, device=e.device).index_add_(0, b, e)
        h32 = h.float()
        s = torch.zeros((B, self.d), device=e.device).index_add_(0, b, h32)
        wm = torch.zeros((B, self.d), device=e.device).index_add_(0, b, h32 * e[:, None]) / e_sum[:, None].clamp_min(1e-6)
        mx = torch.full((B, self.d), -1e4, device=e.device).scatter_reduce(0, b[:, None].expand(-1, self.d), h32,
                                                                            reduce="amax", include_self=True)
        z = torch.cat([s / 100.0, wm, mx, (e_sum / 1000.0)[:, None]], 1)    # E sum in GeV as an explicit input
        return F.softplus(self.out(z).squeeze(1)) * 10.0                    # GeV/c


def loss_fn(p_hat, p):
    """Squared error relative to sqrt(p): a stochastic-term-like weighting across 0-80 GeV/c."""
    return ((p_hat - p) ** 2 / p.clamp_min(0.5)).mean()


def train(model, store, ids, cuts, epochs=8, batch=128, lr=3e-4, seed=0, log=print):
    g = torch.Generator(device=store.dev).manual_seed(seed)
    n = len(ids)
    steps = epochs * math.ceil(n / batch)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.3)
    hist = []
    model.train()
    for ep in range(epochs):
        t0, nb = time.time(), 0
        tot = torch.zeros((), device=store.dev)
        perm = ids[torch.randperm(n, generator=g, device=store.dev)]
        for s in range(0, n, batch):
            tb = store.batch(perm[s:s + batch], cuts)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p_hat = model(tb, store.pos, store.exists)
            loss = loss_fn(p_hat.float(), tb["p"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.detach()
            nb += 1
        hist.append(float(tot) / nb)
        log(f"    epoch {ep + 1}/{epochs}: loss {hist[-1]:.4f} ({time.time() - t0:.0f} s)")
    model.eval()
    return hist


@torch.no_grad()
def predict(model, store, ids, cuts, batch=256):
    out = []
    for s in range(0, len(ids), batch):
        tb = store.batch(ids[s:s + batch], cuts)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(tb, store.pos, store.exists).float())
    return torch.cat(out).cpu().numpy()
