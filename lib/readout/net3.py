"""Sparse factorised (2+1)D segmentation network for any longitudinal partition (particle issue #3).

Per-channel x-y convolutions mixed along the depth, computed on the occupied cells only. Tokens are the occupied
(tower, channel) cells of an event, with the native inputs of net.py: energy and energy per layer in MeV, the channel's
mean depth and its width in layers / 60. Every block has two steps:
1. depth: self-attention among the channels of the same tower, with positions from the channels' depth and width, so
   unequal widths are handled without a kernel along the depth;
2. x-y: a 3x3 convolution on the tower lattice among the cells of the same channel, evaluated at the occupied cells only
   (the 8 neighbours are gathered and empty ones count as zero). The weights are shared by all channels and modulated by
   the channel's depth and width.
After the first block the whole-event picture is added. Per-tower sums and maxima over the channels go through the 2D
U-Net of net.py on the absolute lattice, together with the position in m, and the result is added to every cell of the
tower.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .net import UNet2D, mlp
from .towers import LATTICE

OFFSETS = tuple((dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1))


class DepthAttention(nn.Module):
    def __init__(self, d, heads=4):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.pos = mlp(2, d, d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ff = mlp(d, 2 * d, d)

    def forward(self, h, idx, geo):
        tw, tc, n_tw, C = idx
        x = self.norm1(h) + self.pos(geo)
        seq = x.new_zeros((n_tw, C, x.shape[1]))
        seq[tw, tc] = x
        pad = torch.ones((n_tw, C), dtype=torch.bool, device=h.device)
        pad[tw, tc] = False                       # every tower has at least one occupied channel
        a = self.attn(seq, seq, seq, key_padding_mask=pad, need_weights=False)[0]
        h = h + a[tw, tc]
        return h + self.ff(self.norm2(h))


class SliceConv(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.lin1 = nn.Linear(len(OFFSETS) * d, d)
        self.film = mlp(2, d, 2 * d)
        self.lin2 = nn.Linear(d, d)

    def forward(self, h, nbr, geo):
        idx, valid = nbr
        x = self.norm(h)
        # index_select + mask instead of x[idx] with a shared zero row: the backward of x[idx] accumulates duplicate
        # indices with a sort-based kernel, which took 90 % of the step time when most neighbours were empty
        x = (torch.index_select(x, 0, idx.reshape(-1)).reshape(len(h), len(OFFSETS), -1) * valid[..., None]).reshape(len(h), -1)
        g, b = self.film(geo).chunk(2, 1)
        return h + self.lin2(F.silu(self.lin1(x) * (1 + g) + b))


class SparseFactorisedSegNet(nn.Module):
    def __init__(self, d=96, blocks=3, widths=(64, 128, 256)):
        super().__init__()
        self.d = d
        self.token = mlp(4, d, d)
        self.depth = nn.ModuleList([DepthAttention(d) for _ in range(blocks)])
        self.xy = nn.ModuleList([SliceConv(d) for _ in range(blocks)])
        self.unet = UNet2D(2 * d + 3, widths)
        self.from_unet = nn.Linear(self.unet.out_ch, d)
        self.head = nn.Sequential(nn.LayerNorm(d), mlp(d, d, 1))

    @staticmethod
    def neighbours(tb, tw):
        """(T, 9) token index of the 3x3 lattice neighbours in the same event and channel (the token itself where the
        neighbour is empty) and the (T, 9) mask of occupied neighbours."""
        B, C, T = int(tb["B"]), int(tb["C"]), len(tw)
        tx, ty = tb["tower_ix"][tw] + 1, tb["tower_iy"][tw] + 1
        grid = torch.full((B, C, LATTICE + 2, LATTICE + 2), -1, dtype=torch.int64, device=tw.device)
        own = torch.arange(T, device=tw.device)
        grid[tb["tok_b"], tb["tok_c"], tx, ty] = own
        idx = torch.stack([grid[tb["tok_b"], tb["tok_c"], tx + dx, ty + dy] for dx, dy in OFFSETS], 1)
        valid = idx >= 0
        return torch.where(valid, idx, own[:, None]), valid

    def global_context(self, h, tb, tw, pos, exists):
        n_tw, B = int(tb["n_towers"]), int(tb["B"])
        s = h.new_zeros((n_tw, self.d)).index_add_(0, tw, h)
        mx = h.new_full((n_tw, self.d), -1e4).scatter_reduce(0, tw[:, None].expand(-1, self.d), h, reduce="amax",
                                                             include_self=True)
        bx, ix, iy = tb["tower_b"], tb["tower_ix"], tb["tower_iy"]
        grid = h.new_zeros((B, 2 * self.d, LATTICE, LATTICE))
        grid[bx, :, ix, iy] = torch.cat([s, mx], 1)
        geo = torch.cat([pos, exists[None]], 0)[None].expand(B, -1, -1, -1).to(h.dtype)
        u = self.unet(torch.cat([grid, geo], 1))
        return self.from_unet(torch.index_select(u[bx, :, ix, iy], 0, tw))     # per tower first, then to its tokens

    def forward(self, tb, pos, exists):
        """tb: token batch from train.CellStore.batch; pos (2, L, L) in m and exists (L, L) on the device."""
        tw = tb["tower"]
        geo = torch.stack([tb["z"], tb["w"]], 1)
        h = self.token(torch.stack([tb["E"], tb["dens"], tb["z"], tb["w"]], 1))
        idx = (tw, tb["tok_c"], int(tb["n_towers"]), int(tb["C"]))
        nbr = self.neighbours(tb, tw)
        for i, (dep, xy) in enumerate(zip(self.depth, self.xy)):
            h = xy(dep(h, idx, geo), nbr, geo)
            if i == 0:
                h = h + self.global_context(h, tb, tw, pos, exists)
        return self.head(h).squeeze(1)
