"""Factorised (2+1)D segmentation network for any longitudinal partition (particle issue #3).

The depth slices of the partition are kept apart:
1. every slice is a 2D map on the absolute tower lattice with its native inputs (energy and energy per layer in MeV,
   occupancy); a 2D U-Net with weights shared by all slices processes them, each block modulated (FiLM) by the slice's
   mean depth and width, so one kernel serves slices of any width without convolving along the depth;
2. a global path: each slice is summarised in a CLS vector (mean and max over its occupied towers), and a small
   transformer mixes these CLS vectors along the depth, with positions from (depth, width);
3. a depth mixer at every occupied tower: a transformer over the tower's slices (keys masked where a slice is empty),
   positions again from (depth, width), plus the slice's CLS vector;
4. a head gives the logit of f_A = E_A / E for every occupied (tower, slice) cell.
Unequal slice widths only enter through the continuous positions, never through a kernel.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .towers import LATTICE


class FiLMBlock(nn.Module):
    def __init__(self, ch, cond=2):
        super().__init__()
        self.norm1, self.norm2 = nn.GroupNorm(8, ch), nn.GroupNorm(8, ch)
        self.conv1, self.conv2 = nn.Conv2d(ch, ch, 3, padding=1), nn.Conv2d(ch, ch, 3, padding=1)
        self.film = nn.Linear(cond, 2 * ch)

    def forward(self, x, c):
        g, b = self.film(c).chunk(2, dim=1)
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.norm2(h) * (1 + g[:, :, None, None]) + b[:, :, None, None]
        return x + self.conv2(F.silu(h))


class SliceUNet(nn.Module):
    def __init__(self, c_in, widths=(32, 64, 128)):
        super().__init__()
        self.stem = nn.Conv2d(c_in, widths[0], 3, padding=1)
        self.enc = nn.ModuleList([FiLMBlock(w) for w in widths])
        self.down = nn.ModuleList([nn.Conv2d(widths[i], widths[i + 1], 3, stride=2, padding=1) for i in range(len(widths) - 1)])
        self.up = nn.ModuleList([nn.Conv2d(widths[i], widths[i - 1], 3, padding=1) for i in range(len(widths) - 1, 0, -1)])
        self.merge = nn.ModuleList([nn.Conv2d(2 * widths[i - 1], widths[i - 1], 1) for i in range(len(widths) - 1, 0, -1)])
        self.dec = nn.ModuleList([FiLMBlock(widths[i - 1]) for i in range(len(widths) - 1, 0, -1)])
        self.out_ch = widths[0]

    def forward(self, x, c):
        x = self.stem(x)
        skips = []
        for i, blk in enumerate(self.enc):
            x = blk(x, c)
            if i < len(self.down):
                skips.append(x)
                x = self.down[i](x)
        for up, merge, blk in zip(self.up, self.merge, self.dec):
            x = up(F.interpolate(x, scale_factor=2, mode="nearest"))
            x = blk(merge(torch.cat([x, skips.pop()], 1)), c)
        return x


class DepthTransformer(nn.Module):
    """Self-attention over the slices of a tower (or over the CLS vectors), positions from (depth, width)."""

    def __init__(self, d, layers=2, heads=4):
        super().__init__()
        self.pos = nn.Sequential(nn.Linear(2, d), nn.SiLU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

    def forward(self, x, geo, pad=None):
        return self.enc(x + self.pos(geo), src_key_padding_mask=pad)


class FactorisedSegNet(nn.Module):
    def __init__(self, widths=(32, 64, 128), d=64):
        super().__init__()
        self.unet = SliceUNet(3 + 3, widths)                 # E, E per layer, occupancy, position x, y, existence
        self.proj = nn.Linear(self.unet.out_ch, d)
        self.cls_mlp = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, d))
        self.cls_tf = DepthTransformer(d)
        self.depth_tf = DepthTransformer(d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 1))
        self.d = d

    def forward(self, tb, pos, exists):
        B, C, dev = int(tb["B"]), int(tb["C"]), tb["E"].device
        geo_c = tb["geo_c"].to(dev)                                    # (C, 2): depth, width of each slice
        tok_b, tok_c = tb["tok_b"], tb["tok_c"]
        tx, ty = tb["tower_ix"][tb["tower"]], tb["tower_iy"][tb["tower"]]
        grid = torch.zeros((B, C, 3, LATTICE, LATTICE), device=dev, dtype=pos.dtype)
        grid[tok_b, tok_c, 0, tx, ty] = tb["E"]
        grid[tok_b, tok_c, 1, tx, ty] = tb["dens"]
        grid[tok_b, tok_c, 2, tx, ty] = 1.0
        geo_map = torch.cat([pos, exists[None]], 0)[None, None].expand(B, C, -1, -1, -1)
        x = torch.cat([grid, geo_map], 2).reshape(B * C, 6, LATTICE, LATTICE)
        cond = geo_c[None].expand(B, -1, -1).reshape(B * C, 2)
        u = self.unet(x, cond).reshape(B, C, -1, LATTICE, LATTICE)    # (B, C, ch, L, L)
        h = self.proj(u[tok_b, tok_c, :, tx, ty])                       # (T, d) features of the occupied cells
        # CLS per slice: mean and max over the slice's occupied cells, then mixed along the depth
        key = tok_b * C + tok_c
        n = torch.zeros(B * C, device=dev).index_add_(0, key, torch.ones_like(key, dtype=torch.float32)).clamp_min(1)
        mean = torch.zeros((B * C, self.d), device=dev, dtype=h.dtype).index_add_(0, key, h) / n[:, None].to(h.dtype)
        mx = torch.full((B * C, self.d), -1e4, device=dev, dtype=h.dtype).scatter_reduce(
            0, key[:, None].expand(-1, self.d), h, reduce="amax", include_self=True)
        mx = torch.where(n[:, None] > 0, mx, torch.zeros_like(mx))
        cls = self.cls_mlp(torch.cat([mean, mx], 1)).reshape(B, C, self.d)
        empty = (torch.zeros(B * C, device=dev).index_add_(0, key, torch.ones_like(key, dtype=torch.float32)) == 0).reshape(B, C)
        cls = self.cls_tf(cls, geo_c[None].expand(B, -1, -1).to(cls.dtype), pad=empty)
        h = h + cls[tok_b, tok_c]
        # depth mixer over the slices of every occupied tower (dense (towers, C) with a padding mask)
        n_tw = int(tb["n_towers"])
        tw = tb["tower"]
        seq = torch.zeros((n_tw, C, self.d), device=dev, dtype=h.dtype)
        seq[tw, tok_c] = h
        pad = torch.ones((n_tw, C), device=dev, dtype=torch.bool)
        pad[tw, tok_c] = False
        out = self.depth_tf(seq, geo_c[None].expand(n_tw, -1, -1).to(seq.dtype), pad=pad)
        return self.head(out[tw, tok_c]).squeeze(1)
