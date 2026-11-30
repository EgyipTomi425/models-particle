"""Two-shower segmentation network for any longitudinal partition (particle issue #3).

Tokens are the occupied (tower, channel) cells of an event, with native inputs (no standardisation):
the energy in MeV, the energy per layer E / w_c in MeV, the channel's mean depth and its width in layers / 60.
1. A token MLP gives d features; per tower they are summed and max-pooled over its channels.
2. These tower features, the physical position of the lattice point (m) and the tower-existence mask form a
   (B, 2d + 3, 112, 112) map, and a 2D residual U-Net runs on the absolute tower lattice. The lattice is uniform in x and y;
   the depth is never convolved, so unequal channel widths never enter a kernel.
3. A token head, MLP([token features, U-Net features of its tower, depth, width]), gives the logit of f_A = E_A / E.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .towers import LATTICE


def mlp(n_in, n_hidden, n_out):
    return nn.Sequential(nn.Linear(n_in, n_hidden), nn.LayerNorm(n_hidden), nn.SiLU(), nn.Linear(n_hidden, n_out))


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.body = nn.Sequential(nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, ch, 3, padding=1),
                                  nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, ch, 3, padding=1))

    def forward(self, x):
        return x + self.body(x)


class UNet2D(nn.Module):
    def __init__(self, c_in, widths=(64, 128, 256), blocks=2):
        super().__init__()
        self.stem = nn.Conv2d(c_in, widths[0], 3, padding=1)
        self.down = nn.ModuleList()
        self.enc = nn.ModuleList()
        for i, w in enumerate(widths):
            self.enc.append(nn.Sequential(*[ResBlock(w) for _ in range(blocks)]))
            if i + 1 < len(widths):
                self.down.append(nn.Conv2d(w, widths[i + 1], 3, stride=2, padding=1))
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for i in range(len(widths) - 1, 0, -1):
            self.up.append(nn.Conv2d(widths[i], widths[i - 1], 3, padding=1))
            self.dec.append(nn.Sequential(nn.Conv2d(2 * widths[i - 1], widths[i - 1], 1),
                                          *[ResBlock(widths[i - 1]) for _ in range(blocks)]))
        self.out_ch = widths[0]

    def forward(self, x):
        x = self.stem(x)
        skips = []
        for i, enc in enumerate(self.enc):
            x = enc(x)
            if i < len(self.down):
                skips.append(x)
                x = self.down[i](x)
        for up, dec in zip(self.up, self.dec):
            x = up(F.interpolate(x, scale_factor=2, mode="nearest"))
            x = dec(torch.cat([x, skips.pop()], 1))
        return x


class ReadoutSegNet(nn.Module):
    def __init__(self, d=64, widths=(64, 128, 256), blocks=2):
        super().__init__()
        self.d = d
        self.token = mlp(4, d, d)
        self.unet = UNet2D(2 * d + 3, widths, blocks)
        self.head = mlp(d + self.unet.out_ch + 2, d, 1)

    def forward(self, tb, pos, exists):
        """tb: token batch from train.CellStore.batch; pos (2, L, L) in m and exists (L, L) as tensors on the device."""
        feat = torch.stack([tb["E"], tb["dens"], tb["z"], tb["w"]], 1)
        h = self.token(feat)                                                     # (T, d)
        n_tw = int(tb["n_towers"])
        tw = tb["tower"]
        s = torch.zeros((n_tw, self.d), device=h.device, dtype=h.dtype).index_add_(0, tw, h)
        mx = torch.full((n_tw, self.d), -1e4, device=h.device, dtype=h.dtype)
        mx = mx.scatter_reduce(0, tw[:, None].expand(-1, self.d), h, reduce="amax", include_self=True)
        B = int(tb["B"])
        grid = torch.zeros((B, 2 * self.d, LATTICE, LATTICE), device=h.device, dtype=h.dtype)
        tb_b, tb_x, tb_y = tb["tower_b"], tb["tower_ix"], tb["tower_iy"]
        grid[tb_b, :, tb_x, tb_y] = torch.cat([s, mx], 1)
        geo = torch.cat([pos, exists[None]], 0)[None].expand(B, -1, -1, -1).to(h.dtype)
        u = self.unet(torch.cat([grid, geo], 1))                                 # (B, out, L, L)
        u_tok = u[tb_b[tw], :, tb_x[tw], tb_y[tw]]                               # (T, out)
        return self.head(torch.cat([h, u_tok, feat[:, 2:]], 1)).squeeze(1)
