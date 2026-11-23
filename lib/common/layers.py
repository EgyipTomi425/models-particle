"""Network blocks shared by the segmentation and angle models."""

import torch
import torch.nn as nn


def groups(ch):
    for g in (8, 4, 2, 1):
        if ch % g == 0:
            return g
    return 1


class ConvGNAct(nn.Module):

    def __init__(self, in_ch, out_ch, kernel=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv3d(
            in_ch, out_ch, kernel_size=kernel, stride=stride, padding=padding, bias=False
        )
        self.norm = nn.GroupNorm(groups(out_ch), out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class SE3D(nn.Module):

    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.mlp = nn.Sequential(
            nn.Conv3d(channels, hidden, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv3d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.mlp(self.pool(x))


class ResidualSE3D(nn.Module):

    def __init__(self, channels):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups(channels), channels)
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups(channels), channels)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1, bias=False)
        self.act = nn.SiLU(inplace=True)
        self.se = SE3D(channels)

    def forward(self, x):
        y = self.conv1(self.act(self.norm1(x)))
        y = self.conv2(self.act(self.norm2(y)))
        return x + self.se(y)


class FactorizedCalorimeter3D(nn.Module):

    def __init__(self, channels):
        super().__init__()
        self.xy = nn.Conv3d(
            channels, channels, (7, 7, 1), padding=(3, 3, 0), groups=channels, bias=False
        )
        self.z = nn.Conv3d(
            channels, channels, (1, 1, 3), padding=(0, 0, 1), groups=channels, bias=False
        )
        self.local = nn.Conv3d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.mix = nn.Sequential(
            nn.Conv3d(channels * 3, channels, 1, bias=False),
            nn.GroupNorm(groups(channels), channels),
            nn.SiLU(inplace=True),
            SE3D(channels),
        )

    def forward(self, x):
        y = torch.cat((self.xy(x), self.z(x), self.local(x)), dim=1)
        return x + self.mix(y)


class CoordinateGate3D(nn.Module):

    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 8)
        self.net = nn.Sequential(
            nn.Conv3d(3, hidden, 1, bias=False),
            nn.GroupNorm(groups(hidden), hidden),
            nn.SiLU(inplace=True),
            nn.Conv3d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, features, xyz):
        return features * (0.5 + self.net(xyz))


class VoxelHitEncoder(nn.Module):
    """DeepSets over the hits inside each voxel (PointNet, PVCNN point branch).

    The input carries n_slots hit slots per voxel as channels, (B, n_slots * n_features, D,
    H, W); a slot is empty when its first feature (the hit energy) is 0. A shared MLP
    encodes every hit, a masked mean and max pool the voxel's hits, and a linear layer maps
    them to out_channels. Only occupied voxels are computed. The projection starts at zero,
    so a new network first behaves as if the encoder were not there.
    """

    def __init__(self, n_slots, n_features, hidden=32, out_channels=16):
        super().__init__()
        self.n_slots = int(n_slots)
        self.n_features = int(n_features)
        self.out_channels = int(out_channels)
        self.mlp = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.proj = nn.Linear(2 * hidden, out_channels)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, slots):
        b, _, d, h, w = slots.shape
        flat = slots.view(b, self.n_slots, self.n_features, d * h * w)
        filled = flat[:, :, 0] > 0
        bi, vi = filled.any(dim=1).nonzero(as_tuple=True)
        hits = flat[bi, :, :, vi]
        valid = filled[bi, :, vi]
        y = self.mlp(hits)
        weight = valid.unsqueeze(-1).to(y.dtype)
        mean = (y * weight).sum(dim=1) / weight.sum(dim=1).clamp_min(1.0)
        peak = y.masked_fill(~valid.unsqueeze(-1), float("-inf")).amax(dim=1)
        encoded = self.proj(torch.cat((mean, peak), dim=-1))
        out = slots.new_zeros((b, d * h * w, self.out_channels), dtype=encoded.dtype)
        out[bi, vi] = encoded
        return out.permute(0, 2, 1).reshape(b, self.out_channels, d, h, w)


def hit_slots(voxel_key, energy, features, n_slots):
    """The n_slots most energetic hits of every voxel as a (voxels, n_slots * F) array.

    voxel_key: one integer per hit naming its voxel; the rows follow np.unique(voxel_key).
    features: (hits, F), the first feature must be positive for a real hit.
    """
    import numpy as np

    order = np.lexsort((-energy, voxel_key))
    key = voxel_key[order]
    uniq, start = np.unique(key, return_index=True)
    rank = np.arange(len(key)) - np.repeat(start, np.diff(np.append(start, len(key))))
    keep = rank < n_slots
    row = np.searchsorted(uniq, key[keep])
    out = np.zeros((len(uniq), n_slots, features.shape[1]), dtype=np.float32)
    out[row, rank[keep]] = features[order[keep]]
    return uniq, out.reshape(len(uniq), n_slots * features.shape[1])
