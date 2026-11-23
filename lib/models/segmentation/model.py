"""Network definition."""

import torch
import torch.nn as nn

from ...common.layers import (
    ConvGNAct,
    CoordinateGate3D,
    FactorizedCalorimeter3D,
    ResidualSE3D,
    SE3D,
    VoxelHitEncoder,
    groups,
)
from . import config as cfg
from .data import total_input_channels


class MultiScaleDilated3D(nn.Module):

    def __init__(self, channels):
        super().__init__()
        self.d1 = nn.Conv3d(
            channels, channels, kernel_size=3, padding=1, dilation=1, groups=channels, bias=False
        )
        self.d2 = nn.Conv3d(
            channels, channels, kernel_size=3, padding=2, dilation=2, groups=channels, bias=False
        )
        self.d3 = nn.Conv3d(
            channels, channels, kernel_size=3, padding=3, dilation=3, groups=channels, bias=False
        )
        self.mix = nn.Sequential(
            nn.Conv3d(channels * 3, channels, kernel_size=1, bias=False),
            nn.GroupNorm(groups(channels), channels),
            nn.SiLU(inplace=True),
            SE3D(channels),
        )

    def forward(self, x):
        y = torch.cat((self.d1(x), self.d2(x), self.d3(x)), dim=1)
        return x + self.mix(y)


class SinusoidalPositionalEncoding3D(nn.Module):

    def __init__(self, channels):
        super().__init__()
        self.channels = int(channels)
        self.n_freq = max(1, channels // 6)
        freq = torch.arange(self.n_freq, dtype=torch.float32) + 1.0
        self.register_buffer("freq", freq.view(1, self.n_freq, 1, 1, 1), persistent=False)

    def forward(self, x):
        b, _, d, h, w = x.shape
        device = x.device
        dtype = x.dtype
        xs = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype).view(1, 1, 1, 1, w)
        ys = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype).view(1, 1, 1, h, 1)
        zs = torch.linspace(-1.0, 1.0, d, device=device, dtype=dtype).view(1, 1, d, 1, 1)
        freq = self.freq.to(device=device, dtype=dtype)
        parts = []
        for coord in (xs, ys, zs):
            phase = (coord * freq).expand(1, self.n_freq, d, h, w)
            parts.append(torch.sin(phase))
            parts.append(torch.cos(phase))
        pe = torch.cat(parts, dim=1)
        if pe.shape[1] < self.channels:
            pe = torch.cat(
                (
                    pe,
                    torch.zeros(
                        (1, self.channels - pe.shape[1], d, h, w), device=device, dtype=dtype
                    ),
                ),
                dim=1,
            )
        else:
            pe = pe[:, : self.channels]
        return x + pe.expand(b, -1, -1, -1, -1)


class AxialAttention3D(nn.Module):

    def __init__(self, channels, heads=4):
        super().__init__()
        if channels % heads != 0:
            raise ValueError(f"channels={channels} must be divisible by heads={heads}")
        self.norm_x = nn.LayerNorm(channels)
        self.norm_y = nn.LayerNorm(channels)
        self.norm_z = nn.LayerNorm(channels)
        self.attn_x = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.attn_y = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.attn_z = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.posenc = SinusoidalPositionalEncoding3D(channels)
        self.norm_ffn = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * 2), nn.GELU(), nn.Linear(channels * 2, channels)
        )

    @staticmethod
    def _attend_axis(x, axis, norm, attn):
        b, c, d, h, w = x.shape
        if axis == 2:
            seq = x.permute(0, 3, 4, 2, 1).reshape(b * h * w, d, c)
        elif axis == 3:
            seq = x.permute(0, 2, 4, 3, 1).reshape(b * d * w, h, c)
        else:
            seq = x.permute(0, 2, 3, 4, 1).reshape(b * d * h, w, c)
        y = norm(seq)
        out, _ = attn(y, y, y, need_weights=False)
        seq = seq + out
        if axis == 2:
            return seq.reshape(b, h, w, d, c).permute(0, 4, 3, 1, 2)
        if axis == 3:
            return seq.reshape(b, d, w, h, c).permute(0, 4, 1, 3, 2)
        return seq.reshape(b, d, h, w, c).permute(0, 4, 1, 2, 3)

    def forward(self, x):
        x = self.posenc(x)
        y = self._attend_axis(x, 2, self.norm_x, self.attn_x)
        y = self._attend_axis(y, 3, self.norm_y, self.attn_y)
        y = self._attend_axis(y, 4, self.norm_z, self.attn_z)
        b, c, d, h, w = y.shape
        tokens = y.flatten(2).transpose(1, 2)
        tokens = tokens + self.ffn(self.norm_ffn(tokens))
        return tokens.transpose(1, 2).reshape(b, c, d, h, w)


class GlobalContextAttention3D(nn.Module):

    def __init__(self, channels, heads=8):
        super().__init__()
        self.posenc = SinusoidalPositionalEncoding3D(channels)
        self.norm1 = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(embed_dim=channels, num_heads=heads, batch_first=True)
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * 2), nn.GELU(), nn.Linear(channels * 2, channels)
        )

    def forward(self, x):
        x = self.posenc(x)
        b, c, d, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        y = self.norm1(tokens)
        z, _ = self.attn(y, y, y, need_weights=False)
        tokens = tokens + z
        tokens = tokens + self.ffn(self.norm2(tokens))
        return tokens.transpose(1, 2).reshape(b, c, d, h, w)


class GatedSkip3D(nn.Module):

    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv3d(channels * 2, channels, kernel_size=1, bias=False),
            nn.GroupNorm(groups(channels), channels),
            nn.SiLU(inplace=True),
            nn.Conv3d(channels, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, skip, decoder):
        gate = self.gate(torch.cat((skip, decoder), dim=1))
        return skip * (0.5 + gate)


class SpatialAttention3D(nn.Module):

    def __init__(self, kernel_size=5):
        super().__init__()
        self.conv = nn.Conv3d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        mean_map = x.mean(dim=1, keepdim=True)
        max_map = x.amax(dim=1, keepdim=True)
        gate = torch.sigmoid(self.conv(torch.cat((mean_map, max_map), dim=1)))
        return x * (1.0 + gate)


class _QueryLayer(nn.Module):
    """Pre-LN decoder layer: the queries read the voxel tokens (cross-attention), then each
    other (self-attention), then a feed-forward block."""

    def __init__(self, dim, memory_channels, heads):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_m = nn.LayerNorm(memory_channels)
        self.cross = nn.MultiheadAttention(
            dim, heads, kdim=memory_channels, vdim=memory_channels, batch_first=True
        )
        self.norm_s = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm_f = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, q, memory):
        m = self.norm_m(memory)
        q = q + self.cross(self.norm_q(q), m, m, need_weights=False)[0]
        s = self.norm_s(q)
        q = q + self.self_attn(s, s, s, need_weights=False)[0]
        return q + self.ffn(self.norm_f(q))


class ParticleQueryHead(nn.Module):
    """Two exchangeable particle queries (DETR, Slot Attention, Mask2Former; deep clustering in
    source separation). They read the bottleneck (1/4 resolution) and the decoder features at 1/2
    resolution, and their
    embeddings meet a per-voxel embedding of the full-resolution features: the voxel logit
    gains gate * <q_A - q_B, e_voxel>. A voxel's share is thereby decided against one global
    description of each shower instead of its neighbourhood alone.

    forward() returns q_A - q_B, (B, embed); the per-voxel part is in voxel_logit()."""

    def __init__(self, coarse_channels, mid_channels, fine_channels, dim=96, heads=4, embed=32):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(2, dim) * 0.02)
        self.pos_mid = SinusoidalPositionalEncoding3D(mid_channels)
        self.layers = nn.ModuleList(
            [_QueryLayer(dim, coarse_channels, heads), _QueryLayer(dim, mid_channels, heads)]
        )
        self.query_embed = nn.Linear(dim, embed)
        self.voxel_embed = nn.Conv3d(fine_channels, embed, kernel_size=1)
        # LayerScale-like small start: the network begins as the plain U-Net
        self.gate = nn.Parameter(torch.full((1,), 0.1))

    def forward(self, coarse, mid):
        q = self.queries.unsqueeze(0).expand(coarse.shape[0], -1, -1)
        # the bottleneck tokens already carry a positional encoding (GlobalContextAttention3D)
        memories = (coarse, self.pos_mid(mid))
        for layer, memory in zip(self.layers, memories):
            q = layer(q, memory.flatten(2).transpose(1, 2))
        e = self.query_embed(q)
        return e[:, 0] - e[:, 1]

    def voxel_logit(self, fine, query_delta):
        e = self.voxel_embed(fine)
        scale = self.gate / e.shape[1] ** 0.5
        return scale * torch.einsum("be,bexyz->bxyz", query_delta.to(e.dtype), e).unsqueeze(1)


class FractionResUNet3D(nn.Module):

    def __init__(
        self,
        in_channels=None,
        base=cfg.BASE_CH,
        mid=cfg.MID_CH,
        bottleneck=cfg.BOT_CH,
        hit_slots=0,
        hit_features=3,
        hit_channels=16,
        hit_hidden=32,
        grid_size=cfg.GRID_SIZE,
        particle_queries=False,
    ):
        """hit_slots > 0: the input also carries hit_slots * hit_features slot channels after
        the in_channels voxel channels, read by a VoxelHitEncoder (PVCNN point branch).
        grid_size: the input is (B, C, g, g, g); two stride-2 stages, so g % 4 == 0.
        particle_queries: add the ParticleQueryHead to the voxel logit."""
        super().__init__()
        if grid_size % 4:
            raise ValueError(f"grid_size must be divisible by 4, got {grid_size}")
        self.grid_size = int(grid_size)
        if in_channels is None:
            in_channels = total_input_channels()
        self.n_voxel_channels = int(in_channels)
        self.hit_encoder = None
        if hit_slots:
            self.hit_encoder = VoxelHitEncoder(hit_slots, hit_features, hit_hidden, hit_channels)
        in_channels = self.n_voxel_channels + (hit_channels if hit_slots else 0)
        self.in_channels = int(in_channels)
        self.stem = nn.Sequential(ConvGNAct(in_channels, base, kernel=3), ResidualSE3D(base))
        self.coord_gate = CoordinateGate3D(base)
        self.down1 = ConvGNAct(base, mid, kernel=3, stride=2, padding=1)
        self.enc1 = nn.Sequential(
            ResidualSE3D(mid), FactorizedCalorimeter3D(mid), ResidualSE3D(mid)
        )
        self.axial = AxialAttention3D(mid, heads=4)
        self.down2 = ConvGNAct(mid, bottleneck, kernel=3, stride=2, padding=1)
        self.bottleneck_pre = nn.Sequential(
            ResidualSE3D(bottleneck),
            FactorizedCalorimeter3D(bottleneck),
            MultiScaleDilated3D(bottleneck),
        )
        self.global_context = GlobalContextAttention3D(bottleneck, heads=8)
        self.bottleneck_post = nn.Sequential(ResidualSE3D(bottleneck))
        self.up1 = nn.ConvTranspose3d(bottleneck, mid, kernel_size=2, stride=2)
        self.gate1 = GatedSkip3D(mid)
        self.dec1 = nn.Sequential(ConvGNAct(mid * 2, mid, kernel=3), ResidualSE3D(mid))
        self.aux_head = nn.Conv3d(mid, 1, kernel_size=1)
        self.up2 = nn.ConvTranspose3d(mid, base, kernel_size=2, stride=2)
        self.gate2 = GatedSkip3D(base)
        self.dec2 = nn.Sequential(
            ConvGNAct(base * 2, base, kernel=3), ResidualSE3D(base), ResidualSE3D(base)
        )
        self.spatial_attention = SpatialAttention3D(kernel_size=5)
        self.input_fusion = nn.Sequential(
            nn.Conv3d(base + self.in_channels, base, kernel_size=1, bias=False),
            nn.GroupNorm(groups(base), base),
            nn.SiLU(inplace=True),
        )
        self.refine = nn.Sequential(
            ResidualSE3D(base), FactorizedCalorimeter3D(base), ResidualSE3D(base)
        )
        self.head = nn.Conv3d(base, 1, kernel_size=1)
        nn.init.zeros_(self.head.bias)
        self.query_head = ParticleQueryHead(bottleneck, mid, base) if particle_queries else None

    def voxel_head(self, fine, query_delta=None):
        """Voxel logit from the full-resolution features alone (given the event's particle
        queries): the exact Shap-CAM in explain.py relies on this locality."""
        logits = self.head(fine)
        if query_delta is not None:
            logits = logits + self.query_head.voxel_logit(fine, query_delta)
        return logits

    def forward(self, x):
        if tuple(x.shape[-3:]) != (self.grid_size,) * 3:
            raise ValueError(f"Expected {self.grid_size}^3 input, got {tuple(x.shape[-3:])}")
        if self.hit_encoder is not None:
            hits = self.hit_encoder(x[:, self.n_voxel_channels :].float())
            x = torch.cat((x[:, : self.n_voxel_channels], hits.to(x.dtype)), dim=1)
        s0 = self.stem(x)
        s0 = self.coord_gate(s0, x[:, 2:5])
        e1 = self.down1(s0)
        e1 = self.enc1(e1)
        e1 = self.axial(e1)
        b = self.down2(e1)
        b = self.bottleneck_pre(b)
        b = self.global_context(b)
        b = self.bottleneck_post(b)
        d1 = self.up1(b)
        e1g = self.gate1(e1, d1)
        d1 = self.dec1(torch.cat((d1, e1g), dim=1))
        aux_logits = self.aux_head(d1)
        d2 = self.up2(d1)
        s0g = self.gate2(s0, d2)
        d2 = self.dec2(torch.cat((d2, s0g), dim=1))
        d2 = self.spatial_attention(d2)
        d2 = self.input_fusion(torch.cat((d2, x), dim=1))
        d2 = self.refine(d2)
        query_delta = self.query_head(b, d1) if self.query_head is not None else None
        logits = self.voxel_head(d2, query_delta)
        return (logits, aux_logits)

    def count_parameters(self):
        return sum((p.numel() for p in self.parameters() if p.requires_grad))
