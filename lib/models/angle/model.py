"""Network definition."""

import torch
import torch.nn as nn

from ...common.layers import (
    ConvGNAct,
    CoordinateGate3D,
    FactorizedCalorimeter3D,
    ResidualSE3D,
    SE3D,
    groups,
)
from . import config as cfg
from .data import geo_channel_offset, total_input_channels


class MultiScaleDilated3D(nn.Module):

    def __init__(self, channels):
        super().__init__()
        self.branches = nn.ModuleList(
            [
                nn.Conv3d(channels, channels, 3, padding=d, dilation=d, groups=channels, bias=False)
                for d in (1, 2, 3)
            ]
        )
        self.mix = nn.Sequential(
            nn.Conv3d(channels * 3, channels, 1, bias=False),
            nn.GroupNorm(groups(channels), channels),
            nn.SiLU(inplace=True),
            SE3D(channels),
        )

    def forward(self, x):
        y = torch.cat([b(x) for b in self.branches], dim=1)
        return x + self.mix(y)


class AngleCNN3D(nn.Module):

    def __init__(
        self,
        theta_v_mean,
        theta_v_std,
        in_channels=None,
        base=cfg.BASE_CH,
        mid=cfg.MID_CH,
        bottleneck=cfg.BOT_CH,
        context_dim=cfg.CONTEXT_DIM,
        prior="geometric",
        theta_prior=None,
        residual_scale=cfg.RESIDUAL_SCALE,
        grid_size=cfg.GRID_SIZE,
    ):
        """prior: "geometric" (weighted voxel polar angle) or "mean" (theta_prior).
        grid_size: the input is (B, C, g, g, g); two stride-2 stages, so g % 4 == 0."""
        super().__init__()
        if grid_size % 4:
            raise ValueError(f"grid_size must be divisible by 4, got {grid_size}")
        self.grid_size = int(grid_size)
        if in_channels is None:
            in_channels = total_input_channels()
        if prior not in ("geometric", "mean"):
            raise ValueError(f"Unknown prior {prior!r}")
        if prior == "geometric" and not cfg.USE_GEOMETRIC_ANGLE_CHANNELS:
            raise ValueError("The geometric prior needs USE_GEOMETRIC_ANGLE_CHANNELS")
        self.in_channels = int(in_channels)
        self.prior = prior
        self.residual_scale = float(residual_scale)
        self.register_buffer("theta_v_mean", torch.tensor(float(theta_v_mean)))
        self.register_buffer("theta_v_std", torch.tensor(float(theta_v_std)))
        if prior == "mean":
            self.register_buffer("theta_prior", torch.tensor(float(theta_prior)))
        self.stem = nn.Sequential(ConvGNAct(in_channels, base), ResidualSE3D(base))
        self.coord_gate = CoordinateGate3D(base)
        self.enc0 = nn.Sequential(FactorizedCalorimeter3D(base), ResidualSE3D(base))
        self.down1 = ConvGNAct(base, mid, stride=2)
        self.enc1 = nn.Sequential(
            ResidualSE3D(mid),
            FactorizedCalorimeter3D(mid),
            ResidualSE3D(mid),
            MultiScaleDilated3D(mid),
        )
        self.down2 = ConvGNAct(mid, bottleneck, stride=2)
        self.enc2 = nn.Sequential(
            ResidualSE3D(bottleneck), MultiScaleDilated3D(bottleneck), ResidualSE3D(bottleneck)
        )
        self.context = nn.Sequential(
            nn.Linear(2 * (mid + bottleneck), context_dim),
            nn.SiLU(inplace=True),
            nn.Linear(context_dim, context_dim),
            nn.SiLU(inplace=True),
        )
        self.film = nn.Linear(context_dim, 2 * base)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.input_fusion = nn.Sequential(
            nn.Conv3d(base + self.in_channels, base, 1, bias=False),
            nn.GroupNorm(groups(base), base),
            nn.SiLU(inplace=True),
        )
        self.refine = nn.Sequential(
            ResidualSE3D(base), FactorizedCalorimeter3D(base), ResidualSE3D(base)
        )
        self.weight_head = nn.Conv3d(base, 1, 1)
        nn.init.zeros_(self.weight_head.weight)
        nn.init.zeros_(self.weight_head.bias)
        self.residual = nn.Sequential(
            nn.Linear(context_dim + 2 * base + 1, 128), nn.SiLU(inplace=True), nn.Linear(128, 1)
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        self.geo_offset = geo_channel_offset()

    def forward(self, x):
        if tuple(x.shape[-3:]) != (self.grid_size,) * 3:
            raise ValueError(f"Expected {self.grid_size}^3 input, got {tuple(x.shape[-3:])}")
        occ = x[:, 1:2]
        s0 = self.stem(x)
        s0 = self.coord_gate(s0, x[:, 2:5])
        s0 = self.enc0(s0)
        e1 = self.enc1(self.down1(s0))
        b = self.enc2(self.down2(e1))
        ctx = torch.cat(
            (
                e1.mean(dim=(2, 3, 4)),
                e1.amax(dim=(2, 3, 4)),
                b.mean(dim=(2, 3, 4)),
                b.amax(dim=(2, 3, 4)),
            ),
            dim=1,
        )
        ctx = self.context(ctx)
        gamma, beta = self.film(ctx).chunk(2, dim=1)
        h = s0 * (1.0 + gamma[:, :, None, None, None]) + beta[:, :, None, None, None]
        h = self.input_fusion(torch.cat((h, x), dim=1))
        h = self.refine(h)
        score = self.weight_head(h)
        with torch.autocast(device_type=x.device.type, enabled=False):
            occ32 = occ.float()
            score = score.float().masked_fill(occ32 < 0.5, -1000000000.0)
            w = torch.softmax(score.flatten(1), dim=1).view_as(score)
            theta_v = (
                x[:, self.geo_offset : self.geo_offset + 1].float() * self.theta_v_std
                + self.theta_v_mean
                if cfg.USE_GEOMETRIC_ANGLE_CHANNELS
                else None
            )
            theta_geo = self.prior_theta(
                w.flatten(1), None if theta_v is None else theta_v.flatten(1)
            )
            h32 = h.float()
            n_occ = occ32.flatten(1).sum(dim=1).clamp_min(1.0)
            pooled = torch.cat(
                (
                    (h32 * occ32).flatten(2).sum(dim=2) / n_occ[:, None],
                    (h32 * w).flatten(2).sum(dim=2),
                ),
                dim=1,
            )
            geo_feat = ((theta_geo - self.theta_v_mean) / self.theta_v_std)[:, None]
            delta = self.residual(torch.cat((ctx.float(), pooled, geo_feat), dim=1))[:, 0]
            theta = theta_geo + self.residual_scale * delta
        return dict(theta=theta, theta_geo=theta_geo, weights=w)

    def prior_theta(self, w, theta_v):
        """The estimate the residual corrects; w and theta_v are (batch, voxels)."""
        if self.prior == "geometric":
            return (w * theta_v).sum(dim=1)
        return self.theta_prior.expand(w.shape[0])

    def count_parameters(self):
        return sum((p.numel() for p in self.parameters() if p.requires_grad))
