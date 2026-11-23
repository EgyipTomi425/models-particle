"""Network definition."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...common.layers import VoxelHitEncoder
from . import config as cfg


class DropPath(nn.Module):

    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x
        keep = 1.0 - self.p
        mask = torch.empty(x.shape[0], 1, 1, device=x.device).bernoulli_(keep) / keep
        return x * mask

    def extra_repr(self) -> str:
        return f"p={self.p:.3f}"


def build_rope_freqs(
    grid: int, d_head: int, device: torch.device, base: float = 10000.0
) -> torch.Tensor:
    assert d_head % 6 == 0, "d_head must be divisible by 6 for 3D RoPE"
    half = d_head // 6
    theta = 1.0 / base ** (torch.arange(0, half, device=device).float() / half)
    coords = torch.stack(
        torch.meshgrid(
            torch.arange(grid, device=device, dtype=torch.float32),
            torch.arange(grid, device=device, dtype=torch.float32),
            torch.arange(grid, device=device, dtype=torch.float32),
            indexing="ij",
        ),
        dim=-1,
    ).reshape(-1, 3)
    freqs_x = torch.outer(coords[:, 0], theta)
    freqs_y = torch.outer(coords[:, 1], theta)
    freqs_z = torch.outer(coords[:, 2], theta)
    freqs = torch.cat([freqs_x, freqs_y, freqs_z], dim=-1)
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_rope(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    x_c = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    f = freqs.unsqueeze(0).unsqueeze(0)
    x_rot = torch.view_as_real(x_c * f).flatten(-2)
    return x_rot.to(x.dtype)


class SwiGLU(nn.Module):

    def __init__(self, d: int, expansion: float = 4.0):
        super().__init__()
        h = int(d * expansion * 2 / 3)
        h = (h + 7) // 8 * 8
        self.w1 = nn.Linear(d, h, bias=False)
        self.w2 = nn.Linear(d, h, bias=False)
        self.w3 = nn.Linear(h, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class FlashMHA(nn.Module):

    def __init__(self, d: int, nhead: int, dropout: float = 0.0):
        super().__init__()
        assert d % nhead == 0
        self.nhead = nhead
        self.dh = d // nhead
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.drop = dropout

    def forward(self, x: torch.Tensor, freqs: torch.Tensor | None = None) -> torch.Tensor:
        B, T, d = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.nhead, self.dh)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        if freqs is not None:
            n_spatial = freqs.shape[0]
            if T > n_spatial:
                q_s, k_s = (q[:, :, -n_spatial:], k[:, :, -n_spatial:])
                q = torch.cat([q[:, :, :-n_spatial], apply_rope(q_s, freqs)], dim=2)
                k = torch.cat([k[:, :, :-n_spatial], apply_rope(k_s, freqs)], dim=2)
            else:
                q = apply_rope(q, freqs)
                k = apply_rope(k, freqs)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop if self.training else 0.0)
        out = out.transpose(1, 2).reshape(B, T, d)
        return self.proj(out)


class TransformerBlock(nn.Module):

    def __init__(
        self,
        d: int,
        nhead: int,
        drop_path: float = 0.0,
        attn_drop: float = 0.0,
        ls_init: float = 0.0001,
    ):
        super().__init__()
        self.norm1 = nn.RMSNorm(d)
        self.attn = FlashMHA(d, nhead, attn_drop)
        self.ls1 = nn.Parameter(ls_init * torch.ones(d))
        self.norm2 = nn.RMSNorm(d)
        self.ffn = SwiGLU(d)
        self.ls2 = nn.Parameter(ls_init * torch.ones(d))
        self.dp = DropPath(drop_path)

    def forward(self, x: torch.Tensor, freqs: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.dp(self.ls1 * self.attn(self.norm1(x), freqs))
        x = x + self.dp(self.ls2 * self.ffn(self.norm2(x)))
        return x


def norm3d(channels: int) -> nn.BatchNorm3d:
    """BatchNorm: its population statistics keep each shower's absolute energy scale, which a
    per-sample norm (GroupNorm) would remove in the first layers. The EMA weights get their own
    statistics (training.recalibrate_batchnorm)."""
    return nn.BatchNorm3d(channels)


class DSConvBlock3D(nn.Module):

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.dw1 = nn.Conv3d(in_ch, in_ch, 3, padding=1, groups=in_ch, bias=False)
        self.pw1 = nn.Conv3d(in_ch, out_ch, 1, bias=False)
        self.norm1 = norm3d(out_ch)
        self.dw2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, groups=out_ch, bias=False)
        self.pw2 = nn.Conv3d(out_ch, out_ch, 1, bias=False)
        self.norm2 = norm3d(out_ch)
        self.act = nn.LeakyReLU(0.1, inplace=True)
        self.skip = (
            nn.Sequential(nn.Conv3d(in_ch, out_ch, 1, bias=False), norm3d(out_ch))
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.pw1(self.dw1(x))))
        h = self.norm2(self.pw2(self.dw2(h)))
        return self.act(h + self.skip(x))


class CNNBackbone(nn.Module):

    def __init__(
        self,
        d_model: int,
        base_ch: int = 32,
        grid_size: int = cfg.GRID_SIZE,
        min_feature_size: int = 8,
        n_scales: int = 4,
        in_channels: int = 2,
    ):
        super().__init__()
        assert 1 <= n_scales <= 4, "n_scales must be between 1 and 4"
        assert grid_size % 8 == 0, "grid_size must be divisible by 8 (3 halving stages)"
        ch = [in_channels, base_ch, base_ch * 2, base_ch * 4, base_ch * 8]
        self.l0 = DSConvBlock3D(ch[0], ch[1])
        self.p0 = nn.AvgPool3d(2)
        self.l1 = DSConvBlock3D(ch[1], ch[2])
        self.p1 = nn.AvgPool3d(2)
        self.l2 = DSConvBlock3D(ch[2], ch[3])
        self.p2 = nn.AvgPool3d(2)
        self.l3 = DSConvBlock3D(ch[3], ch[4])
        res = [grid_size, grid_size // 2, grid_size // 4, grid_size // 8]
        assert all(
            (r % min_feature_size == 0 for r in res)
        ), "min_feature_size must evenly divide every backbone level's resolution"
        pool = [r // min_feature_size for r in res]

        def _proj(in_ch: int, pool: int) -> nn.Sequential:
            layers = ([nn.AvgPool3d(pool)] if pool > 1 else []) + [
                nn.Conv3d(in_ch, d_model, 1, bias=False),
                norm3d(d_model),
                nn.GELU(),
            ]
            return nn.Sequential(*layers)

        self.keep_from = 4 - n_scales
        self.projs = nn.ModuleList([_proj(ch[i + 1], pool[i]) for i in range(self.keep_from, 4)])

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        return self.from_first_block(self.l0(x))

    def from_first_block(self, f0: torch.Tensor) -> list[torch.Tensor]:
        f1 = self.l1(self.p0(f0))
        f2 = self.l2(self.p1(f1))
        f3 = self.l3(self.p2(f2))
        feats = [f0, f1, f2, f3][self.keep_from :]
        return [proj(f) for proj, f in zip(self.projs, feats)]


class IntraSpatialAttn(nn.Module):

    def __init__(
        self,
        d: int,
        nhead: int,
        num_layers: int = 1,
        drop_path: float = 0.0,
        block_grid: int = 2,
        min_feature_size: int = 8,
    ):
        super().__init__()
        assert (
            min_feature_size % block_grid == 0
        ), "min_feature_size must be divisible by block_grid"
        self.g = block_grid
        nb = block_grid**3
        self.cls = nn.Parameter(torch.zeros(1, nb, 1, d))
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.layers = nn.ModuleList(
            [TransformerBlock(d, nhead, drop_path) for _ in range(num_layers)]
        )
        self.register_buffer(
            "rope_freqs",
            build_rope_freqs(
                min_feature_size // block_grid, d // nhead, device=torch.device("cpu")
            ),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, D, d = x.shape
        g = self.g
        bh, bw, bd = (H // g, W // g, D // g)
        nb = g**3
        T = bh * bw * bd
        x = x.view(B, g, bh, g, bw, g, bd, d)
        x = x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous().view(B, nb, T, d)
        cls = self.cls.expand(B, -1, -1, -1)
        x = torch.cat([cls, x], dim=2)
        x = x.view(B * nb, T + 1, d)
        for layer in self.layers:
            x = layer(x, self.rope_freqs)
        return x.view(B, nb, T + 1, d)[:, :, 0, :]


class CrossScaleAttn(nn.Module):

    def __init__(self, d: int, nhead: int, num_layers: int = 1, drop_path: float = 0.0):
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, 1, 1, d))
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.layers = nn.ModuleList(
            [TransformerBlock(d, nhead, drop_path) for _ in range(num_layers)]
        )

    def forward(self, scale_cls: torch.Tensor) -> torch.Tensor:
        B, S, nb, d = scale_cls.shape
        x = scale_cls.permute(0, 2, 1, 3).contiguous()
        cls = self.cls.expand(B, nb, -1, -1)
        x = torch.cat([cls, x], dim=2).view(B * nb, S + 1, d)
        for layer in self.layers:
            x = layer(x)
        return x.view(B, nb, S + 1, d)[:, :, 0, :]


class InterBlockAttn(nn.Module):

    def __init__(self, d: int, nhead: int, num_layers: int = 2, drop_path: float = 0.0):
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.layers = nn.ModuleList(
            [TransformerBlock(d, nhead, drop_path) for _ in range(num_layers)]
        )

    def forward(self, block_cls: torch.Tensor) -> torch.Tensor:
        B = block_cls.shape[0]
        x = torch.cat([self.cls.expand(B, -1, -1), block_cls], dim=1)
        for layer in self.layers:
            x = layer(x)
        return x[:, 0, :]


class ParticleCNNTransformer(nn.Module):

    def __init__(
        self,
        base_ch: int = 32,
        d_model: int = 128,
        nhead: int = 8,
        intra_layers: int = 1,
        cross_layers: int = 1,
        inter_layers: int = 2,
        drop_path: float = 0.1,
        attn_drop: float = 0.0,
        block_grid: int = 2,
        n_scales: int = 4,
        grid_size: int = cfg.GRID_SIZE,
        min_feature_size: int = 8,
        calo_context: bool = False,
        hit_slots: int = 0,
        hit_features: int = 4,
        hit_channels: int = 8,
        hit_hidden: int = 32,
    ):
        """hit_slots > 0: the input carries hit_slots * hit_features slot channels after the
        energy channel, read by a VoxelHitEncoder (software compensation from the hits).
        calo_context: the particle's total voxel energy and occupied-voxel count go to the
        head as standardized scalars, plus a linear path from them to the output (the
        calorimetric estimate the network corrects, as in the DRN energy regression)."""
        super().__init__()
        assert d_model % nhead == 0
        assert d_model // nhead % 6 == 0, "d_model//nhead must be divisible by 6 for 3D RoPE"
        self.calo_context = bool(calo_context)
        n_ctx = 2 if self.calo_context else 0
        self.d_model = d_model
        self.grid_size = grid_size
        self.min_feature_size = min_feature_size
        self.block_grid = block_grid
        self.hit_encoder = None
        if hit_slots:
            self.hit_encoder = VoxelHitEncoder(hit_slots, hit_features, hit_hidden, hit_channels)
        self.cnn = CNNBackbone(
            d_model,
            base_ch,
            grid_size=grid_size,
            min_feature_size=min_feature_size,
            n_scales=n_scales,
            in_channels=2 + (hit_channels if hit_slots else 0),
        )
        self.intra = IntraSpatialAttn(
            d_model, nhead, intra_layers, drop_path, block_grid, min_feature_size=min_feature_size
        )
        self.cross = CrossScaleAttn(d_model, nhead, cross_layers, drop_path)
        self.inter = InterBlockAttn(d_model, nhead, inter_layers, drop_path)
        self.pool_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model, bias=False), nn.RMSNorm(d_model), nn.GELU()
        )
        self.head = nn.Sequential(
            nn.Linear(d_model + n_ctx, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 1),
        )
        if self.calo_context:
            self.register_buffer("calo_mean", torch.zeros(n_ctx))
            self.register_buffer("calo_std", torch.ones(n_ctx))
            self.calo_linear = nn.Linear(n_ctx, 1)
        self._init_weights()

    def set_calo_stats(self, mean, std, target_mean):
        """Standardization of the context scalars; the linear path starts at the target mean."""
        self.calo_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.calo_std.copy_(torch.as_tensor(std, dtype=torch.float32))
        nn.init.zeros_(self.calo_linear.weight)
        nn.init.constant_(self.calo_linear.bias, float(target_mean))

    @staticmethod
    def calo_features(energy: torch.Tensor) -> torch.Tensor:
        """(total voxel energy, occupied voxels) of each input grid."""
        e = energy.float().clamp_min(0.0).flatten(1)
        return torch.stack([e.sum(dim=1), (e > 0).float().sum(dim=1)], dim=1)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="leaky_relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.from_first_block(self.first_block(x), x[:, :1])

    def first_block(self, x: torch.Tensor) -> torch.Tensor:
        """Output of the first CNN block (cnn.l0), the layer Grad-CAM and Shap-CAM explain."""
        e = x[:, :1].clamp(0.0, 1.0)
        comp = torch.where(e > 1e-08, 1.0 - e, torch.zeros_like(e))
        channels = [e, comp]
        if self.hit_encoder is not None:
            channels.append(self.hit_encoder(x[:, 1:].float()).to(e.dtype))
        return self.cnn.l0(torch.cat(channels, dim=1))

    def from_first_block(self, f0: torch.Tensor, energy: torch.Tensor) -> torch.Tensor:
        """The rest of the network; energy: the input energy channel x[:, :1]."""
        B = f0.shape[0]
        e = energy.clamp(0.0, 1.0)
        scale_maps = self.cnn.from_first_block(f0)
        scale_tokens = [fm.permute(0, 2, 3, 4, 1).contiguous() for fm in scale_maps]
        cls_per_scale = torch.stack([self.intra(st) for st in scale_tokens], dim=1)
        block_cls = self.cross(cls_per_scale)
        global_cls = self.inter(block_cls)
        kernel = self.grid_size // self.min_feature_size
        nb = self.block_grid**3
        t_blk = (self.min_feature_size // self.block_grid) ** 3
        e8 = F.avg_pool3d(e, kernel_size=kernel).view(B, -1)
        w = e8.view(B, nb, t_blk).mean(2)
        w = w / w.sum(1, keepdim=True).clamp(min=1e-06)
        e_mean = (block_cls * w.unsqueeze(-1)).sum(1)
        pooled = self.pool_proj(torch.cat([global_cls, e_mean], dim=-1))
        if not self.calo_context:
            return self.head(pooled)
        ctx = (self.calo_features(energy) - self.calo_mean) / self.calo_std
        ctx = ctx.to(pooled.dtype)
        return self.head(torch.cat([pooled, ctx], dim=-1)) + self.calo_linear(ctx)

    def count_parameters(self) -> int:
        return sum((p.numel() for p in self.parameters() if p.requires_grad))

    def parameter_breakdown(self) -> dict[str, int]:
        parts = {
            "CNN backbone": self.cnn,
            "Stage 1 intra-block": self.intra,
            "Stage 2 cross-scale": self.cross,
            "Stage 3 inter-block": self.inter,
            "Hit encoder": list(self.hit_encoder.parameters()) if self.hit_encoder else [],
            "Pool + head": list(self.pool_proj.parameters())
            + list(self.head.parameters())
            + (list(self.calo_linear.parameters()) if self.calo_context else []),
        }
        return {
            k: sum(
                (
                    p.numel()
                    for p in (v if isinstance(v, list) else v.parameters())
                    if p.requires_grad
                )
            )
            for k, v in parts.items()
        }
