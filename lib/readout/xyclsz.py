"""X-Y slices -> CLS tokens -> a model along z: a segmentation network for any longitudinal readout (particle issue #3).

The user's idea, at the detector's own resolution and without data-derived normalisation. The tokens are the occupied
(tower, channel) cells of an event, with the native inputs of net3.py: energy and energy per layer in MeV, the
channel's mean depth and its width in layers / 60.
1. x-y: 3x3 convolutions on the tower lattice among the cells of the same channel (net3.SliceConv; shared weights,
   modulated by the channel's depth and width), evaluated at the occupied cells only.
2. CLS: every slice (event, channel) is summarised into one token by attention pooling over its cells. Separately,
   the summed energy of the slice and its energy-weighted transverse centre and spread are added.
3. z: a transformer over the CLS tokens of an event (one per channel, at most 60), with positions from the
   channels' depth and width. This is the longitudinal development of the whole event.
4. back: the slice's context goes to each of its cells. Per-tower depth attention (net3.DepthAttention) and one more
   x-y step follow, then a per-cell head (the A share of the cell, up to the arbitrary A/B labelling).

slots=True (arch "xyclsz3", with pos=True): the per-cell head is replaced by two slots per event (slot attention,
Locatello et al. 2020). Two learned initial slots attend over the event's cells for three rounds: each cell's weight is
split between the slots by a softmax (they compete for it) and scaled by log(1 + E/MeV); each slot is updated from the
weighted mean of its cells (GRU + MLP). A cell's A share is the softmax of its final attention to the two slots, so a
whole shower is assigned together. v2 still left 0.019 (class 0) and 0.079 (class 10) on pairs that share no or few
cells, where the old model has 0.0025 and 0.042: telling which cluster a cell belongs to needs an event-level
decision that per-cell offsets do not give.

per_channel=C (arch "xyclsz4", with pos and slots): every channel has its own x-y filters instead of the shared,
depth-and-width-modulated ones (PerChannelSliceConv); only for one fixed partition with C channels. The channels'
filters are independent but applied together, in one grouped matrix product over all cells (torch.nn.functional.
grouped_mm, the grouped GEMM of mixture-of-experts layers), not one channel after the other. per_channel_from_shared()
turns a shared-filter model into a per-channel one with the same output on a fixed partition.

XYClsZReg: steps 1-3 for one number per shower (its momentum or polar angle) instead of a segmentation, the
counterpart of the old energy and angle models (lib/scripts/arch_single.py trains it).

pos=True (arch "xyclsz2"): the cells also get their tower position (x, y in m) as input, and at step 4 their offset
from the energy centre of their slice and of the whole event (m). Without it (pos=False, the first version) a cell
knows only its 3x3-convolution neighbourhood and the slice summaries, not where it lies relative to the rest: on
val_opt the first version left an energy-weighted error of about 0.06 even on pairs with no shared cell (the old
model: 0.0025), at every distance between the showers.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .net import mlp
from .net3 import OFFSETS, DepthAttention, SliceConv, SparseFactorisedSegNet, size
from .train import N_LAYERS

Z_FIRST_MM, PITCH_MM = 3662.4, 20.5          # z of the front of the first layer and the layer pitch (as readout/oracle.py)


class ChannelGroups:
    """The cells of a batch grouped by their channel, built once per forward and shared by all per-channel blocks: the
    permutation that sorts the cells by channel, its inverse, and the int32 end offset of every channel's group (the
    jagged layout of torch.nn.functional.grouped_mm; empty channels are allowed)."""

    def __init__(self, chan, n_channels):
        self.chan = chan
        self.order = torch.argsort(chan, stable=True)
        self.inverse = torch.empty_like(self.order)
        self.inverse[self.order] = torch.arange(len(chan), device=chan.device)
        self.offs = torch.cumsum(torch.bincount(chan, minlength=n_channels), 0).to(torch.int32)

    def linear(self, x, w, b):
        """x[i] @ w[chan[i]] + b[chan[i]] for every cell i, all channels in one grouped matrix product. The product runs
        in the autocast precision when autocast is on (as x @ w would), otherwise in the precision of x."""
        dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
        y = F.grouped_mm(x.index_select(0, self.order).to(dt), w.to(dt), offs=self.offs)
        return y.index_select(0, self.inverse).to(x.dtype) + b.index_select(0, self.chan).to(x.dtype)


class PerChannelSliceConv(nn.Module):
    """net3.SliceConv with its own 3x3 filters for every channel (only for one fixed partition with n_channels channels).
    The filters are independent, but all channels are computed at once (ChannelGroups.linear). There is no depth-and-
    width modulation: on a fixed partition every channel has one depth and width, which its own filters absorb."""

    def __init__(self, d, n_channels):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        k = len(OFFSETS) * d
        self.w1 = nn.Parameter(torch.randn(n_channels, k, d) * k ** -0.5)
        self.b1 = nn.Parameter(torch.zeros(n_channels, d))
        self.lin2 = nn.Linear(d, d)

    def forward(self, h, nbr, geo, groups):
        idx, valid = nbr
        x = self.norm(h)
        x = (torch.index_select(x, 0, idx.reshape(-1)).reshape(len(h), len(OFFSETS), -1) * valid[..., None]).reshape(len(h), -1)
        return h + self.lin2(F.silu(groups.linear(x, self.w1, self.b1)))


def encode(net, tb, pos):
    """Steps 1-3 of the module docstring, shared by XYClsZNet and XYClsZReg: cell tokens -> x-y blocks -> one CLS token
    per slice (event, channel) -> transformer along z. Returns the cell features h, the slices' context ctx (B*C, d),
    the slice id of every cell, the cells' x, y (m) and energy (MeV), the slices' energy-weighted centres cx, cy, the
    (B, C) mask of empty slices, and what the later x-y steps need (towers, depth and width, neighbours, channel groups)."""
    tw = tb["tower"]
    B, C = size(tb["B"]), size(tb["C"])
    geo = torch.stack([tb["z"], tb["w"]], 1)
    x = pos[0][tb["tower_ix"][tw], tb["tower_iy"][tw]].float()          # tower position (m)
    y = pos[1][tb["tower_ix"][tw], tb["tower_iy"][tw]].float()
    feats = [tb["E"], tb["dens"], tb["z"], tb["w"]] + ([x, y] if net.use_pos else [])
    h = net.token(torch.stack(feats, 1))
    nbr = SparseFactorisedSegNet.neighbours(tb, tw)
    if net.per_channel and C != net.per_channel:
        raise ValueError(f"this model has filters for {net.per_channel} channels, the readout has {C}")
    conv_args = (ChannelGroups(tb["tok_c"], C),) if net.per_channel else ()
    conv_kw = {} if net.per_channel else {"chan": (tb["tok_c"], tb["geo_c"])}      # SliceConv's inference fast path
    for xy in net.xy:
        h = xy(h, nbr, geo, *conv_args, **conv_kw)
    # CLS per slice: attention pooling over the cells of (event, channel)
    sid = tb["tok_b"] * C + tb["tok_c"]
    n_sl = B * C
    s = net.score(h).squeeze(1).float()
    smax = s.new_full((n_sl,), -1e30).scatter_reduce(0, sid, s, reduce="amax", include_self=True)
    w = torch.exp(s - smax[sid])
    wsum = w.new_zeros(n_sl).index_add_(0, sid, w)
    a = (w / wsum[sid].clamp_min(1e-30)).to(h.dtype)
    pooled = h.new_zeros((n_sl, net.d)).index_add_(0, sid, a[:, None] * h)
    # physical summary of the slice: energy, energy-weighted centre (m) and spread, number of cells
    E = tb["E"].float()
    Es = E.new_zeros(n_sl).index_add_(0, sid, E)
    cx = E.new_zeros(n_sl).index_add_(0, sid, E * x) / Es.clamp_min(1e-12)
    cy = E.new_zeros(n_sl).index_add_(0, sid, E * y) / Es.clamp_min(1e-12)
    r2 = E.new_zeros(n_sl).index_add_(0, sid, E * ((x - cx[sid]) ** 2 + (y - cy[sid]) ** 2)) / Es.clamp_min(1e-12)
    nc = E.new_zeros(n_sl).index_add_(0, sid, torch.ones_like(E))
    phys = torch.stack([torch.log1p(Es), cx, cy, r2.sqrt(), torch.log1p(nc)], 1).to(h.dtype)
    cls = net.slice_in(torch.cat([pooled, phys], 1))
    # positions of the slices along z (every token of a slice has the same depth and width)
    sgeo = geo.new_zeros((n_sl, 2)).index_copy_(0, sid, geo)
    seq = (cls + net.z_pos(sgeo)).view(B, C, net.d)
    empty = (nc == 0).view(B, C)
    empty[:, 0] &= ~empty.all(1)                    # never mask a whole event (no cells at all cannot happen)
    ctx = net.z(seq, src_key_padding_mask=empty).reshape(n_sl, net.d)
    return h, ctx, sid, x, y, E, cx, cy, empty, tw, geo, nbr, conv_args


class XYClsZNet(nn.Module):
    def __init__(self, d=96, xy_blocks=3, z_layers=4, heads=4, pos=False, slots=False, slot_iters=3, per_channel=None):
        super().__init__()
        self.config = dict(d=d, xy_blocks=xy_blocks, z_layers=z_layers, heads=heads, pos=pos, slots=slots,
                           slot_iters=slot_iters, per_channel=per_channel)
        self.d, self.use_pos, self.use_slots, self.slot_iters, self.per_channel = d, pos, slots, slot_iters, per_channel
        self.token = mlp(6 if pos else 4, d, d)
        conv = (lambda: PerChannelSliceConv(d, per_channel)) if per_channel else (lambda: SliceConv(d))
        self.xy = nn.ModuleList([conv() for _ in range(xy_blocks)])
        self.score = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.slice_in = mlp(d + 5, d, d)                 # pooled cells + (log E, x, y, spread, n cells) of the slice
        self.z_pos = mlp(2, d, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.z = nn.TransformerEncoder(layer, z_layers)
        self.fuse = mlp(2 * d + (4 if pos else 0), d, d)
        self.depth = DepthAttention(d)
        self.xy_out = conv()
        if slots:
            self.slot_init = nn.Parameter(torch.randn(2, d) * 0.1)       # two different starts: the symmetry is broken
            self.s_norm_in, self.s_norm_slot, self.s_norm_ff = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
            self.s_k, self.s_v, self.s_q = (nn.Linear(d, d, bias=False) for _ in range(3))
            self.s_gru = nn.GRUCell(d, d)
            self.s_ff = mlp(d, 2 * d, d)
            self.s_scale = nn.Parameter(torch.tensor(1.0))                # temperature of the final assignment
        else:
            self.head = nn.Sequential(nn.LayerNorm(d), mlp(d, d, 1))

    def forward(self, tb, pos, exists):
        h, ctx, sid, x, y, E, cx, cy, _, tw, geo, nbr, conv_args = encode(self, tb, pos)
        B, C = size(tb["B"]), size(tb["C"])
        if self.use_pos:
            b = tb["tok_b"]
            Ee = E.new_zeros(B).index_add_(0, b, E).clamp_min(1e-12)
            ex = E.new_zeros(B).index_add_(0, b, E * x) / Ee
            ey = E.new_zeros(B).index_add_(0, b, E * y) / Ee
            off = torch.stack([x - cx[sid], y - cy[sid], x - ex[b], y - ey[b]], 1).to(h.dtype)
            h = h + self.fuse(torch.cat([h, ctx[sid], off], 1))
        else:
            h = h + self.fuse(torch.cat([h, ctx[sid]], 1))
        h = self.depth(h, (tw, tb["tok_c"], size(tb["n_towers"]), C), geo)
        conv_kw = {} if self.per_channel else {"chan": (tb["tok_c"], tb["geo_c"])}
        h = self.xy_out(h, nbr, geo, *conv_args, **conv_kw)
        if not self.use_slots:
            return self.head(h).squeeze(1)
        return self.slot_logit(h, tb, B)

    def slot_logit(self, h, tb, B):
        """Two-slot attention over the cells of every event; the logit of a cell's share of slot 0."""
        b = tb["tok_b"]
        x = self.s_norm_in(h)
        k, v = self.s_k(x).float(), self.s_v(x).float()
        w_e = torch.log1p(tb["E"].float())[:, None]                     # cell energy in MeV, a fixed transform
        s = self.slot_init[None].expand(B, 2, self.d).float()
        scale = self.d ** -0.5
        for _ in range(self.slot_iters):
            q = self.s_q(self.s_norm_slot(s)).float()
            att = (torch.einsum("nd,nkd->nk", k, q[b]) * scale).softmax(1) * w_e
            den = att.new_zeros(B, 2).index_add_(0, b, att)
            num = v.new_zeros(B, 2, self.d).index_add_(0, b, att[:, :, None] * v[:, None, :])
            upd = num / den.clamp_min(1e-6)[:, :, None]
            s = self.s_gru(upd.reshape(-1, self.d), s.reshape(-1, self.d)).view(B, 2, self.d).float()
            s = s + self.s_ff(self.s_norm_ff(s)).float()
        q = self.s_q(self.s_norm_slot(s)).float()
        logits = torch.einsum("nd,nkd->nk", k, q[b]) * scale
        return (logits[:, 0] - logits[:, 1]) * self.s_scale


class XYClsZReg(nn.Module):
    """One number per shower from that shower's cells alone (perfect segmentation, as the old energy and angle models):
    task "energy" the incident momentum p, task "angle" the polar angle theta. Steps 1-3 as XYClsZNet (cells with
    their tower position, x-y blocks shared or per channel, slice CLS tokens, transformer along z); then attention
    pooling over the slices and fixed physical summaries of the shower (log energy, energy-weighted x, y, depth and
    depth spread, log number of cells, and theta_geo: the angle of the energy centre seen from the interaction point),
    and an MLP head (in fp32):
    - energy: output = log(p / (GeV/c));
    - angle: theta = theta_geo + 0.01 output (a correction in units of 10 mrad; the old angle model also gets geometric
      angle channels).
    No data-derived normalisation."""

    N_EVENT = 7

    def __init__(self, task, d=96, xy_blocks=3, z_layers=4, heads=4, per_channel=None):
        super().__init__()
        if task not in ("energy", "angle"):
            raise ValueError(task)
        self.config = dict(task=task, d=d, xy_blocks=xy_blocks, z_layers=z_layers, heads=heads, per_channel=per_channel)
        self.task, self.d, self.use_pos, self.per_channel = task, d, True, per_channel
        self.token = mlp(6, d, d)
        conv = (lambda: PerChannelSliceConv(d, per_channel)) if per_channel else (lambda: SliceConv(d))
        self.xy = nn.ModuleList([conv() for _ in range(xy_blocks)])
        self.score = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.slice_in = mlp(d + 5, d, d)
        self.z_pos = mlp(2, d, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.z = nn.TransformerEncoder(layer, z_layers)
        self.pool = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.head = nn.Sequential(nn.LayerNorm(d + self.N_EVENT), mlp(d + self.N_EVENT, d, 1))

    def forward(self, tb, pos, exists=None):
        h, ctx, sid, x, y, E, cx, cy, empty, tw, geo, nbr, conv_args = encode(self, tb, pos)
        B, C = size(tb["B"]), size(tb["C"])
        ctx = ctx.view(B, C, self.d)
        att = self.pool(ctx).squeeze(-1).float().masked_fill(empty, -1e30).softmax(1)
        pooled = (att[..., None] * ctx.float()).sum(1)
        b = tb["tok_b"]
        Ee = E.new_zeros(B).index_add_(0, b, E)
        wgt = E / Ee.clamp_min(1e-12)[b]
        ex = E.new_zeros(B).index_add_(0, b, wgt * x)
        ey = E.new_zeros(B).index_add_(0, b, wgt * y)
        z = tb["z"].float()
        zb = E.new_zeros(B).index_add_(0, b, wgt * z)
        zs = E.new_zeros(B).index_add_(0, b, wgt * (z - zb[b]) ** 2).clamp_min(0).sqrt()
        n = E.new_zeros(B).index_add_(0, b, torch.ones_like(E))
        theta_geo = torch.atan2(torch.hypot(ex, ey), (Z_FIRST_MM + zb * N_LAYERS * PITCH_MM) / 1000.0)
        ev = torch.stack([torch.log1p(Ee), ex, ey, zb, zs, theta_geo, torch.log1p(n)], 1)
        with torch.autocast("cuda", enabled=False):
            out = self.head(torch.cat([pooled, ev], 1)).squeeze(1)
        return out if self.task == "energy" else theta_geo + 0.01 * out


@torch.no_grad()
def per_channel_from_shared(shared, cuts):
    """A per-channel model (XYClsZNet as xyclsz4, or XYClsZReg with per_channel) with the output of the shared-filter
    model `shared` on the fixed partition `cuts` (0 = a_0 < ... < a_C = 60). On a fixed partition every channel has one
    depth z_c and width w_c, so the modulation of a SliceConv, (1 + g_c, beta_c) = film(z_c, w_c), is a constant per
    channel and folds into the channel's own filters: W_c = W diag(1 + g_c), b_c = (1 + g_c) b + beta_c. Trained further,
    the channels' filters move apart only where the data pull them."""
    cuts = np.asarray(cuts)
    C = len(cuts) - 1
    dev = next(shared.parameters()).device
    z_c = torch.as_tensor((cuts[:-1] + cuts[1:]) / 2.0 / N_LAYERS, dtype=torch.float32)       # as in train.tokens
    w_c = torch.as_tensor(np.diff(cuts).astype(np.float32)) / N_LAYERS
    geo_c = torch.stack([z_c, w_c], 1).to(dev)
    m = type(shared)(**{**shared.config, "per_channel": C}).to(dev)
    convs = [n for n, mod in shared.named_modules() if isinstance(mod, SliceConv)]
    pre = tuple(n + "." for n in convs)
    res = m.load_state_dict({k: v for k, v in shared.state_dict().items() if not k.startswith(pre)}, strict=False)
    if res.unexpected_keys or any(not k.startswith(pre) for k in res.missing_keys):
        raise ValueError(f"the models differ outside the x-y blocks: {res}")
    for name in convs:
        src, dst = shared.get_submodule(name), m.get_submodule(name)
        g, beta = src.film(geo_c).chunk(2, 1)                                               # (C, d) each
        dst.norm.load_state_dict(src.norm.state_dict())
        dst.lin2.load_state_dict(src.lin2.state_dict())
        dst.w1.copy_(src.lin1.weight.t()[None] * (1 + g)[:, None, :])
        dst.b1.copy_(src.lin1.bias[None] * (1 + g) + beta)
    return m
