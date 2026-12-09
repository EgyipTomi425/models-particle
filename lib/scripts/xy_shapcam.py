"""Shap-CAM of the x-y networks (readout/xyclsz.py) on proton showers: the 60-layer models next to the 13-channel ones
(hw#1 readout 3 2 2 2 2 3 3 3 8 8 8 8 8, shared and per-channel x-y filters), for segmentation, momentum and polar angle.

Players are the occupied cells of one event (tokens: tower x channel); a player outside the coalition gets the event's
mean token feature (the baseline), as in lib/models/*/explain.py:
- segmentation (XYClsZNet with two-slot attention): players at the final token features; the target is the
  energy-weighted split decisiveness sum_i w_i |p_i - 1/2| (w_i: token energy / event energy) with the two slots of the
  full event kept fixed. It is then additive over the cells and the Shapley values are exact:
  phi_i = w_i (|p_i - 1/2| - |p_base - 1/2|) (the rule of the old segmentation model, whose particle queries are also
  fixed per event). Positive: the network decides this cell more clearly than an average cell of the event.
- momentum and angle (XYClsZReg): players at the token features after the x-y blocks; the worth of a coalition is the
  network's output behind them (pooling inside the slices, transformer along z, pooling over the slices, head):
  log p, or theta in rad. Monte-Carlo Shapley values over antithetic player orders
  (lib/common/shapcam.shapley_permutation_sampling), checked by sum phi = f(all) - f(none). Positive: pushes the
  estimate up.
The physical summaries the networks also receive (slice and shower energy, energy centres, theta_geo, ...) are computed
from the raw cells and stay fixed, so the maps explain the learned features. The attributions are computed in fp32 (in
bf16 the rounding of the output is as large as one cell's marginal contribution); the predictions in the titles are the
bf16 ones, as the networks were evaluated.

Display: a token's value is spread evenly over the layers of its channel (value / channel width in every layer), so a
13-channel map is drawn on the 60 detector layers as boxes of its channels' widths and its per-layer values are
comparable with the 60-layer model's. Projections onto x-z and y-z (sums over the other lattice axis); every model's
map is scaled by its own largest |value| in the event.

    python lib/scripts/xy_shapcam.py [--examples 3] [--summary 40] [--orders 64] [--summary-orders 32]
Output: lib/readout/results/readout13/pp_k0.2/xy_shapcam/ (PNG figures, summary.json)
"""

import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from arch_pairs import build_stores  # noqa: E402
from arch_single import ShowerStore  # noqa: E402

from lib.common.shapcam import shapley_permutation_sampling  # noqa: E402
from lib.readout.net3 import SparseFactorisedSegNet  # noqa: E402
from lib.readout.xyclsz import ChannelGroups, XYClsZNet, XYClsZReg, encode  # noqa: E402

LIB = Path(__file__).resolve().parents[1]
CK = LIB / "cache" / "arch" / "pp_k0.2"
OUT = LIB / "readout" / "results" / "readout13" / "pp_k0.2" / "xy_shapcam"
HW1 = [3, 2, 2, 2, 2, 3, 3, 3, 8, 8, 8, 8, 8]
CUTS = {"60": np.arange(61), "13": np.concatenate([[0], np.cumsum(HW1)])}
# (column title, readout, per-channel filters, checkpoint per task)
MODELS = [
    ("x-y, 60 layers", "60", False, dict(seg="xyclsz3_only_60layers_seed0_cont4", energy="xyreg_energy_60layers_seed0_cont4",
                                         angle="xyreg_angle_60layers_seed0_cont4")),
    ("x-y, hw#1 13 ch., shared filters", "13", False, dict(seg="xyclsz3_only_hw_best_1_seed0_cont4",
                                                          energy="xyreg_energy_hw_best_1_seed0_cont4",
                                                          angle="xyreg_angle_hw_best_1_seed0_cont4")),
    ("x-y, hw#1 13 ch., per-channel filters", "13", True, dict(seg="xyclsz4_from3_hw_best_1_seed0_cont4",
                                                              energy="xyreg4_energy_hw_best_1_seed0_cont4",
                                                              angle="xyreg4_angle_hw_best_1_seed0_cont4")),
]
# diverging blue <-> red with a neutral grey midpoint (dataviz reference pair); A / B: categorical slots 2 and 3
DIVERGING = LinearSegmentedColormap.from_list("shap", ["#104281", "#3987e5", "#9ec5f4", "#f0efec", "#f4b6b2", "#e34948", "#8f1d1d"])
COLOR_A, COLOR_B = "#eb6834", "#1baf7a"
INK, INK2 = "#0b0b0b", "#52514e"


def log(t0, msg):
    print(f"[{time.time() - t0:7.1f} s] {msg}", flush=True)


def load(task, readout, per_channel, name):
    C = len(CUTS[readout]) - 1
    if task == "seg":
        net = XYClsZNet(d=96, z_layers=4, pos=True, slots=True, per_channel=C if per_channel else None)
    else:
        net = XYClsZReg(task, per_channel=C if per_channel else None)
    net.load_state_dict(torch.load(CK / f"{name}.pt", map_location="cuda"))
    return net.cuda().eval()


# ------------------------------------------------------------------------------------------------------ segmentation
@torch.no_grad()
def seg_final_tokens(net, tb, pos):
    """XYClsZNet.forward up to the input of the slot attention."""
    h, ctx, sid, x, y, E, cx, cy, _, tw, geo, nbr, conv_args = encode(net, tb, pos)
    B = int(tb["B"])
    b = tb["tok_b"]
    Ee = E.new_zeros(B).index_add_(0, b, E).clamp_min(1e-12)
    ex = E.new_zeros(B).index_add_(0, b, E * x) / Ee
    ey = E.new_zeros(B).index_add_(0, b, E * y) / Ee
    off = torch.stack([x - cx[sid], y - cy[sid], x - ex[b], y - ey[b]], 1).to(h.dtype)
    h = h + net.fuse(torch.cat([h, ctx[sid], off], 1))
    h = net.depth(h, (tw, tb["tok_c"], int(tb["n_towers"]), int(tb["C"])), geo)
    return net.xy_out(h, nbr, geo, *conv_args)


@torch.no_grad()
def seg_shapcam(net, tb, pos, ex):
    """Exact Shapley values of the energy-weighted split decisiveness, slots fixed (see the module docstring)."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ref_bf16 = net(tb, pos, ex).float()
    ref = net(tb, pos, ex).float()
    with torch.autocast("cuda", enabled=False):   # attributions in fp32
        h = seg_final_tokens(net, tb, pos)
        B, b = int(tb["B"]), tb["tok_b"]
        xk = net.s_norm_in(h)
        k = net.s_k(xk).float()
        v = net.s_v(xk).float()
        w_e = torch.log1p(tb["E"].float())[:, None]
        s = net.slot_init[None].expand(B, 2, net.d).float()
        scale = net.d ** -0.5
        for _ in range(net.slot_iters):
            q = net.s_q(net.s_norm_slot(s)).float()
            att = (torch.einsum("nd,nkd->nk", k, q[b]) * scale).softmax(1) * w_e
            den = att.new_zeros(B, 2).index_add_(0, b, att)
            num = v.new_zeros(B, 2, net.d).index_add_(0, b, att[:, :, None] * v[:, None, :])
            upd = num / den.clamp_min(1e-6)[:, :, None]
            s = net.s_gru(upd.reshape(-1, net.d), s.reshape(-1, net.d)).view(B, 2, net.d).float()
            s = s + net.s_ff(net.s_norm_ff(s)).float()
        q = net.s_q(net.s_norm_slot(s)).float()
        dq = (q[:, 0] - q[:, 1]) * scale * net.s_scale.float()                                    # (B, d)
        logit = (k * dq[b]).sum(1)
        cnt = torch.zeros(B, device=h.device).index_add_(0, b, torch.ones_like(b, dtype=torch.float32))
        h_base = torch.zeros(B, h.shape[1], device=h.device).index_add_(0, b, h.float()) / cnt[:, None]
        k_base = net.s_k(net.s_norm_in(h_base.to(h.dtype))).float()
        logit_base = (k_base * dq).sum(1)
    dev = float((logit - ref).abs().max())
    w = tb["E64"] / tb["E_tot"][b]
    s_tok = (torch.sigmoid(logit.double()) - 0.5).abs()
    s_base = (torch.sigmoid(logit_base.double()) - 0.5).abs()
    phi = w * (s_tok - s_base[b])
    return phi, torch.sigmoid(ref_bf16.double()), dict(forward_dev=dev)


# -------------------------------------------------------------------------------------------------------- regression
@torch.no_grad()
def reg_parts(net, tb, pos):
    """Token features after the x-y blocks and the fixed parts of XYClsZReg.forward (one event in tb)."""
    tw = tb["tower"]
    B, C = int(tb["B"]), int(tb["C"])
    assert B == 1
    geo = torch.stack([tb["z"], tb["w"]], 1)
    x = pos[0][tb["tower_ix"][tw], tb["tower_iy"][tw]].float()
    y = pos[1][tb["tower_ix"][tw], tb["tower_iy"][tw]].float()
    h = net.token(torch.stack([tb["E"], tb["dens"], tb["z"], tb["w"], x, y], 1))
    nbr = SparseFactorisedSegNet.neighbours(tb, tw)
    conv_args = (ChannelGroups(tb["tok_c"], C),) if net.per_channel else ()
    for xy in net.xy:
        h = xy(h, nbr, geo, *conv_args)
    sid = tb["tok_c"]                                   # one event: slice = channel
    E = tb["E"].float()
    Es = E.new_zeros(C).index_add_(0, sid, E)
    cx = E.new_zeros(C).index_add_(0, sid, E * x) / Es.clamp_min(1e-12)
    cy = E.new_zeros(C).index_add_(0, sid, E * y) / Es.clamp_min(1e-12)
    r2 = E.new_zeros(C).index_add_(0, sid, E * ((x - cx[sid]) ** 2 + (y - cy[sid]) ** 2)) / Es.clamp_min(1e-12)
    nc = E.new_zeros(C).index_add_(0, sid, torch.ones_like(E))
    phys = torch.stack([torch.log1p(Es), cx, cy, r2.sqrt(), torch.log1p(nc)], 1)
    sgeo = geo.new_zeros((C, 2)).index_copy_(0, sid, geo)
    empty = nc == 0
    empty[0] &= ~empty.all()
    wgt = E / E.sum().clamp_min(1e-12)
    ex, ey = (wgt * x).sum(), (wgt * y).sum()
    z = tb["z"].float()
    zb = (wgt * z).sum()
    zs = (wgt * (z - zb) ** 2).sum().clamp_min(0).sqrt()
    from lib.readout.xyclsz import N_LAYERS, PITCH_MM, Z_FIRST_MM
    theta_geo = torch.atan2(torch.hypot(ex, ey), (Z_FIRST_MM + zb * N_LAYERS * PITCH_MM) / 1000.0)
    ev = torch.stack([torch.log1p(E.sum()), ex, ey, zb, zs, theta_geo, torch.log1p(torch.tensor(float(len(E)), device=E.device))])
    return h, dict(sid=sid, C=C, phys=phys, sgeo=sgeo, empty=empty, ev=ev, theta_geo=theta_geo)


@torch.no_grad()
def reg_head(net, hK, fx):
    """Output of XYClsZReg behind the x-y blocks for K versions (K, n, d) of one event's token features."""
    K, n, d = hK.shape
    C, sid = fx["C"], fx["sid"]
    sidK = sid[None].expand(K, n)
    s = net.score(hK).squeeze(-1).float()
    smax = s.new_full((K, C), -1e30).scatter_reduce(1, sidK, s, reduce="amax", include_self=True)
    w = torch.exp(s - smax.gather(1, sidK))
    wsum = w.new_zeros(K, C).scatter_add_(1, sidK, w)
    a = (w / wsum.gather(1, sidK).clamp_min(1e-30)).to(hK.dtype)
    pooled = hK.new_zeros((K, C, d)).scatter_add_(1, sidK[..., None].expand(K, n, d), a[..., None] * hK)
    cls = net.slice_in(torch.cat([pooled, fx["phys"].to(hK.dtype)[None].expand(K, C, 5)], 2))
    seq = cls + net.z_pos(fx["sgeo"])[None]
    empty = fx["empty"][None].expand(K, C)
    ctx = net.z(seq, src_key_padding_mask=empty)
    att = net.pool(ctx).squeeze(-1).float().masked_fill(empty, -1e30).softmax(1)
    pooled2 = (att[..., None] * ctx.float()).sum(1)
    with torch.autocast("cuda", enabled=False):
        out = net.head(torch.cat([pooled2, fx["ev"][None].expand(K, 7)], 1)).squeeze(1)
    return out if net.task == "energy" else fx["theta_geo"] + 0.01 * out


@torch.no_grad()
def reg_shapcam(net, tb, pos, orders, seed):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ref_bf16 = net(tb, pos).float()
    ref = net(tb, pos).float()
    with torch.autocast("cuda", enabled=False):   # attributions in fp32
        h, fx = reg_parts(net, tb, pos)
        base = h.float().mean(0).to(h.dtype)
        n = h.shape[0]

        def value_fn(b_idx, coalition):
            out = []
            for s0 in range(0, len(b_idx), 512):
                c = coalition[s0:s0 + 512]
                out.append(reg_head(net, torch.where(c[..., None], h[None], base[None, None]), fx).float())
            return torch.cat(out)

        grand = value_fn(torch.zeros(1, dtype=torch.long, device="cuda"), torch.ones(1, n, dtype=torch.bool, device="cuda"))
        g = torch.Generator(device="cuda").manual_seed(seed)
        phi, f_empty, f_full, rel_err = shapley_permutation_sampling(value_fn, torch.tensor([n], device="cuda"), orders, g,
                                                                     chunk_size=8192)
    return phi[0], dict(forward_dev=float((grand - ref).abs().max()), f_full=float(f_full[0]), f_empty=float(f_empty[0]),
                        efficiency_dev=float((phi.sum() - (f_full - f_empty)).abs().max()), mc_rel_err=float(rel_err[0]),
                        output=float(ref_bf16[0]), output_fp32=float(ref[0]))


# ------------------------------------------------------------------------------------------------------------ display
def layer_grids(tb, phi, cuts, sel_b=0):
    """(ix, layer) and (iy, layer) sums of the token values spread over their channels' layers, for event sel_b."""
    m = (tb["tok_b"] == sel_b).cpu().numpy()
    tw = tb["tower"].cpu().numpy()[m]
    ix = tb["tower_ix"].cpu().numpy()[tw]
    iy = tb["tower_iy"].cpu().numpy()[tw]
    c = tb["tok_c"].cpu().numpy()[m]
    v = phi.detach().double().cpu().numpy()[m]
    gx, gy = np.zeros((128, 60)), np.zeros((128, 60))
    width = np.diff(cuts)
    for cc in range(len(width)):
        s = c == cc
        if not s.any():
            continue
        dens = v[s] / width[cc]
        for L in range(cuts[cc], cuts[cc + 1]):
            np.add.at(gx[:, L], ix[s], dens)
            np.add.at(gy[:, L], iy[s], dens)
    return gx, gy


def energy_grids(rows):
    """(ix, layer), (iy, layer) energy sums of A and B from the cell rows (ix, iy, k, ea, eb)."""
    out = {}
    for lab, e in (("A", rows["ea"]), ("B", rows["eb"])):
        gx, gy = np.zeros((128, 60)), np.zeros((128, 60))
        np.add.at(gx, (rows["ix"], rows["k"]), e)
        np.add.at(gy, (rows["iy"], rows["k"]), e)
        out[lab] = (gx, gy)
    return out


def crop(*grids, pad=2, keep=0.995):
    """Tower range holding `keep` of the energy of the given (tower, layer) grids, widened by `pad`."""
    e = np.zeros(128)
    for g in grids:
        e += np.abs(g).sum(1)
    c = np.cumsum(e) / max(e.sum(), 1e-30)
    lo = int(np.searchsorted(c, (1 - keep) / 2))
    hi = int(np.searchsorted(c, 1 - (1 - keep) / 2))
    return max(lo - pad, 0), min(hi + pad + 1, 128)


def draw_event(ax, eg, proj, lo, hi, pair):
    """Energy per (tower, layer): A and B in their categorical colours with opacity by log energy."""
    for lab, col in (("A", COLOR_A), ("B", COLOR_B)) if pair else (("A", "#52514e"),):
        g = eg[lab][proj][lo:hi]
        if g.max() <= 0:
            continue
        ln = np.where(g > 0, np.log10(np.maximum(g, 1e-12)), np.nan)
        vmin, vmax = np.nanpercentile(ln, 5), np.nanmax(ln)
        alpha = np.clip((ln - vmin) / max(vmax - vmin, 1e-9), 0.08, 1.0)
        rgba = np.zeros(g.shape + (4,))
        rgba[..., :3] = matplotlib.colors.to_rgb(col)
        rgba[..., 3] = np.where(g > 0, alpha, 0.0)
        ax.imshow(rgba, origin="lower", aspect="auto", extent=(-0.5, 59.5, lo - 0.5, hi - 0.5), interpolation="nearest")


def style(ax, title=None, cuts=None):
    ax.set_facecolor("#fcfcfb")
    for sp in ax.spines.values():
        sp.set_color("#c3c2b7")
    ax.tick_params(colors=INK2, labelsize=7)
    if cuts is not None:
        for c in cuts[1:-1]:
            ax.axvline(c - 0.5, color="#c3c2b7", lw=0.5, zorder=3)
    if title:
        ax.set_title(title, fontsize=8, color=INK, loc="left")


def figure_example(path, task, ev_title, eg, maps, pair):
    """2 rows (x-z, y-z) x (event + one column per model)."""
    ncol = 1 + len(maps)
    fig, axes = plt.subplots(2, ncol, figsize=(3.2 * ncol, 5.4), sharex=True, constrained_layout=True)
    allg = [eg["A"][0], eg["A"][1]] + ([eg["B"][0], eg["B"][1]] if pair else [])
    lo_x, hi_x = crop(*[g for i, g in enumerate(allg) if i % 2 == 0])
    lo_y, hi_y = crop(*[g for i, g in enumerate(allg) if i % 2 == 1])
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-1.0, vmax=1.0)
    for r, (proj, lo, hi, lab) in enumerate(((0, lo_x, hi_x, "tower ix"), (1, lo_y, hi_y, "tower iy"))):
        ax = axes[r, 0]
        draw_event(ax, eg, proj, lo, hi, pair)
        style(ax, ev_title if r == 0 else None)
        ax.set_ylabel(lab, fontsize=8, color=INK2)
        for j, mp in enumerate(maps):
            ax = axes[r, 1 + j]
            g = mp["grids"][proj][lo:hi]
            im = ax.imshow(g / mp["scale"], origin="lower", aspect="auto", cmap=DIVERGING, norm=norm,
                           extent=(-0.5, 59.5, lo - 0.5, hi - 0.5), interpolation="nearest")
            style(ax, mp["title"] if r == 0 else None, mp["cuts"] if mp["cuts"] is not None and len(mp["cuts"]) < 61 else None)
        for ax in axes[r]:
            ax.set_ylim(lo - 0.5, hi - 0.5)
    for ax in axes[1]:
        ax.set_xlabel("layer (z)", fontsize=8, color=INK2)
    cb = fig.colorbar(im, ax=axes[:, 1:], shrink=0.8, pad=0.01)
    cb.set_label("Shap-CAM, scaled to each model's largest |value|", fontsize=7, color=INK2)
    cb.ax.tick_params(labelsize=7, colors=INK2)
    if pair:
        handles = [matplotlib.patches.Patch(color=COLOR_A, label="shower A"), matplotlib.patches.Patch(color=COLOR_B, label="shower B")]
        axes[1, 0].legend(handles=handles, fontsize=7, loc="lower right", frameon=False)
    fig.savefig(path, dpi=130, facecolor="#fcfcfb")
    plt.close(fig)


def figure_profiles(path, title, prof, energy_prof):
    """Mean share of sum |phi| per layer (each event's profile normalised to 1; |phi| per cell), one line per model."""
    fig, ax = plt.subplots(figsize=(7.2, 3.0), constrained_layout=True)
    cols = ["#2a78d6", "#eb6834", "#1baf7a"]
    L = np.arange(60)
    ax.plot(L, energy_prof * 100, color="#a3a29b", lw=1.5, ls="--", label="energy share")
    for (lab, p), col in zip(prof.items(), cols):
        ax.step(L, p * 100, where="mid", color=col, lw=2, label=lab)
    for c in CUTS["13"][1:-1]:
        ax.axvline(c - 0.5, color="#e1e0da", lw=0.6, zorder=0)
    style(ax, title)
    ax.set_xlabel("layer (z); thin lines: hw#1 channel boundaries", fontsize=8, color=INK2)
    ax.set_ylabel("share per layer (%)", fontsize=8, color=INK2)
    ax.grid(axis="y", color="#ecebe6", lw=0.6)
    ax.legend(fontsize=7, frameon=False)
    fig.savefig(path, dpi=130, facecolor="#fcfcfb")
    plt.close(fig)


def token_profiles(tb, phi, cuts):
    """Per layer: sum |phi|, sum of the positive and of the negative values over the event's tokens (cells), a token's
    value spread evenly over its channel's layers; all three divided by the event's total sum |phi| (no projection, so
    values of opposite sign never cancel)."""
    c = tb["tok_c"].cpu().numpy()
    v = phi.detach().double().cpu().numpy()
    width = np.diff(cuts)
    out = np.zeros((3, 60))
    for cc in range(len(width)):
        sel = c == cc
        if not sel.any():
            continue
        vv = v[sel]
        out[:, cuts[cc]:cuts[cc + 1]] += (np.array([np.abs(vv).sum(), vv.clip(min=0).sum(), vv.clip(max=0).sum()]) / width[cc])[:, None]
    return out / max(out[0].sum(), 1e-30)


def figure_signed(path, title, prof):
    """Per model: the positive (up) and negative (down) share of sum |phi| per layer, one panel each, one y scale."""
    fig, axes = plt.subplots(1, len(prof), figsize=(3.4 * len(prof), 2.9), sharey=True, constrained_layout=True)
    L = np.arange(60)
    top = max(max(p[1].max(), -p[2].min()) for p in prof.values()) * 105
    for ax, (lab, p) in zip(np.atleast_1d(axes), prof.items()):
        ax.fill_between(L, 0, p[1] * 100, step="mid", color="#e34948", alpha=0.85, lw=0, label="positive")
        ax.fill_between(L, 0, p[2] * 100, step="mid", color="#3987e5", alpha=0.85, lw=0, label="negative")
        ax.axhline(0, color="#52514e", lw=0.6)
        for c in CUTS["13"][1:-1]:
            ax.axvline(c - 0.5, color="#e1e0da", lw=0.6, zorder=0)
        style(ax, f"{lab}\npositive {p[1].sum() * 100:.0f} %, negative {-p[2].sum() * 100:.0f} % of sum |phi|")
        ax.set_ylim(-top, top)
        ax.set_xlabel("layer (z)", fontsize=8, color=INK2)
        ax.grid(axis="y", color="#ecebe6", lw=0.6)
    np.atleast_1d(axes)[0].set_ylabel("share per layer (%)", fontsize=8, color=INK2)
    np.atleast_1d(axes)[0].legend(fontsize=7, frameon=False, loc="upper right")
    fig.suptitle(title, fontsize=9, color=INK, x=0.01, ha="left")
    fig.savefig(path, dpi=130, facecolor="#fcfcfb")
    plt.close(fig)


# --------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--examples", type=int, default=3)
    ap.add_argument("--summary", type=int, default=40, help="events per task for the profiles and numbers")
    ap.add_argument("--orders", type=int, default=64, help="player orders for the example events (regression)")
    ap.add_argument("--summary-orders", type=int, default=32)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    # ---- segmentation: test pairs (the locked test split of pp_k0.2, as in the final table)
    _, store, va_p, _ = build_stores("pp_k0.2", "0.2", None, train=False, split="test")
    va_p = va_p.reset_index(drop=True)
    rng = np.random.default_rng(a.seed)
    mid = (va_p.momentum_a.between(8, 45)) & (va_p.momentum_b.between(8, 45))
    ex_ids = [int(rng.choice(np.flatnonzero(mid & (va_p.overlap == k)))) for k in (20, 30, 40)][:a.examples]
    sum_ids = rng.choice(len(va_p), a.summary, replace=False)
    log(t0, f"segmentation: {len(va_p):,} test pairs; examples {ex_ids}")
    nets = [(t, ro, pc, load("seg", ro, pc, ck["seg"])) for t, ro, pc, ck in MODELS]
    seg = dict(models={}, examples=[])
    profs = {t: [] for t, *_ in MODELS}
    e_prof = []
    for which, ids in (("example", ex_ids), ("summary", list(map(int, sum_ids)))):
        for i in ids:
            row = va_p.iloc[i]
            maps, info = [], dict(pair=int(row.pair), p_A=float(row.momentum_a), p_B=float(row.momentum_b), overlap=int(row.overlap))
            eg = None
            for title, ro, pc, net in nets:
                tb = store.batch(torch.tensor([i], device="cuda"), CUTS[ro], merge=True)
                phi, p, chk = seg_shapcam(net, tb, store.pos.float(), store.exists)
                if eg is None:
                    rows = cell_rows(store, i)
                    eg = energy_grids(rows)
                    e_prof.append(eg["A"][0].sum(0) + eg["B"][0].sum(0))
                # per-event MAE_w60 with the orientation chosen per event (train.event_metrics)
                cell_f, cell_e, ct = tb["cell_f"].double(), tb["cell_e"].double(), tb["cell_tok"]
                wc = cell_e / cell_e.sum()
                mae = min(float((wc * (p[ct] - cell_f).abs()).sum()), float((wc * ((1 - p[ct]) - cell_f).abs()).sum()))
                grids = layer_grids(tb, phi, CUTS[ro])
                profs[title].append(token_profiles(tb, phi, CUTS[ro]))
                pos_share = float(phi.clamp_min(0).sum() / phi.abs().sum().clamp_min(1e-30))
                info[title] = dict(mae_w60=mae, sum_phi=float(phi.sum()), positive_share=pos_share, forward_dev=chk["forward_dev"])
                maps.append(dict(title=f"{title}\nMAE_w60 {mae:.3f}", grids=grids, scale=max(np.abs(grids[0]).max(), np.abs(grids[1]).max(), 1e-30),
                                 cuts=CUTS[ro]))
            if which == "example":
                k = len(seg["examples"])
                figure_example(OUT / f"seg_example_{k}.png", "seg",
                               f"p–p pair, J class {info['overlap']} %\np_A {info['p_A']:.1f}, p_B {info['p_B']:.1f} GeV/c", eg, maps, True)
                seg["examples"].append(info)
        log(t0, f"segmentation {which}: done")
    e_p = np.mean([e / e.sum() for e in e_prof[len(ex_ids):]], 0)
    mean_p = {t: np.mean(v[len(ex_ids):], 0) for t, v in profs.items()}
    figure_profiles(OUT / "seg_profiles.png", f"Segmentation: where the Shap-CAM weight lies along z ({a.summary} test pairs)",
                    {t: m[0] for t, m in mean_p.items()}, e_p)
    figure_signed(OUT / "seg_profiles_signed.png", f"Segmentation: positive and negative Shap-CAM per layer ({a.summary} test pairs)", mean_p)
    seg["profiles"] = {t: dict(abs=m[0].tolist(), pos=m[1].tolist(), neg=m[2].tolist()) for t, m in mean_p.items()}
    seg["energy_profile"] = e_p.tolist()
    summary["segmentation"] = seg
    del nets
    # ---- momentum and angle: single test protons
    p = pd.read_csv(LIB / "cache" / "pairgen_out" / "pp_k0.2" / "pairs.csv")
    tp = p[p.split == "test"]
    showers = np.unique(np.concatenate([tp.index_a, tp.index_b]))
    sstore = ShowerStore("0.2", showers)
    mom = sstore.momentum[showers]
    ex_sh = [int(rng.choice(showers[(mom > lo) & (mom < hi)])) for lo, hi in ((4, 6), (19, 21), (59, 61))][:a.examples]
    sum_sh = rng.choice(showers, a.summary, replace=False)
    for task in ("energy", "angle"):
        nets = [(t, ro, pc, load(task, ro, pc, ck[task])) for t, ro, pc, ck in MODELS]
        res = dict(examples=[])
        profs = {t: [] for t, *_ in MODELS}
        e_prof = []
        checks = {t: [] for t, *_ in MODELS}
        for which, ids, orders in (("example", ex_sh, a.orders), ("summary", list(map(int, sum_sh)), a.summary_orders)):
            for s_idx in ids:
                loc = torch.tensor([int(sstore.local[s_idx])], device="cuda")
                truth_p, truth_t = float(sstore.momentum[s_idx]), float(sstore.theta[s_idx])
                info = dict(shower=int(s_idx), p=truth_p, theta_mrad=truth_t * 1e3)
                maps, eg = [], None
                for title, ro, pc, net in nets:
                    tb = sstore.batch(loc, CUTS[ro])
                    phi, chk = reg_shapcam(net, tb, sstore.pos, orders, a.seed + int(s_idx) % 1000)
                    if eg is None:
                        rows = shower_rows(sstore, int(sstore.local[s_idx]))
                        eg = energy_grids(rows)
                        e_prof.append(eg["A"][0].sum(0))
                    grids = layer_grids(tb, phi, CUTS[ro])
                    profs[title].append(token_profiles(tb, phi, CUTS[ro]))
                    checks[title].append(chk)
                    out = chk["output"]
                    if task == "energy":
                        est = f"p̂ {np.exp(out):.2f} GeV/c ({(np.exp(out) / truth_p - 1) * 100:+.1f} %)"
                    else:
                        est = f"θ̂ − θ {(out - truth_t) * 1e3:+.2f} mrad"
                    pos_share = float(phi.clamp_min(0).sum() / phi.abs().sum().clamp_min(1e-30))
                    info[title] = dict(sum_phi=float(phi.sum()), positive_share=pos_share, **chk)
                    maps.append(dict(title=f"{title}\n{est}", grids=grids,
                                     scale=max(np.abs(grids[0]).max(), np.abs(grids[1]).max(), 1e-30), cuts=CUTS[ro]))
                if which == "example" or len(profs[MODELS[0][0]]) % 10 == 0:
                    log(t0, f"{task} {which}: shower {s_idx} done ({len(profs[MODELS[0][0]])} so far)")
                if which == "example":
                    k = len(res["examples"])
                    lab = "momentum" if task == "energy" else "polar angle"
                    figure_example(OUT / f"{task}_example_{k}.png", task,
                                   f"single proton ({lab})\np {truth_p:.1f} GeV/c, θ {truth_t * 1e3:.0f} mrad", eg, maps, False)
                    res["examples"].append(info)
            log(t0, f"{task} {which}: done")
        e_p = np.mean([e / e.sum() for e in e_prof[len(ex_sh):]], 0)
        name = "Momentum" if task == "energy" else "Polar angle"
        mean_p = {t: np.mean(v[len(ex_sh):], 0) for t, v in profs.items()}
        figure_profiles(OUT / f"{task}_profiles.png", f"{name}: where the Shap-CAM weight lies along z ({a.summary} test protons)",
                        {t: m[0] for t, m in mean_p.items()}, e_p)
        figure_signed(OUT / f"{task}_profiles_signed.png", f"{name}: positive and negative Shap-CAM per layer ({a.summary} test protons)",
                      mean_p)
        res["profiles"] = {t: dict(abs=m[0].tolist(), pos=m[1].tolist(), neg=m[2].tolist()) for t, m in mean_p.items()}
        res["energy_profile"] = e_p.tolist()
        res["checks"] = {t: dict(max_efficiency_dev=max(c["efficiency_dev"] for c in v), max_forward_dev=max(c["forward_dev"] for c in v),
                                 median_mc_rel_err=float(np.median([c["mc_rel_err"] for c in v[len(ex_sh):]])))
                         for t, v in checks.items()}
        summary[task] = res
        del nets
    (OUT / "profiles.json").write_text(json.dumps({k: dict(profiles=v["profiles"], energy_profile=v["energy_profile"]) for k, v in summary.items()}))
    if a.examples:
        (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    log(t0, f"written to {OUT}")


def cell_rows(store, i):
    """The merged cells (ix, iy, k, ea, eb) of pair i of a PairStore, as store.batch(..., merge=True) builds them."""
    from lib.readout.train import gather_rows
    p = store.pairs[torch.tensor([i], device=store.dev)]
    ba, ia = gather_rows(store.ptr, p[:, 0])
    bb, ib = gather_rows(store.ptr, p[:, 1])
    idx = torch.cat([ia, ib])
    ea = torch.cat([store.e[ia], torch.zeros_like(store.e[ib])]).double()
    eb = torch.cat([torch.zeros_like(store.e[ia]), store.e[ib]]).double()
    ix, iy, k = store.ix[idx].long(), store.iy[idx].long(), store.k[idx].long()
    return dict(ix=ix.cpu().numpy(), iy=iy.cpu().numpy(), k=k.cpu().numpy(), ea=ea.cpu().numpy(), eb=eb.cpu().numpy())


def shower_rows(sstore, local):
    a, b = int(sstore.ptr[local]), int(sstore.ptr[local + 1])
    e = sstore.e[a:b].double().cpu().numpy()
    return dict(ix=sstore.ix[a:b].long().cpu().numpy(), iy=sstore.iy[a:b].long().cpu().numpy(), k=sstore.k[a:b].long().cpu().numpy(),
                ea=e, eb=np.zeros_like(e))


if __name__ == "__main__":
    main()
