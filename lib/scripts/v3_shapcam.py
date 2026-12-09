"""Layer profiles of the v3 x-y networks' Shap-CAM on the test split (signed; as many events as the budget allows).

- seg (XYClsZNet): players are the cells (tokens); target = energy-weighted split decisiveness with the two slots of the
  full event fixed, so the Shapley values are exact and cheap (xy_shapcam.seg_shapcam, the old models' rule). A cell's
  value is spread evenly over its channel's layers.
- energy / angle (XYClsZReg): players are the readout channels (the slices). A channel outside the coalition has every
  cell replaced by the event's mean cell feature behind the x-y blocks (its pooled feature becomes that mean); the
  slices' physical summaries and the event features come from the raw cells and stay. The worth is the network's
  output (log p, theta). With C <= 13 channels all 2^C coalitions are evaluated (exact Shapley values); with 60 layers
  antithetic permutation sampling (lib/common/shapcam.py). A channel's value is spread evenly over its layers.
Per event the per-layer |phi|, positive and negative parts are divided by sum |phi|; the profiles are means over the
events, with the energy profile of the same events, overall and per momentum bin of 10 GeV/c (the shower's momentum; for
pairs the mean of the two). Events whose phi are all zero are left out. Inference in fp32 (bf16 rounding is as large as
the marginals).

    python lib/scripts/v3_shapcam.py --species proton --task energy --readout 60 [--events 100000] [--orders 64]
Output: lib/readout/results/v3/shapcam/<species>_<task>_<readout>.npz
"""

import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import argparse  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import v3_train as v  # noqa: E402
import xy_shapcam as xs  # noqa: E402

from lib.common.shapcam import shapley_permutation_sampling  # noqa: E402
from lib.readout.net3 import SparseFactorisedSegNet  # noqa: E402
from lib.readout.xyclsz import N_LAYERS, PITCH_MM, Z_FIRST_MM  # noqa: E402

OUT = v.RES / "shapcam"


@torch.no_grad()
def slice_parts(net, tb, pos):
    """encode() of XYClsZReg up to the slices: pooled cell features per slice, the fixed parts, the event baseline."""
    tw = tb["tower"]
    B, C = int(tb["B"]), int(tb["C"])
    geo = torch.stack([tb["z"], tb["w"]], 1)
    x = pos[0][tb["tower_ix"][tw], tb["tower_iy"][tw]].float()
    y = pos[1][tb["tower_ix"][tw], tb["tower_iy"][tw]].float()
    h = net.token(torch.stack([tb["E"], tb["dens"], tb["z"], tb["w"], x, y], 1))
    nbr = SparseFactorisedSegNet.neighbours(tb, tw)
    for xy in net.xy:
        h = xy(h, nbr, geo)
    b = tb["tok_b"]
    sid = b * C + tb["tok_c"]
    n_sl = B * C
    s = net.score(h).squeeze(1).float()
    smax = s.new_full((n_sl,), -1e30).scatter_reduce(0, sid, s, reduce="amax", include_self=True)
    w = torch.exp(s - smax[sid])
    wsum = w.new_zeros(n_sl).index_add_(0, sid, w)
    a = w / wsum[sid].clamp_min(1e-30)
    pooled = h.new_zeros((n_sl, net.d)).index_add_(0, sid, a[:, None] * h)
    E = tb["E"].float()
    Es = E.new_zeros(n_sl).index_add_(0, sid, E)
    cx = E.new_zeros(n_sl).index_add_(0, sid, E * x) / Es.clamp_min(1e-12)
    cy = E.new_zeros(n_sl).index_add_(0, sid, E * y) / Es.clamp_min(1e-12)
    r2 = E.new_zeros(n_sl).index_add_(0, sid, E * ((x - cx[sid]) ** 2 + (y - cy[sid]) ** 2)) / Es.clamp_min(1e-12)
    nc = E.new_zeros(n_sl).index_add_(0, sid, torch.ones_like(E))
    phys = torch.stack([torch.log1p(Es), cx, cy, r2.sqrt(), torch.log1p(nc)], 1)
    sgeo = geo.new_zeros((n_sl, 2)).index_copy_(0, sid, geo)
    empty = (nc == 0).view(B, C)
    empty[:, 0] &= ~empty.all(1)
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
    cnt = torch.zeros(B, device=h.device).index_add_(0, b, torch.ones_like(E))
    base = torch.zeros(B, net.d, device=h.device).index_add_(0, b, h) / cnt[:, None]
    return dict(pooled=pooled.view(B, C, net.d), phys=phys.view(B, C, 5), sgeo=sgeo.view(B, C, 2), empty=empty, ev=ev,
                theta_geo=theta_geo, base=base, C=C, Es=Es.view(B, C))


@torch.no_grad()
def worth(net, P, bi, mask):
    """Network output for events bi (K,) with the coalitions mask (K, C): channels outside get the event baseline."""
    pooled = torch.where(mask[..., None], P["pooled"][bi], P["base"][bi][:, None, :])
    cls = net.slice_in(torch.cat([pooled, P["phys"][bi]], 2))
    seq = cls + net.z_pos(P["sgeo"][bi])
    empty = P["empty"][bi]
    ctx = net.z(seq, src_key_padding_mask=empty)
    att = net.pool(ctx).squeeze(-1).float().masked_fill(empty, -1e30).softmax(1)
    pooled2 = (att[..., None] * ctx.float()).sum(1)
    out = net.head(torch.cat([pooled2, P["ev"][bi]], 1)).squeeze(1)
    return out if net.task == "energy" else P["theta_geo"][bi] + 0.01 * out


@torch.no_grad()
def exact_shapley(net, P, chunk=65536):
    """All 2^C coalitions of every event; phi (B, C)."""
    B, C = P["empty"].shape
    n_sub = 1 << C
    subs = torch.arange(n_sub, device="cuda")
    masks = ((subs[:, None] >> torch.arange(C, device="cuda")[None, :]) & 1).bool()          # (2^C, C)
    v_all = torch.empty(B, n_sub, dtype=torch.float64, device="cuda")
    per = max(1, chunk // n_sub)
    for b0 in range(0, B, per):
        bs = torch.arange(b0, min(B, b0 + per), device="cuda")
        bi = bs.repeat_interleave(n_sub)
        m = masks.repeat(len(bs), 1)
        v_all[bs] = worth(net, P, bi, m).double().view(len(bs), n_sub)
    size = masks.sum(1)
    fact = torch.tensor([math.factorial(k) for k in range(C + 1)], dtype=torch.float64, device="cuda")
    phi = torch.zeros(B, C, dtype=torch.float64, device="cuda")
    for c in range(C):
        without = subs[(subs >> c) & 1 == 0]
        wgt = fact[size[without]] * fact[C - size[without] - 1] / fact[C]
        phi[:, c] = ((v_all[:, without | (1 << c)] - v_all[:, without]) * wgt).sum(1)
    return phi, v_all[:, -1], v_all[:, 0]


@torch.no_grad()
def sampled_shapley(net, P, orders, seed):
    B, C = P["empty"].shape
    g = torch.Generator(device="cuda").manual_seed(seed)

    def value_fn(bi, coalition):
        return worth(net, P, bi, coalition)

    phi, f_empty, f_full, _ = shapley_permutation_sampling(value_fn, torch.full((B,), C, device="cuda"), orders, g, chunk_size=16384)
    return phi.double(), f_full, f_empty


def spread(values, cuts):
    """(n, C) channel values -> (n, 60) per layer, value / width in every layer of the channel."""
    width = np.diff(cuts)
    return np.repeat(values / width[None, :], width, axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--species", required=True)
    ap.add_argument("--task", choices=("seg", "energy", "angle"), required=True)
    ap.add_argument("--readout", choices=tuple(v.READOUTS), required=True)
    ap.add_argument("--events", type=int, default=0, help="test events (0: all)")
    ap.add_argument("--orders", type=int, default=64, help="player orders for the 60-layer regression")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--checkpoint", default=None, help="another state dict (tests)")
    ap.add_argument("--tag", default="", help="appended to the output name (tests)")
    a = ap.parse_args()
    t0 = time.time()
    widths = v.READOUTS[a.readout]
    cuts = np.concatenate([[0], np.cumsum(widths)])
    sh = v.Showers(a.species)
    net = v.make_model(a.task, len(widths))
    net.load_state_dict(torch.load(a.checkpoint or v.CK / a.species / f"{a.task}_{a.readout}.pt", map_location="cuda"))
    net.eval()
    rng = np.random.default_rng(a.seed)
    if a.task == "seg":
        tab = pq.read_table(v.PAIRS / f"pairs_{v.PAIR_SET[a.species]}" / "part-00000.parquet").to_pandas()
        pairs = np.stack([sh.index_of(tab.event_a.to_numpy()), sh.index_of(tab.event_b.to_numpy())], 1)
        pb = v.PairBatches(sh, pairs)
        ids = np.flatnonzero(tab.split.to_numpy() == "test")
        pmom = (sh.momentum[pairs[:, 0]] + sh.momentum[pairs[:, 1]]) / 2
    else:
        sb = v.SingleBatches(sh)
        ids = np.flatnonzero(sh.split == 2)
        pmom = sh.momentum
    if a.events and a.events < len(ids):
        ids = np.sort(rng.choice(ids, a.events, replace=False))
    prof = {k: np.zeros(60) for k in ("abs", "pos", "neg", "energy")}
    pbin = {k: np.zeros((8, 60)) for k in ("abs", "pos", "neg", "energy")}
    nbin = np.zeros(8)
    n_done, eff = 0, 0.0
    for s in range(0, len(ids), a.batch):
        sel = torch.as_tensor(ids[s:s + a.batch], device="cuda")
        if a.task == "seg":
            tb = pb.batch(sel, cuts, merge=True)
            phi, _, _ = xs.seg_shapcam(net, tb, pb.pos, pb.exists)
            B, C = len(sel), len(widths)
            key = tb["tok_b"] * C + tb["tok_c"]
            ph = phi.double()
            per = torch.zeros(3, B * C, dtype=torch.float64, device="cuda")
            per[0].index_add_(0, key, ph.abs())
            per[1].index_add_(0, key, ph.clamp(min=0))
            per[2].index_add_(0, key, ph.clamp(max=0))
            per = per.view(3, B, C).cpu().numpy()
            e = torch.zeros(B * C, dtype=torch.float64, device="cuda").index_add_(0, key, tb["E64"]).view(B, C).cpu().numpy()
        else:
            tb = sb.batch(sel, cuts)
            with torch.autocast("cuda", enabled=False):
                P = slice_parts(net, tb, sb.pos)
                if len(widths) <= 13:
                    phi, f_full, f_empty = exact_shapley(net, P)
                else:
                    phi, f_full, f_empty = sampled_shapley(net, P, a.orders, a.seed + s)
                ref = net(tb, sb.pos).double()
            eff = max(eff, float((f_full.double() - ref).abs().max()), float((phi.sum(1) - (f_full.double() - f_empty.double())).abs().max()))
            per = np.stack([phi.abs().cpu().numpy(), phi.clamp(min=0).cpu().numpy(), phi.clamp(max=0).cpu().numpy()])
            e = P["Es"].double().cpu().numpy()
        tot = per[0].sum(1, keepdims=True)
        ok = tot[:, 0] > 0
        mb = np.minimum(np.floor(pmom[ids[s:s + a.batch]][ok] / 10), 7).astype(int)
        for j, k in enumerate(("abs", "pos", "neg")):
            x = spread(per[j][ok] / tot[ok], cuts)
            prof[k] += x.sum(0)
            np.add.at(pbin[k], mb, x)
        et = e.sum(1, keepdims=True)
        x = spread(e[ok] / et[ok], cuts)
        prof["energy"] += x.sum(0)
        np.add.at(pbin["energy"], mb, x)
        np.add.at(nbin, mb, 1)
        n_done += int(ok.sum())
        if (s // a.batch) % 200 == 0:
            v.log(t0, f"{s + len(sel):,} / {len(ids):,} events")
    for k in prof:
        prof[k] /= max(n_done, 1)
        pbin[k] /= np.maximum(nbin, 1)[:, None]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{a.species}_{a.task}_{a.readout}{a.tag}.npz", events=n_done, cuts=cuts, check_dev=eff, bin_events=nbin,
             **prof, **{f"{k}_by_momentum": vv for k, vv in pbin.items()})
    v.log(t0, f"{a.species} {a.task} {a.readout}: {n_done:,} test events; |phi| share in layers 0-19 / 20-39 / 40-59: "
              f"{[round(100 * prof['abs'][i:i + 20].sum(), 1) for i in (0, 20, 40)]}; positive {100 * prof['pos'].sum():.0f} %; "
              f"largest check deviation {eff:.2e}")


if __name__ == "__main__":
    main()
