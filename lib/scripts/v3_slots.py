"""The two-slot competition of the v3 segmentation network, shown on test pairs.

XYClsZNet ends with slot attention: in every iteration each cell's attention is split between the two slots by a
softmax (they compete for the cell), the slots are updated from the cells they won, and after the last iteration a
cell's share of slot 0 is the network's answer. For each example pair the figure shows, in the x-z projection
(energy-weighted mean per tower column and layer): the true A share, the slot-0 share of the attention after iterations
1, 2 and 3, and the final answer; rows are the readouts. Slot 0 / slot 1 is oriented per event to A / B by the final
answer. The 13- and 7-channel maps are drawn on the 60 layers, a channel's value in each of its layers.

    python lib/scripts/v3_slots.py --species proton [--examples 3] [--stats 512]
Output: lib/readout/results/v3/figures/slots_<species>_<k>.png; with --stats N also slots_stats_<species>.md: on N random
test pairs per iteration (60 layers) the share of the energy in cells with a slot-0 share between 0.05 and 0.95, and the
quantiles of the event energy given to slot 0.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_train as v  # noqa: E402
import xy_shapcam as xs  # noqa: E402

OUT = v.RES / "figures"
CMAP = LinearSegmentedColormap.from_list("ba", ["#2a78d6", "#9cc1ee", "#f0efec", "#f6b99f", "#eb6834"])   # B .. A (as v3_seg_examples.py)


@torch.no_grad()
def slot_shares(net, tb, pos, ex):
    """Per token: the slot-0 share of the attention after each iteration, and the final slot-0 probability."""
    with torch.autocast("cuda", enabled=False):
        h = xs.seg_final_tokens(net, tb, pos)
        B, b = int(tb["B"]), tb["tok_b"]
        xk = net.s_norm_in(h)
        k, vv = net.s_k(xk).float(), net.s_v(xk).float()
        w_e = torch.log1p(tb["E"].float())[:, None]
        s = net.slot_init[None].expand(B, 2, net.d).float()
        scale = net.d ** -0.5
        shares = []
        for _ in range(net.slot_iters):
            q = net.s_q(net.s_norm_slot(s)).float()
            soft = (torch.einsum("nd,nkd->nk", k, q[b]) * scale).softmax(1)
            shares.append(soft[:, 0])
            att = soft * w_e
            den = att.new_zeros(B, 2).index_add_(0, b, att)
            num = vv.new_zeros(B, 2, net.d).index_add_(0, b, att[:, :, None] * vv[:, None, :])
            upd = num / den.clamp_min(1e-6)[:, :, None]
            s = net.s_gru(upd.reshape(-1, net.d), s.reshape(-1, net.d)).view(B, 2, net.d).float()
            s = s + net.s_ff(net.s_norm_ff(s)).float()
        q = net.s_q(net.s_norm_slot(s)).float()
        logits = torch.einsum("nd,nkd->nk", k, q[b]) * scale
        p = torch.sigmoid((logits[:, 0] - logits[:, 1]) * net.s_scale.float())
    return [x.cpu().numpy() for x in shares], p.cpu().numpy()


def project(tb, values, cuts):
    """(ix, layer) energy-weighted mean of a per-token value, a channel's value in each of its layers."""
    tw = tb["tower"].cpu().numpy()
    ix = tb["tower_ix"].cpu().numpy()[tw]
    c = tb["tok_c"].cpu().numpy()
    e = tb["E64"].cpu().numpy()
    num, den = np.zeros((128, 60)), np.zeros((128, 60))
    width = np.diff(cuts)
    for cc in range(len(width)):
        m = c == cc
        for L in range(cuts[cc], cuts[cc + 1]):
            np.add.at(num[:, L], ix[m], e[m] * values[m] / width[cc])
            np.add.at(den[:, L], ix[m], e[m] / width[cc])
    return np.where(den > 0, num / np.maximum(den, 1e-30), np.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--species", default="proton")
    ap.add_argument("--examples", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--stats", type=int, default=0, help="also the per-iteration statistics on this many random test pairs")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    sh = v.Showers(a.species)
    tab = pq.read_table(v.PAIRS / f"pairs_{v.PAIR_SET[a.species]}" / "part-00000.parquet").to_pandas()
    pairs = np.stack([sh.index_of(tab.event_a.to_numpy()), sh.index_of(tab.event_b.to_numpy())], 1)
    pb = v.PairBatches(sh, pairs)
    rng = np.random.default_rng(a.seed)
    test = tab.split.to_numpy() == "test"
    mid = (tab.bin_a.between(8, 44) & tab.bin_b.between(8, 44)).to_numpy()
    ex = [int(rng.choice(np.flatnonzero(test & mid & (tab.overlap.to_numpy() == k)))) for k in (20, 30, 40)][:a.examples]
    nets = []
    for ro in v.READOUTS:
        ck = v.CK / a.species / f"seg_{ro}.pt"
        if ck.exists():
            net = v.make_model("seg", len(v.READOUTS[ro]))
            net.load_state_dict(torch.load(ck, map_location="cuda"))
            nets.append((ro, net.eval()))
    if a.stats:
        net60 = dict(nets).get("60")
        pick = np.sort(rng.choice(np.flatnonzero(test), a.stats, replace=False))
        mid_frac, slot0 = [[] for _ in range(net60.slot_iters)], [[] for _ in range(net60.slot_iters)]
        for s0 in range(0, len(pick), 64):
            tb = pb.batch(torch.as_tensor(pick[s0:s0 + 64], device="cuda"), np.arange(61), merge=True)
            shares, _ = slot_shares(net60, tb, pb.pos, pb.exists)
            E, b = tb["E64"].cpu().numpy(), tb["tok_b"].cpu().numpy()
            for it, shr in enumerate(shares):
                Eb = np.bincount(b, E)
                mid_frac[it].append(np.bincount(b, E * ((shr > 0.05) & (shr < 0.95))) / Eb)
                slot0[it].append(np.bincount(b, E * shr) / Eb)
        lines = [f"\n**Slot attention per iteration, 60-layer segmentation network, {a.species}, {a.stats} random test pairs**\n",
                 "| iteration | energy share in cells with a slot-0 share of 0.05–0.95 (mean) | event energy given to slot 0: 5 / 50 / 95 % |",
                 "|---|---|---|"]
        for it in range(net60.slot_iters):
            m_, q = np.concatenate(mid_frac[it]), np.quantile(np.concatenate(slot0[it]), [0.05, 0.5, 0.95])
            lines.append(f"| {it + 1} | {100 * m_.mean():.1f} % | {100 * q[0]:.1f} / {100 * q[1]:.1f} / {100 * q[2]:.1f} % |")
        (v.RES / f"slots_stats_{a.species}.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
    for n_ex, i in enumerate(ex):
        sel = torch.tensor([i], device="cuda")
        fig, axes = plt.subplots(len(nets), 5, figsize=(16, 2.6 * len(nets)), sharex=True, constrained_layout=True, squeeze=False)
        lo = hi = None
        for r, (ro, net) in enumerate(nets):
            cuts = np.concatenate([[0], np.cumsum(v.READOUTS[ro])])
            tb = pb.batch(sel, cuts, merge=True)
            shares, p = slot_shares(net, tb, pb.pos, pb.exists)
            truth = (tb["ea"] / tb["E64"]).cpu().numpy()
            flip = np.average(np.abs(p - truth), weights=tb["E64"].cpu().numpy()) > np.average(np.abs(1 - p - truth), weights=tb["E64"].cpu().numpy())
            maps = [truth] + [(1 - s if flip else s) for s in shares] + [1 - p if flip else p]
            grids = [project(tb, m, cuts) for m in maps]
            if lo is None:
                occ = np.flatnonzero(np.isfinite(grids[0]).any(1))
                lo, hi = occ.min() - 1, occ.max() + 2
            for j, (g, t) in enumerate(zip(grids, ["true A share (cells of this readout)", "slot competition: iteration 1",
                                                  "iteration 2", "iteration 3", "final answer"])):
                ax = axes[r, j]
                ax.imshow(g[lo:hi], origin="lower", aspect="auto", cmap=CMAP, vmin=0, vmax=1, extent=(-0.5, 59.5, lo - 0.5, hi - 0.5),
                          interpolation="nearest")
                ax.set_facecolor("#fcfcfb")
                ax.tick_params(labelsize=7, colors="#52514e")
                ax.set_title(f"{ro}: {t}", fontsize=8, loc="left", color="#0b0b0b")
                for c in cuts[1:-1] if len(cuts) < 61 else []:
                    ax.axvline(c - 0.5, color="#c3c2b7", lw=0.5)
            axes[r, 0].set_ylabel("tower ix", fontsize=8, color="#52514e")
        for ax in axes[-1]:
            ax.set_xlabel("layer (z)", fontsize=8, color="#52514e")
        row = tab.iloc[i]
        fig.suptitle(f"{a.species} pair {int(row.pair)} (test), J class {int(row.overlap)} %, bins {int(row.bin_a)} / {int(row.bin_b)} GeV/c: "
                     "orange = shower A, blue = shower B", fontsize=9, x=0.01, ha="left")
        fig.savefig(OUT / f"slots_{a.species}_{n_ex}.png", dpi=120, facecolor="#fcfcfb")
        plt.close(fig)
        print(f"example {n_ex}: pair {int(row.pair)}", flush=True)


if __name__ == "__main__":
    main()
