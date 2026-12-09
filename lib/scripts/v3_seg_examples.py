"""Segmentation on example test pairs: the true and the predicted A share of every cell, side by side, for the four
readouts.

The examples are typical, not selected by eye: for each overlap class (10, 30, 40+) the test pair whose MAE_w60 with the
60-layer network is the median of all test pairs of its class. The title says whether a shower's energy lies within 5
towers of the detector edge (lib/cache/v3/edge_<species>.npy of v3_reliability.py): in the high-overlap classes most
pairs have such a shower (protons: both showers further inside in 76 / 38 / 2.6 % of the test pairs of the classes
10 / 30 / 40+). Per example one figure; rows = readouts,
columns: the true A share of each 60-layer cell; the best a readout can give (the true A share of the cell's readout
channel, tower x channel); the network's answer (the A share of the cell's channel), A/B oriented to the truth as in
the metrics. The titles show the official per-pair test metrics (v3_train.py, bf16 in batches of 64); the maps
use fp32 predictions of the same network (deterministic; the script stops if the two MAE_w60 differ by more than
0.01). Projection on the transverse axis along which the two showers are farther apart, and the layer:
energy-weighted mean per (tower column, layer), the columns that hold 99 % of the energy; opacity grows with the
energy of the bin (log scale over 3 decades), so faint bins fade. Colour: B blue, mixed grey, A orange. Titles: MAE_w60 of the pair, Ê_A/E_A - 1, and the readout's floor
(the MAE_w60 of the best answer).

    python lib/scripts/v3_seg_examples.py --species proton [--checkpoint-dir DIR] [--prefix PFX]
Output: lib/readout/results/v3/figures/seg_example_<species>_<class>.png
"""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_train as v  # noqa: E402

from lib.readout import train as tr  # noqa: E402

OUT = v.RES / "figures"
CMAP = LinearSegmentedColormap.from_list("ba", ["#2a78d6", "#9cc1ee", "#f0efec", "#f6b99f", "#eb6834"])   # B .. A
LAB = {"60": "60 layers", "hw1": "hw#1 (13)", "epic7": "ePIC 7", "f7": "5/10/15 (7)"}
INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"


def merged_cells(pb, i):
    """(ix, iy, k, e, f) of pair i's merged cells, in the order of PairBatches.batch(..., merge=True)."""
    p = pb.pairs[torch.tensor([i], device="cuda")]
    ba, ia, iya, ka, ea = pb.s.rows(p[:, 0])
    bb, ib, iyb, kb, eb = pb.s.rows(p[:, 1])
    b, ix, iy, k = torch.cat([ba, bb]), torch.cat([ia, ib]), torch.cat([iya, iyb]), torch.cat([ka, kb])
    e_a = torch.cat([ea, torch.zeros_like(eb)])
    e = torch.cat([ea, eb])
    key = ((b * 128 + ix) * 128 + iy) * 64 + k
    u, inv = torch.unique(key, return_inverse=True)
    es = torch.zeros(len(u), dtype=torch.float64, device="cuda").index_add_(0, inv, e)
    esa = torch.zeros(len(u), dtype=torch.float64, device="cuda").index_add_(0, inv, e_a)
    return (((u // (128 * 64)) % 128).cpu().numpy(), ((u // 64) % 128).cpu().numpy(), (u % 64).cpu().numpy(),
            es.cpu().numpy(), (esa / es).cpu().numpy())


def small_store(sp, shower_ids):
    """Only the given showers on the GPU, in the layout of v3_train.Showers (local indices 0..n-1)."""
    d = v.DATA / sp
    ptr_all = np.load(d / "ptr.npy")
    n = ptr_all[shower_ids + 1] - ptr_all[shower_ids]
    rows = np.repeat(ptr_all[shower_ids], n) + (np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n))
    s = SimpleNamespace(dev=torch.device("cuda"))
    s.ptr = torch.as_tensor(np.concatenate([[0], np.cumsum(n)]), device=s.dev)
    for c in ("ix", "iy", "k", "e"):
        setattr(s, c, torch.as_tensor(np.load(d / f"{c}.npy", mmap_mode="r")[rows], device=s.dev))
    s.pos = torch.as_tensor(np.load(d / "pos.npy") / 1000.0, device=s.dev).float()
    s.exists = torch.as_tensor(np.load(d / "exists.npy"), device=s.dev)
    s.rows = lambda q: v.Showers.rows(s, q)
    return s


def project(u, k, e, val, n_u):
    num, den = np.zeros((n_u, 60)), np.zeros((n_u, 60))
    np.add.at(num, (u, k), e * val)
    np.add.at(den, (u, k), e)
    return np.where(den > 0, num / np.maximum(den, 1e-30), np.nan), den


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--species", default="proton")
    ap.add_argument("--checkpoint-dir", default=None, help="other checkpoints (tests)")
    ap.add_argument("--prefix", default="seg_", help="checkpoint name prefix (tests)")
    ap.add_argument("--select-from", default=None, help="npz with mae_layer of the 60-layer model per test pair (default: its test result)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tab = pq.read_table(v.PAIRS / f"pairs_{v.PAIR_SET[a.species]}" / "part-00000.parquet").to_pandas()
    test = np.flatnonzero(tab.split.to_numpy() == "test")
    res = np.load(a.select_from or (v.RES / a.species / "seg_60_test.npz"))
    if not np.array_equal(res["pair"], tab.pair.to_numpy()[test]):
        raise ValueError("the selection file does not hold the test pairs in order")
    ev_all = np.load(v.DATA / a.species / "event_number.npy")
    edge = np.load(v.CK / f"edge_{a.species}.npy")
    mom = np.load(v.DATA / a.species / "momentum.npy")
    edge_a = edge[np.searchsorted(ev_all, tab.event_a.to_numpy()[test])] < 5
    edge_b = edge[np.searchsorted(ev_all, tab.event_b.to_numpy()[test])] < 5
    nets = {}
    for ro, widths in v.READOUTS.items():
        ck = Path(a.checkpoint_dir or (v.CK / a.species)) / f"{a.prefix}{ro}.pt"
        if ck.exists():
            net = v.make_model("seg", len(widths))
            net.load_state_dict(torch.load(ck, map_location="cuda"))
            nets[ro] = net.eval()
    chosen = []
    for cls in (10, 30, 40):
        m = np.flatnonzero(tab.overlap.to_numpy()[test] == cls)
        mae = res["mae_layer"][m]
        j = m[np.argsort(mae)[len(mae) // 2]]          # the median of the class
        chosen.append((cls, j, int(test[j]), np.median(mae)))
    ev = np.load(v.DATA / a.species / "event_number.npy")
    glob_ids = []
    for _, _, i, _ in chosen:
        for e_ in (tab.event_a.iloc[i], tab.event_b.iloc[i]):
            q = int(np.searchsorted(ev, e_))
            if ev[q] != e_:
                raise ValueError("an event of the pair table is not among the showers")
            glob_ids.append(q)
    sh = small_store(a.species, np.array(glob_ids))
    pb = v.PairBatches(sh, np.arange(2 * len(chosen)).reshape(-1, 2))
    for n_ex, (cls, j, i_tab, med) in enumerate(chosen):
        i = n_ex                                        # the pair's index in the small store
        row = tab.iloc[i_tab]
        ix, iy, k, e, f = merged_cells(pb, i)
        # the transverse axis along which the two showers' energy centroids are farther apart
        p0 = pb.pairs[torch.tensor([i], device="cuda")]
        _, ia, iya, ka, ea_ = (t.cpu().numpy() for t in pb.s.rows(p0[:, 0]))
        _, ib, iyb, kb, eb_ = (t.cpu().numpy() for t in pb.s.rows(p0[:, 1]))
        dx = abs(np.average(ia, weights=ea_) - np.average(ib, weights=eb_))
        dy = abs(np.average(iya, weights=ea_) - np.average(iyb, weights=eb_))
        u, axis = (ix, "x") if dx >= dy else (iy, "y")
        order = np.argsort(u)
        cum = np.cumsum(e[order]) / e.sum()
        lo = int(u[order][np.searchsorted(cum, 0.005)]) - 2          # the columns holding 99 % of the energy, +- 2
        hi = int(u[order][min(np.searchsorted(cum, 0.995), len(u) - 1)]) + 3
        keep = (u >= lo) & (u < hi)
        fig, axes = plt.subplots(len(nets), 3, figsize=(10.5, 2.3 * len(nets) + 0.9), sharex=True, sharey=True, layout="constrained",
                                 squeeze=False)
        for r, (ro, net) in enumerate(nets.items()):
            cuts = np.concatenate([[0], np.cumsum(v.READOUTS[ro])])
            tb = pb.batch(torch.tensor([i], device="cuda"), cuts, merge=True)
            if len(tb["cell_tok"]) != len(e) or not np.allclose(tb["cell_e"].cpu().numpy(), e):
                raise RuntimeError("cell order of the token batch and the display differ")
            with torch.no_grad():
                p = torch.sigmoid(net(tb, pb.pos, pb.exists).float())
            met = tr.event_metrics(p, tb)
            off = v.RES / a.species / f"seg_{ro}_test.npz"
            if off.exists() and not a.checkpoint_dir:          # the official per-pair metrics of this readout
                z = np.load(off)
                if int(z["pair"][j]) != int(row.pair):
                    raise RuntimeError("the official results are not in the order of the test pairs")
                if abs(z["mae_layer"][j] - met["mae_layer"][0]) > 0.01:
                    raise RuntimeError(f"{ro}: fp32 MAE_w60 {met['mae_layer'][0]:.4f} vs official {z['mae_layer'][j]:.4f}")
                met = {k: np.array([z[k][j]]) for k in ("mae_layer", "ea_rel", "floor_layer", "swapped")} | {"fp32_swapped": met["swapped"]}
            p = p.double().cpu().numpy()
            if met.get("fp32_swapped", met["swapped"])[0]:      # orientation of the fp32 answer shown
                p = 1 - p
            ct = tb["cell_tok"].cpu().numpy()
            f_tok = (tb["ea"] / tb["E64"]).cpu().numpy()
            maps = [f[keep], f_tok[ct][keep], p[ct][keep]]
            titles = ["true A share of each cell", f"best possible (floor {met['floor_layer'][0]:.3f})",
                      f"network: MAE_w60 {met['mae_layer'][0]:.3f}, E_A {100 * met['ea_rel'][0]:+.1f} %"
                      + (" (A↔B)" if met["swapped"][0] else "")]
            for c in range(3):
                g, den = project(u[keep] - lo, k[keep], e[keep], maps[c], hi - lo)
                alpha = np.clip(0.3 + 0.7 * (np.log10(np.maximum(den, 1e-12) / max(den.max(), 1e-12)) + 3) / 3, 0.3, 1.0)
                ax = axes[r, c]
                ax.imshow(g.T, origin="lower", aspect="auto", cmap=CMAP, vmin=0, vmax=1, alpha=np.where(np.isfinite(g.T), alpha.T, 0),
                          extent=(lo - 0.5, hi - 0.5, -0.5, 59.5), interpolation="nearest")
                ax.set_facecolor(SURF)
                ax.tick_params(labelsize=7.5, colors=INK2)
                ax.set_title(titles[c] if c else f"{LAB[ro]}: {titles[c]}", fontsize=8, loc="left", color=INK)
                if len(cuts) < 61:
                    for cc in cuts[1:-1]:
                        ax.axhline(cc - 0.5, color="#c3c2b7", lw=0.4)
            axes[r, 0].set_ylabel("layer (z)", fontsize=8.5, color=INK2)
        for ax in axes[-1]:
            ax.set_xlabel(f"tower column ({axis})", fontsize=8.5, color=INK2)
        sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, 1))
        cb = fig.colorbar(sm, ax=axes, location="right", shrink=0.5, pad=0.01)
        cb.set_ticks([0, 0.5, 1])
        cb.set_ticklabels(["B", "50/50", "A"])
        cb.ax.tick_params(labelsize=8)
        at_edge = " and ".join(n for n, f_ in (("A", edge_a[j]), ("B", edge_b[j])) if f_)
        p_a = mom[np.searchsorted(ev_all, row.event_a)]
        p_b = mom[np.searchsorted(ev_all, row.event_b)]
        fig.suptitle(f"{a.species} test pair {int(row.pair)}: overlap {cls if cls < 40 else '40+'} %, A {p_a:.1f} and B "
                     f"{p_b:.1f} GeV/c, the median MAE_w60 (60 layers) of its class; "
                     + (f"{at_edge} within 5 towers of the detector edge" if at_edge else "both showers inside the detector")
                     + "\nfloor = MAE_w60 of the best answer of the readout; E_A = Ê_A/E_A − 1; A↔B = slots swapped; opacity: bin energy "
                     "(log, 3 decades); grey lines: channel boundaries",
                     fontsize=9, color=INK, x=0.01, ha="left")
        fig.savefig(OUT / f"seg_example_{a.species}_{cls}.png", dpi=110, facecolor=SURF)
        plt.close(fig)
        print(f"class {cls}: pair {int(row.pair)}, MAE_w60 (60 layers) {res['mae_layer'][j]:.4f}, class median {med:.4f}", flush=True)


if __name__ == "__main__":
    main()
