"""Bonus: is the back of the detector unimportant for the v3 momentum networks, and would a finer back readout help?
Independent views:

- occupancy: per layer the fraction of test showers with a hit and the mean energy share (data only), with the
  Shap-CAM |phi| share per unit energy share of the finished momentum Shap-CAM outputs. The regression Shap-CAM
  replaces only an absent channel's learned x-y features; its energy and the event's depth summaries stay, so it
  measures what a channel's shape adds beyond the energies, not the value of its energy.
- occlusion: the trained 60-layer and hw#1 momentum networks evaluated with whole layer ranges removed from the input
  (the cells dropped before the readout), against the same showers with all layers. It measures how much a trained
  network relies on the layers; the network cannot adapt, so it overstates the information loss.
- merge: a validity check, not a measurement of the cost of merging. The trained 60-layer network is evaluated with
  blocks of layers merged per tower (the block's energy of a tower spread evenly over the block's layers), next to the
  same blocks removed. Result (val, fp32): merging looks far worse than removing (protons: 50-59 merged +85 % sigma68,
  median p̂/p - 1 +6 %; all merged as hw#1 +562 %, median +53 %), although the network trained on hw#1 loses only +9 %: the
  spreading adds many low-energy cells and the network, which never saw such inputs, shifts p̂ upwards. Merging is
  therefore assessed only with retrained readouts (train / ablation).
- train: the ablation readouts (EXTRA), trained exactly like the main models: layers 0-39 only (f40), a fine front with
  hw#1's back (f20hw), hw#1's front with a fine back (hwf40); plus the 60 layers with a second seed via v3_train.py
  --seed 1 --suffix _seed1 (training noise).
- ablation: their accuracy against the 60 layers on the same showers (paired bootstrap), overall and per momentum.
- check_empty: dynamic check that channels without hits get Shapley value 0 (a few events, both Shapley methods).

    python lib/scripts/v3_back.py occupancy
    python lib/scripts/v3_back.py occlusion --species proton pion [--split val]
    python lib/scripts/v3_back.py merge --species proton pion electron [--split val]
    python lib/scripts/v3_back.py check_empty
    python lib/scripts/v3_back.py train --task energy --species proton --readout f40 --batch 256 --lr 4e-4
    python lib/scripts/v3_back.py ablation [--split test]
Output: lib/readout/results/v3/back/
"""

import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_train as v  # noqa: E402

from lib.readout import train as tr  # noqa: E402

OUT = v.RES / "back"
EXTRA = {"f40": [1] * 40, "f20hw": [1] * 20 + [8] * 5, "hwf40": [3, 2, 2, 2, 2, 3, 3, 3] + [1] * 40}
REGIONS = [(0, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, 60)]


def sigma68(x):
    q16, q84 = np.quantile(x, [0.16, 0.84])
    return (q84 - q16) / 2


def layer_hits(sp, ids):
    """(n, 60) number of cells and energy per layer of the showers ids (CPU, memory-mapped)."""
    d = v.DATA / sp
    ptr = np.load(d / "ptr.npy")
    k, e = np.load(d / "k.npy", mmap_mode="r"), np.load(d / "e.npy", mmap_mode="r")
    cnt, en = np.zeros((len(ids), 60), np.int32), np.zeros((len(ids), 60))
    for c in range(0, len(ids), 20000):
        sel = ids[c:c + 20000]
        lo, n = ptr[sel], ptr[sel + 1] - ptr[sel]
        rows = np.repeat(lo, n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
        kk = np.asarray(k[rows]).astype(np.int64)
        if kk.max() >= 60:
            raise ValueError("layer index >= 60")
        key = np.repeat(np.arange(len(sel)), n) * 60 + kk
        cnt[c:c + len(sel)] = np.bincount(key, minlength=len(sel) * 60).reshape(-1, 60)
        en[c:c + len(sel)] = np.bincount(key, weights=np.asarray(e[rows], np.float64), minlength=len(sel) * 60).reshape(-1, 60)
    return cnt, en


def cmd_occupancy(a):
    OUT.mkdir(parents=True, exist_ok=True)
    rows, lines = [], []
    for sp in ("proton", "pion", "electron"):
        split = np.load(v.DATA / sp / "split.npy")
        ids = np.flatnonzero(split == v.SPLITS["test"])
        cnt, en = layer_hits(sp, ids)
        hit = (cnt > 0).mean(0)
        esh = (en / en.sum(1, keepdims=True)).mean(0)
        for L in range(60):
            rows.append(dict(species=sp, layer=L, hit_fraction=hit[L], energy_share=esh[L]))
        last = 59 - np.argmax((cnt > 0)[:, ::-1], axis=1)
        first = np.argmax(cnt > 0, axis=1)
        lines.append(f"{sp}: {len(ids):,} test showers; deepest hit before layer 40: {100 * (last < 40).mean():.1f} %; "
                     f"no hit before layer 40: {100 * (first >= 40).mean():.3f} %")
        lines.append("  layers              " + "  ".join(f"{x:2d}-{y - 1:2d}" for x, y in REGIONS))
        lines.append("  showers with a hit  " + "  ".join(f"{100 * hit[x:y].mean():5.1f}" for x, y in REGIONS) + "   (%, mean over the layers)")
        lines.append("  energy share        " + "  ".join(f"{100 * esh[x:y].sum():5.1f}" for x, y in REGIONS) + "   (%)")
        for task in ("energy", "seg"):
            f = v.RES / "shapcam" / f"{sp}_{task}_60.npz"
            if f.exists():
                z = np.load(f)
                lines.append(f"  Shap-CAM {task} 60 layers ({int(z['events']):,} events):")
                lines.append("    |phi| share       " + "  ".join(f"{100 * z['abs'][x:y].sum():5.1f}" for x, y in REGIONS))
                lines.append("    energy share      " + "  ".join(f"{100 * z['energy'][x:y].sum():5.1f}" for x, y in REGIONS))
                lines.append("    |phi| / energy    " + "  ".join(
                    f"{z['abs'][x:y].sum() / z['energy'][x:y].sum():5.2f}" if z['energy'][x:y].sum() > 1e-3 else "    –"
                    for x, y in REGIONS))
    pd.DataFrame(rows).to_csv(OUT / "occupancy.csv", index=False, float_format="%.6g")
    (OUT / "occupancy.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def compact_store(sp, split):
    """The showers of one split on the GPU (compact), with the layer occupancy of every shower on the CPU."""
    d = v.DATA / sp
    ptr_all = np.load(d / "ptr.npy")
    ids = np.flatnonzero(np.load(d / "split.npy") == v.SPLITS[split])
    n = ptr_all[ids + 1] - ptr_all[ids]
    rows = np.repeat(ptr_all[ids], n) + (np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n))
    s = SimpleNamespace(dev=torch.device("cuda"))
    s.ptr = torch.as_tensor(np.concatenate([[0], np.cumsum(n)]), device=s.dev)
    for c in ("ix", "iy", "k", "e"):
        setattr(s, c, torch.as_tensor(np.load(d / f"{c}.npy", mmap_mode="r")[rows], device=s.dev))
    del rows
    s.pos = torch.as_tensor(np.load(d / "pos.npy") / 1000.0, device=s.dev).float()
    s.exists = torch.as_tensor(np.load(d / "exists.npy"), device=s.dev)
    s.rows = lambda q: v.Showers.rows(s, q)
    cnt, _ = layer_hits(sp, ids)
    return s, ids, cnt > 0


class Dropped:
    """SingleBatches whose rows in the layers [lo, hi) are removed before the readout."""

    def __init__(self, s, lo, hi):
        self.s, self.pos, self.exists, self.lo, self.hi = s, s.pos, s.exists, lo, hi

    def batch(self, ids, cuts):
        b, ix, iy, k, e = self.s.rows(ids)
        m = (k < self.lo) | (k >= self.hi)
        return tr.tokens(b[m], ix[m], iy[m], k[m], e[m], torch.zeros_like(e[m]), len(ids), cuts)


class Merged:
    """SingleBatches with the cells of each block [lo, hi) merged per tower: the tower's block energy spread evenly over
    the block's layers; or, with remove=True, the blocks' cells dropped."""

    def __init__(self, s, blocks, remove=False):
        self.s, self.pos, self.exists, self.blocks, self.remove = s, s.pos, s.exists, blocks, remove
        self.checked = False

    def batch(self, ids, cuts):
        b, ix, iy, k, e = self.s.rows(ids)
        keep = torch.ones_like(k, dtype=torch.bool)
        parts = []
        for lo, hi in self.blocks:
            m = (k >= lo) & (k < hi)
            keep &= ~m
            if self.remove or not bool(m.any()):
                continue
            key = (b[m] * 128 + ix[m]) * 128 + iy[m]
            u, inv = torch.unique(key, return_inverse=True)
            es = torch.zeros(len(u), dtype=e.dtype, device=e.device).index_add_(0, inv, e[m])
            w = hi - lo
            r = u.repeat_interleave(w)
            parts.append((r // (128 * 128), (r // 128) % 128, r % 128, torch.arange(lo, hi, device=k.device).repeat(len(u)),
                          es.repeat_interleave(w) / w))
        cols = [torch.cat([x[keep]] + [q[i] for q in parts]) for i, x in enumerate((b, ix, iy, k, e))]
        if not self.checked and not self.remove:      # energy per event and per tower and block must be unchanged
            e0 = torch.zeros(len(ids), dtype=torch.float64, device=e.device).index_add_(0, b, e)
            e1 = torch.zeros(len(ids), dtype=torch.float64, device=e.device).index_add_(0, cols[0], cols[4])
            if float((e1 - e0).abs().max()) > 1e-9 * float(e0.max()):
                raise RuntimeError("merging changed the event energy")
            self.checked = True
        return tr.tokens(*cols[:4], cols[4], torch.zeros_like(cols[4]), len(ids), cuts)


@torch.no_grad()
def cmd_merge(a):
    """The trained 60-layer momentum network with blocks of layers merged or removed (same showers, same network)."""
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    hw_front = [(0, 3), (3, 5), (5, 7), (7, 9), (9, 11), (11, 14), (14, 17), (17, 20)]
    hw_back = [(20, 28), (28, 36), (36, 44), (44, 52), (52, 60)]
    epic = [(0, 5), (5, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, 60)]
    configs = [("none", [], False), ("50-59 removed", [(50, 60)], True), ("50-59 merged", [(50, 60)], False),
               ("40-59 removed", [(40, 60)], True), ("40-59 merged", [(40, 60)], False),
               ("hw#1 back merged (8 8 8 8 8 from layer 20)", hw_back, False), ("hw#1 front merged (3 2 2 2 2 3 3 3)", hw_front, False),
               ("all merged as hw#1", hw_front + hw_back, False), ("ePIC 7 front merged (5 5)", epic[:2], False),
               ("all merged as ePIC 7", epic, False)]
    res = []
    for sp in a.species:
        s, ids, occ = compact_store(sp, a.split)
        mom = np.load(v.DATA / sp / "momentum.npy")[ids]
        model, cuts = load_model("energy", sp, "60")
        full = None
        for name, blocks, remove in configs:
            dropped = [L for lo, hi in blocks for L in range(lo, hi)] if remove else []
            keep = np.flatnonzero(occ[:, [L for L in range(60) if L not in dropped]].any(1))
            out = v.predict_reg(model, Merged(s, blocks, remove), torch.as_tensor(keep, device="cuda"), cuts, amp=False)
            if full is None:
                full = out
                st = np.load(v.RES / sp / f"energy_60_{a.split}.npz")
                print(f"  {sp}: all layers vs the stored result: sigma68 {100 * sigma68(np.exp(out) / mom - 1):.4f} % vs "
                      f"{100 * sigma68(st['err']):.4f} %", flush=True)
            err = np.exp(out) / mom[keep] - 1
            err0 = np.exp(full[keep]) / mom[keep] - 1
            res.append(dict(species=sp, config=name, kept=len(keep) / len(ids), sigma68=sigma68(err), sigma68_all_layers=sigma68(err0),
                            mdape=np.median(np.abs(err)), median=np.median(err), mean_abs_dlogp=np.abs(out - full[keep]).mean()))
            r = res[-1]
            v.log(t0, f"{sp} 60-layer network, {name:42s}: sigma68 {100 * r['sigma68']:6.3f} % (all layers {100 * r['sigma68_all_layers']:.3f} %), "
                      f"loss {100 * (r['sigma68'] / r['sigma68_all_layers'] - 1):+6.1f} %, median {100 * r['median']:+5.2f} %, "
                      f"mean |d log p| {r['mean_abs_dlogp']:.4f}")
        del s, model
        torch.cuda.empty_cache()
    pd.DataFrame(res).to_csv(OUT / f"merge_{a.split}.csv", index=False, float_format="%.6g")


def load_model(task, sp, ro, suffix=""):
    widths = {**v.READOUTS, **EXTRA}[ro]
    m = v.make_model(task, len(widths))
    m.load_state_dict(torch.load(v.CK / sp / f"{task}_{ro}{suffix}.pt", map_location="cuda"))
    return m.eval(), np.concatenate([[0], np.cumsum(widths)])


@torch.no_grad()
def cmd_occlusion(a):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = []
    for sp in a.species:
        s, ids, occ = compact_store(sp, a.split)
        mom = np.load(v.DATA / sp / "momentum.npy")[ids]
        v.log(t0, f"{sp}: {len(ids):,} {a.split} showers on the GPU")
        configs = {"60": [(0, 0)] + REGIONS + [(52, 60), (44, 60), (36, 60), (28, 60), (0, 9)],
                   "hw1": [(0, 0), (52, 60), (44, 60), (36, 60), (28, 60), (0, 9)]}
        for ro, cfgs in configs.items():
            model, cuts = load_model("energy", sp, ro)
            full = None
            for lo, hi in cfgs:
                keep = np.flatnonzero(occ[:, [L for L in range(60) if not lo <= L < hi]].any(1))
                out = v.predict_reg(model, Dropped(s, lo, hi), torch.as_tensor(keep, device="cuda"), cuts, amp=False)
                if full is None:            # all layers: must reproduce the stored result of v3_train.py
                    if len(keep) != len(ids):
                        raise RuntimeError("a shower without any cell")
                    full = out
                    st = np.load(v.RES / sp / f"energy_{ro}_{a.split}.npz")
                    if not np.array_equal(st["event_number"], np.load(v.DATA / sp / "event_number.npy")[ids]):
                        raise RuntimeError("stored result: other showers or another order")
                    print(f"  {sp} {ro}: all layers vs the stored {a.split} result: max |d log p| {np.abs(st['out'] - out).max():.2e}, "
                          f"sigma68 {100 * sigma68(np.exp(out) / mom - 1):.4f} % vs {100 * sigma68(st['err']):.4f} %", flush=True)
                err = np.exp(out) / mom[keep] - 1
                err0 = np.exp(full[keep]) / mom[keep] - 1
                res.append(dict(species=sp, readout=ro, removed=f"{lo}-{hi - 1}" if hi > lo else "none", kept=len(keep) / len(ids),
                                sigma68=sigma68(err), sigma68_all_layers=sigma68(err0), mape=np.abs(err).mean(),
                                mape_all_layers=np.abs(err0).mean(), median=np.median(err),
                                mean_abs_dlogp=np.abs(out - full[keep]).mean(),
                                **{f"sigma68_{x}_{y}": sigma68(err[(mom[keep] >= x) & (mom[keep] < y)]) for x, y in ((5, 20), (20, 50), (50, 81))},
                                **{f"sigma68_all_{x}_{y}": sigma68(err0[(mom[keep] >= x) & (mom[keep] < y)]) for x, y in ((5, 20), (20, 50), (50, 81))}))
                r = res[-1]
                v.log(t0, f"{sp} {ro} removed {r['removed']:>6}: kept {100 * r['kept']:6.2f} %, sigma68 {100 * r['sigma68']:6.3f} % "
                          f"(all layers {100 * r['sigma68_all_layers']:.3f} %), median {100 * r['median']:+6.2f} %, "
                          f"mean |d log p| {r['mean_abs_dlogp']:.4f}")
            del model
        del s
        torch.cuda.empty_cache()
    pd.DataFrame(res).to_csv(OUT / f"occlusion_{a.split}.csv", index=False, float_format="%.6g")


@torch.no_grad()
def cmd_check_empty(a):
    """Shapley values of channels without hits must be zero: exact (hw#1) and sampled (60 layers) on 64 showers."""
    import v3_shapcam as vs
    s, ids, occ = compact_store("proton", "val")
    sel = torch.arange(64, device="cuda")
    out = {}
    for ro, orders in (("60", 8), ("hw1", None)):
        model, cuts = load_model("energy", "proton", ro)
        model.float()
        tb = v.SingleBatches(s).batch(sel, cuts)
        with torch.autocast("cuda", enabled=False):
            P = vs.slice_parts(model, tb, s.pos)
            phi, f_full, f_empty = vs.exact_shapley(model, P) if orders is None else vs.sampled_shapley(model, P, orders, 5)
        empty = P["empty"]
        n_empty = int(empty.sum())
        worst = float(phi[empty].abs().max()) if n_empty else 0.0
        out[ro] = dict(empty_channels=n_empty, max_abs_phi_empty=worst, max_abs_phi=float(phi.abs().max()))
        print(f"{ro}: {n_empty} empty channels in 64 showers; max |phi| of an empty channel {worst:.3e} (largest |phi| {float(phi.abs().max()):.3e})")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "check_empty.json").write_text(json.dumps(out, indent=1))


def cmd_train(argv):
    """v3_train.main() with the EXTRA readouts; for a readout that ends before layer 60 the cells behind it are dropped
    before the readout, and showers with no cell in front of it leave every split."""
    v.READOUTS.update(EXTRA)
    end = 60
    if "--readout" in argv:
        end = int(np.sum(v.READOUTS[argv[argv.index("--readout") + 1]]))
    if end < 60:
        tokens = tr.tokens

        def tokens_front(b, ix, iy, k, ea, eb, B, cuts, threshold=0.0):
            m = k < int(np.asarray(cuts)[-1])
            return tokens(b[m], ix[m], iy[m], k[m], ea[m], eb[m], B, cuts, threshold)
        tr.tokens = tokens_front
        init = v.Showers.__init__

        def init_front(self, species, dev="cuda"):
            init(self, species, dev)
            d = v.DATA / species
            first = np.minimum.reduceat(np.load(d / "k.npy", mmap_mode="r"), np.load(d / "ptr.npy")[:-1])
            gone = first >= end
            self.split = np.where(gone, 3, self.split)
            print(f"{int(gone.sum())} showers without a cell before layer {end} leave every split", flush=True)
        v.Showers.__init__ = init_front
    sys.argv = [sys.argv[0]] + argv
    v.main()


def boot_ci(f, a, b, rng, n_boot=1000):
    n = len(a)
    d = [f(b[i]) / f(a[i]) - 1 for i in (rng.integers(n, size=n) for _ in range(n_boot))]
    return f(b) / f(a) - 1, *np.percentile(d, [2.5, 97.5])


def cmd_ablation(a):
    rng = np.random.default_rng(5)
    rows, md = [], []
    lab = {"60": "60 layers (seed 0)", "60_seed1": "60 layers, seed 1 (training noise)", "hw1": "hw#1: 3 2 2 2 2 3 3 3 \\| 8 8 8 8 8",
           "f20hw": "fine front 20 × 1 \\| hw#1 back 8 8 8 8 8", "hwf40": "hw#1 front 3 2 2 2 2 3 3 3 \\| fine back 40 × 1",
           "f40": "layers 0–39 only (1 each), back dropped"}
    for sp in ("proton",):
        base = np.load(v.RES / sp / f"energy_60_{a.split}.npz")
        md.append(f"\n**Bonus: momentum of {sp}s with other readouts of the front and the back ({a.split} split; same showers; "
                  "loss = σ68 / σ68(60 layers, seed 0) − 1, paired bootstrap 95 %)**\n")
        md.append("| readout | channels | showers | σ68 | loss vs 60 layers | MAPE | MAPE loss | σ68 at 5–20 / 20–50 / 50–80 GeV/c |")
        md.append("|---|---|---|---|---|---|---|---|")
        for ro in ("60", "60_seed1", "hw1", "f20hw", "hwf40", "f40"):
            f = v.RES / sp / f"energy_{ro}_{a.split}.npz"
            if not f.exists():
                continue
            d = np.load(f)
            common, ia, ib = np.intersect1d(base["event_number"], d["event_number"], return_indices=True)
            e0, e1, p = base["err"][ia], d["err"][ib], base["momentum"][ia]
            s68 = sigma68(e1)
            loss = boot_ci(sigma68, e0, e1, rng) if ro != "60" else None
            mloss = boot_ci(np.mean, np.abs(e0), np.abs(e1), rng) if ro != "60" else None
            bins = " / ".join(f"{100 * sigma68(e1[(p >= x) & (p < y)]):.2f} %" for x, y in ((5, 20), (20, 50), (50, 81)))
            ch = len({**v.READOUTS, **EXTRA}[ro.split("_")[0]])
            fmt = (lambda t: "–" if t is None else f"{100 * t[0]:+.1f} % [{100 * t[1]:+.1f}, {100 * t[2]:+.1f}]")
            md.append(f"| {lab[ro]} | {ch} | {len(common):,} | {100 * s68:.2f} % | {fmt(loss)} | {100 * np.abs(e1).mean():.2f} % | {fmt(mloss)} | {bins} |")
            rows.append(dict(species=sp, readout=ro, channels=ch, showers=len(common), sigma68=s68,
                             loss=None if loss is None else loss[0], lo=None if loss is None else loss[1], hi=None if loss is None else loss[2],
                             mape=np.abs(e1).mean(), mape_loss=None if mloss is None else mloss[0]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"ablation_{a.split}.md").write_text("\n".join(md) + "\n")
    pd.DataFrame(rows).to_csv(OUT / f"ablation_{a.split}.csv", index=False, float_format="%.6g")
    print("\n".join(md))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        return cmd_train(sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("occupancy", "occlusion", "merge", "check_empty", "ablation"))
    ap.add_argument("--species", nargs="+", default=["proton", "pion"])
    ap.add_argument("--split", default=None)
    a = ap.parse_args()
    if a.command in ("occlusion", "merge"):    # fp32 with deterministic GPU algorithms, as the final scoring
        torch.use_deterministic_algorithms(True, warn_only=True)
    if a.command == "occupancy":
        cmd_occupancy(a)
    elif a.command == "occlusion":
        a.split = a.split or "val"
        cmd_occlusion(a)
    elif a.command == "merge":
        a.split = a.split or "val"
        cmd_merge(a)
    elif a.command == "check_empty":
        cmd_check_empty(a)
    else:
        a.split = a.split or "test"
        cmd_ablation(a)


if __name__ == "__main__":
    main()
