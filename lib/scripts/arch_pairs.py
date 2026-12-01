"""Step 4 (exploratory): new segmentation architectures on the balanced pairs, trained on readouts of many partitions.

Models at the detector's own resolution (tokens = occupied tower x channel cells), with inputs in physical units and
no data-derived normalisation:
- net3:   readout/net3.py (depth attention per tower, x-y slice convolution, 2D U-Net context);
- xyclsz: readout/xyclsz.py (x-y slice convolutions -> one CLS token per slice -> transformer along z -> back to the
          cells); xyclsz2 also gives the cells their position and their offset from the slice and event energy centre.
Training follows readout/train.py: GPU-resident showers and pairs, no DataLoader, a loss independent of the A/B
labelling. Every batch is read out with a partition from the same mix as the readout-aware baseline variant
(pairgen/readout_var.mixed_partitions): 60 layers, Dirichlet 13 channels, 2/3/8 orderings, and the shortlisted
partitions with their cuts moved by up to 1 layer. Evaluation on val_opt for the 60 layers and the key partitions:
- MAE_w60 (train.event_metrics mae_layer: channel prediction on the original cells, per-cell truth);
- MAE_w (the issue's channel-level metric);
- the reconstructed E_A.
They are saved in the per-event format of readout13_frozen.py, so readout13_summary.py can compare them with the
baselines.

Fine-tuning per partition (the protocol of the old models, readout13_finetune.py): --init <checkpoint> --fixed <widths>
trains on that one partition only (e.g. 1 epoch, peak LR 1e-4, 20k train pairs) and evaluates it (and nothing else);
--fixed identity is the 60-layer control.

    python lib/scripts/arch_pairs.py --arch xyclsz [--epochs 8] [--seed 0] [--limit N]
    python lib/scripts/arch_pairs.py --arch xyclsz --init lib/cache/arch/pp_k0.2/xyclsz_seed0.pt --fixed 5,4,5,... \
        --epochs 1 --lr 1e-4 --train-limit 20000 --name xyclsz_ft_near_uniform
Output: lib/cache/arch/<set>/<name>.pt, lib/readout/results/readout13/<set>/arch_<name>_val/per_event.npz
(name: <arch>_seed<s> unless given)
"""

import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lib.pairgen import readout_var as rv  # noqa: E402
from lib.readout import showers as sh  # noqa: E402
from lib.readout import train as tr  # noqa: E402
from lib.readout.net3 import SparseFactorisedSegNet  # noqa: E402
from lib.readout.xyclsz import XYClsZNet  # noqa: E402

LIB = Path(__file__).resolve().parents[1]
RES = LIB / "readout" / "results" / "readout13"


class Merged:
    """Evaluation view: rows of the same cell summed (A and B in one cell, as a readout sees them)."""

    def __init__(self, store):
        self.s, self.pos, self.exists = store, store.pos, store.exists

    def batch(self, ids, cuts):
        return self.s.batch(ids, cuts, merge=True)


def log(t0, msg):
    print(f"[{time.time() - t0:7.1f} s] {msg}", flush=True)


def build_stores(set_name, keep="0.2", limit=None, train=True, split="val"):
    """GPU-resident pair stores of the train pairs (None if not train) and the evaluation pairs (split val = val_opt, or
    test), the evaluation pairs table, and (showers, cells) on the device."""
    d = np.load(LIB / "cache" / f"readout_single_proton_k{keep}.npz")
    p = pd.read_csv(LIB / "cache" / "pairgen_out" / set_name / "pairs.csv")
    tr_p, va_p = p[p.split == "train"], p[p.split == split]
    if limit:
        tr_p, va_p = tr_p.iloc[:limit], va_p.iloc[:limit]
    if not train:
        tr_p = tr_p.iloc[:0]
    used = np.unique(np.concatenate([tr_p.index_a, tr_p.index_b, va_p.index_a, va_p.index_b]))
    remap = np.full(len(d["ptr"]) - 1, -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    ptr = d["ptr"]
    n = np.diff(ptr)[used]
    rows = np.repeat(ptr[used], n) + (np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n))
    new_ptr = np.concatenate([[0], np.cumsum(n)])
    arrays = dict(ptr=new_ptr, ix=d["ix"][rows], iy=d["iy"][rows], k=d["k"][rows], e=d["e"][rows], pos=d["pos"], exists=d["exists"])
    mk = lambda base: sh.PairStore(arrays["ptr"], arrays["ix"], arrays["iy"], arrays["k"], arrays["e"], arrays["pos"],  # noqa: E731
                                   arrays["exists"], np.arange(2), base, 0, k_near=1)
    pair_va = np.stack([remap[va_p.index_a], remap[va_p.index_b]], 1)
    store_tr = mk(np.stack([remap[tr_p.index_a], remap[tr_p.index_b]], 1)) if train else None
    return store_tr, mk(pair_va), va_p, (len(used), int(n.sum()))


def make_model(arch, d=96, z_layers=4, n_channels=None):
    """net3, xyclsz (first version), xyclsz2 (with the cells' positions) or xyclsz3 (xyclsz2 with two-slot attention
    instead of the per-cell head); see readout/xyclsz.py."""
    if arch == "net3":
        return SparseFactorisedSegNet().cuda()
    if arch == "xyclsz4" and not n_channels:
        raise ValueError("xyclsz4 has filters per channel: train it with --fixed")
    return XYClsZNet(d=d, z_layers=z_layers, pos=arch in ("xyclsz2", "xyclsz3", "xyclsz4"), slots=arch in ("xyclsz3", "xyclsz4"),
                     per_channel=n_channels if arch == "xyclsz4" else None).cuda()


def event_info(va_p, keep="0.2"):
    """Per evaluation pair, as readout13_frozen.event_info: momenta, overlap class, the distance D (mm) of the x-y energy
    centroids of A and B, and control = no tower shared by A and B."""
    d = np.load(LIB / "cache" / f"readout_single_proton_k{keep}.npz")
    ptr, pos, n_ev = d["ptr"], d["pos"], len(va_p)
    cen, towers = {}, {}
    for s, col in (("A", "index_a"), ("B", "index_b")):
        idx = va_p[col].to_numpy()
        n = np.diff(ptr)[idx]
        rows = np.repeat(ptr[idx], n) + (np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n))
        owner = np.repeat(np.arange(n_ev), n)
        ix, iy, e = d["ix"][rows].astype(np.int64), d["iy"][rows].astype(np.int64), d["e"][rows].astype(np.float64)
        E = np.bincount(owner, e, minlength=n_ev)
        cen[s] = (np.bincount(owner, e * pos[0][ix, iy], minlength=n_ev) / E, np.bincount(owner, e * pos[1][ix, iy], minlength=n_ev) / E)
        towers[s] = np.unique(owner * (1 << 14) + ix * 128 + iy)
    control = np.ones(n_ev, bool)
    control[np.intersect1d(towers["A"], towers["B"]) >> 14] = False
    return dict(pair=va_p.pair.to_numpy(), p_A=va_p.momentum_a.to_numpy(), p_B=va_p.momentum_b.to_numpy(),
                D=np.hypot(cen["A"][0] - cen["B"][0], cen["A"][1] - cen["B"][1]), control=control,
                overlap=va_p.overlap.to_numpy())


def val_info(set_name, va_p, limit=None, keep="0.2"):
    """event_info of the evaluation pairs. For the full val_opt split it is checked against the baseline evaluation
    (frozen_val_v2): the same events in the same order, the same overlap class and control flag, D to 1e-6 mm."""
    info = event_info(va_p, keep)
    ref_f = RES / set_name / "frozen_val_v2" / "per_event.npz"
    if not limit and (va_p.split == "val").all() and ref_f.exists():
        ref = np.load(ref_f)
        if not np.array_equal(info["pair"], ref["pair"]):
            raise RuntimeError("val pairs are not in the order of the baseline evaluation")
        for k in ("overlap", "control"):
            if not np.array_equal(info[k], ref[k]):
                raise RuntimeError(f"{k} differs from the baseline evaluation")
        if not np.allclose(info["D"], ref["D"], atol=1e-6, rtol=0):
            raise RuntimeError("D differs from the baseline evaluation")
        for k in ("p_A", "p_B"):
            if not np.allclose(info[k], ref[k], rtol=1e-6):
                raise RuntimeError(f"{k} differs from the baseline evaluation")
    return info


def eval_partitions(set_name):
    parts = {"60 layers (reference)": [1] * 60}
    for f in (RES / set_name / "shortlist.csv", RES / set_name / "hw238" / "shortlist.csv"):
        for r in pd.read_csv(f).itertuples():
            parts[r.name] = [int(w) for w in r.widths.split()]
    return parts


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", default="pp_k0.2")
    ap.add_argument("--keep", default="0.2")
    ap.add_argument("--arch", choices=("net3", "xyclsz", "xyclsz2", "xyclsz3", "xyclsz4"), required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--init", default=None, help="start from this state dict (fine-tuning)")
    ap.add_argument("--fixed", default=None, help="train on one partition only: 'identity' or comma-separated widths")
    ap.add_argument("--train-limit", type=int, default=None, help="a random subset of the train pairs (fine-tuning)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--d", type=int, default=96)
    ap.add_argument("--z-layers", type=int, default=4)
    ap.add_argument("--partitions", default="default",
                    help="evaluated partitions: 'default' (60 layers, shortlist, hardware shortlist; only the --fixed one when "
                         "fine-tuning) or LABEL=w1,w2,... entries separated by ';'")
    ap.add_argument("--out-suffix", default="", help="appended to the output folder name (e.g. extra partitions)")
    ap.add_argument("--fp32-eval", action="store_true", help="evaluate without bf16 autocast (deterministic up to atomics)")
    ap.add_argument("--split", choices=("val", "test"), default="val", help="evaluation split (test: the locked final check only)")
    a = ap.parse_args()
    name = a.name or f"{a.arch}_seed{a.seed}{'_limit' + str(a.limit) if a.limit else ''}"
    fixed = None if a.fixed is None else ([1] * 60 if a.fixed == "identity" else [int(w) for w in a.fixed.split(",")])
    if fixed is not None and sum(fixed) != 60:
        raise ValueError("the widths of --fixed must sum to 60")
    t0 = time.time()
    torch.manual_seed(1000 + a.seed)
    store_tr, store_va, va_p, (n_sh, n_cells) = build_stores(a.set, a.keep, a.limit, train=not a.eval_only, split=a.split)
    n_tr = 0 if store_tr is None else len(store_tr.pairs)
    log(t0, f"{n_sh:,} showers, {n_cells:,} cells on the device; {n_tr:,} train / {len(va_p):,} {a.split} pairs")
    model = make_model(a.arch, a.d, a.z_layers, n_channels=None if fixed is None else len(fixed))
    log(t0, f"{a.arch}: {sum(q.numel() for q in model.parameters()):,} parameters")
    ck = LIB / "cache" / "arch" / a.set / f"{name}.pt"
    ck.parent.mkdir(parents=True, exist_ok=True)
    if a.eval_only:
        model.load_state_dict(torch.load(ck, map_location="cuda"))
    else:
        if a.init:
            model.load_state_dict(torch.load(a.init, map_location="cuda"))
            log(t0, f"initialised from {a.init}")
        if fixed is None:
            pool = rv.candidate_pool(a.set)

            def sampler(rng):
                c = rv.mixed_partitions(1, rng, pool)[0]
                return c[:int(np.argmax(c == 60)) + 1]
        else:
            cuts_fixed = np.concatenate([[0], np.cumsum(fixed)])

            def sampler(rng):
                return cuts_fixed

        train_ids = torch.arange(n_tr, device="cuda")
        if a.train_limit:
            train_ids = train_ids[torch.randperm(n_tr, generator=torch.Generator(device="cuda").manual_seed(500 + a.seed),
                                                 device="cuda")[:a.train_limit]]
        hist = tr.train(model, store_tr, train_ids, sampler, epochs=a.epochs, batch=a.batch, lr=a.lr, seed=a.seed,
                        log=lambda m: log(t0, m))
        torch.save(model.state_dict(), ck)
        ck.with_suffix(".json").write_text(json.dumps(dict(history=hist, epochs=a.epochs, lr=a.lr, batch=a.batch, init=a.init,
                                                           fixed=fixed, train_pairs=len(train_ids), d=a.d, z_layers=a.z_layers,
                                                           seconds=time.time() - t0, arch=a.arch)))
        log(t0, f"trained -> {ck}")
    model.eval()
    view = Merged(store_va)
    ids = torch.arange(len(va_p), device="cuda")
    out = RES / a.set / f"arch_{name}{a.out_suffix}_{a.split}"
    out.mkdir(parents=True, exist_ok=True)
    per = dict(val_info(a.set, va_p, a.limit, a.keep))
    rows_out = []
    if a.partitions != "default":
        parts = {e.rsplit("=", 1)[0]: [int(w) for w in e.rsplit("=", 1)[1].split(",")] for e in a.partitions.split(";") if e}
    else:
        parts = eval_partitions(a.set)
        if fixed is not None:
            parts = {lab: wd for lab, wd in parts.items() if list(wd) == list(fixed)} or {"fixed": fixed}
    if any(sum(wd) != 60 for wd in parts.values()):
        raise ValueError("partition widths must sum to 60")
    for label, wd in parts.items():
        cuts = np.concatenate([[0], np.cumsum(wd)])
        m = tr.evaluate(model, view, ids, cuts, amp=not a.fp32_eval)
        # floor_w60: MAE_w60 of a perfect channel-level prediction (the channel truth on every cell), the partition's floor
        for key, src in (("mae_w60", "mae_layer"), ("mae_w", "mae_channel"), ("rel_A", "ea_rel"), ("flipped", "swapped"),
                         ("decisiveness", "decisiveness"), ("floor_w60", "floor_layer")):
            per[f"{label}|seed{a.seed}|{key}"] = np.asarray(m[src], dtype=np.float64)
        per[f"{label}|seed{a.seed}|rel_B"] = np.full(len(ids), np.nan)
        rows_out.append(dict(partition=label, widths=" ".join(map(str, wd)), mae_w60=float(np.mean(m["mae_layer"])),
                             mae_w=float(np.mean(m["mae_channel"])), median_abs_rel_EA=float(np.median(np.abs(m["ea_rel"])))))
        log(t0, f"{label:36s} MAE_w60 {rows_out[-1]['mae_w60']:.4f}  MAE_w {rows_out[-1]['mae_w']:.4f}  "
                f"median |E_A rel| {rows_out[-1]['median_abs_rel_EA']:.4f}")
    np.savez(out / "per_event.npz", **per)
    pd.DataFrame(rows_out).to_csv(out / "summary.csv", index=False, float_format="%.6g")
    log(t0, f"written to {out}")


if __name__ == "__main__":
    main()
