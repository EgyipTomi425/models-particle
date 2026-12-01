"""Particle issue #3: segmentation networks per partition on A+B pairs over the full 0-80 GeV/c range.

The combined datasets cover 0-20 GeV/c, and the oracle optimum moves with the momentum range
(scripts/readout_oracle_pairs.py). Here the networks are trained and evaluated on pairs built from the single showers of
the 2M-event sample (scripts/readout_single_cells.py), split by shower with the split of scripts/readout_energy.py:
- training: 30 000 new pairs of training showers per epoch (a random partner or one of the 64 nearest by centroid);
- val_opt: fixed pairs of val_opt showers, 1000 per cell-Jaccard class J = 0, (0, 0.1], (0.1, 0.2], (0.2, 0.3]
  (the classes of the combined files: overlap = 10 * ceil(10 J));
- test: the same from the test showers, evaluated only with --test.
Both showers stay at their simulated positions. The metric is the per-layer MAE of lib/readout/train.py on merged cells.

    python lib/scripts/readout_models_pairs.py [--partitions every dp34 pairs_opt w15 uniform] [--seeds 1]
"""

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))

from lib.readout import partitions as pt  # noqa: E402
from lib.readout import showers as sh  # noqa: E402
from lib.readout import train as tr  # noqa: E402
from lib.readout.net3 import SparseFactorisedSegNet  # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, HERE.parent / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ren = load("ren", "readout_energy.py")
rm = load("rm", "readout_models.py")
CACHE, RESULTS = rm.CACHE, rm.RESULTS
L = 60
J_CLASSES = (("0", 0.0, 0.0), ("10", 0.0, 0.1), ("20", 0.1, 0.2), ("30", 0.2, 0.3))
P_BINS = (0, 20, 40, 80.01)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Merged:
    """Evaluation view of a PairStore: rows of the same cell summed, as in the combined datasets."""

    def __init__(self, store):
        self.s, self.pos, self.exists = store, store.pos, store.exists

    def batch(self, ids, cuts):
        return self.s.batch(ids, cuts, merge=True)


def fixed_pairs(store, showers, rng, per_class, n_cand=400_000):
    """Pairs of the given showers with `per_class` pairs in each cell-Jaccard class."""
    pool = torch.as_tensor(showers, device=store.dev)
    cen = store.centroid[pool]
    nn = []
    for s in range(0, len(pool), 4096):
        d = torch.cdist(cen[s:s + 4096], cen)
        d[torch.arange(d.shape[0], device=store.dev), torch.arange(s, s + d.shape[0], device=store.dev)] = float("inf")
        nn.append(d.topk(64, largest=False).indices)
    nn = torch.cat(nn).cpu().numpy()
    i = rng.integers(len(showers), size=n_cand)
    j = np.where(rng.random(n_cand) < 0.8, nn[i, rng.integers(64, size=n_cand)], rng.integers(len(showers), size=n_cand))
    keep = i != j
    pr = np.unique(np.sort(np.stack([showers[i[keep]], showers[j[keep]]], 1), 1), axis=0)
    J = sh.cell_jaccard(store, torch.as_tensor(pr, device=store.dev)).cpu().numpy()
    out, cls, counts = [], [], {}
    for cname, lo, hi in J_CLASSES:
        m = np.flatnonzero((J == 0) if cname == "0" else ((J > lo) & (J <= hi)))
        take = m[rng.permutation(len(m))[:per_class]]
        counts[cname] = (int(len(m)), int(len(take)))
        out.append(pr[take])
        cls.append(np.full(len(take), int(cname)))
    pairs = np.concatenate(out)
    flip = rng.random(len(pairs)) < 0.5
    pairs[flip] = pairs[flip][:, ::-1]
    return pairs, np.concatenate(cls), counts


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--particle", default="proton")
    ap.add_argument("--keep", default="0.05")
    ap.add_argument("--synth", type=int, default=30000)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--per-class", type=int, default=1000)
    ap.add_argument("--partitions", nargs="*", default=["every", "dp34", "pairs_opt", "w15", "uniform"])
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--extra", nargs="*", default=[], help="explicit partitions LABEL=w1,w2,... (widths summing to 60)")
    a = ap.parse_args()
    out = RESULTS / f"models_pairs_{a.particle}_0_80"
    out.mkdir(parents=True, exist_ok=True)
    ckpt = CACHE / "readout_models" / f"pairs_{a.particle}_0_80"
    ckpt.mkdir(parents=True, exist_ok=True)
    d = dict(np.load(CACHE / f"readout_single_{a.particle}_k{a.keep}.npz"))
    split = ren.split_of(d["event_number"])
    shw = {s: np.flatnonzero(split == i) for i, s in enumerate(("train", "val", "test"))}
    store = sh.PairStore(d["ptr"], d["ix"], d["iy"], d["k"], d["e"], d["pos"], d["exists"], shw["train"],
                         np.zeros((0, 2), np.int64), a.synth)
    rng = np.random.default_rng(7)
    evals = {}
    for part in ("val", "test"):
        pairs, cls, counts = fixed_pairs(store, shw[part], rng, a.per_class)
        evals[part] = (pairs, cls)
        log(f"{part} pairs: {len(pairs)} ({counts})")
    np.savez(out / "eval_pairs.npz", val=evals["val"][0], val_class=evals["val"][1], test=evals["test"][0], test_class=evals["test"][1])
    # partitions
    rp = pd.read_csv(RESULTS / f"oracle_pairs_{a.particle}" / "ranges.csv").set_index("range")
    comb = np.load(CACHE / "readout_combined_20k_v3_coords.npz")["Wm"].mean(0)
    w = lambda s: pt.cuts_from_widths([int(x) for x in s.split()])  # noqa: E731
    named_all = {
        "every": ("every layer (C = 60)", np.arange(L + 1)),
        "dp34": ("optimum of the combined 0-20 GeV set", pt.optimal_partitions(comb, L, 13)[13][1]),
        "pairs_opt": ("optimum of 0-80 GeV pairs", w(rp.loc["0-80", "opt13_widths"])),
        "w15": ("optimum of 0-80 GeV pairs, widths <= 15", w(rp.loc["0-80", "widths W<=15"])),
        "w10": ("optimum of 0-80 GeV pairs, widths <= 10", w(rp.loc["0-80", "widths W<=10"])),
        "uniform": ("near uniform", pt.near_uniform(L, 13)),
        "epic7": ("ePIC readout, 7 segments", pt.cuts_from_widths([5, 5, 10, 10, 10, 10, 10])),
    }
    named = dict(named_all[k] for k in a.partitions)
    for spec_ in a.extra:
        lab, ws = spec_.rsplit("=", 1)
        named[lab] = pt.cuts_from_widths([int(x) for x in ws.split(",")])
    for label, cuts in named.items():
        log(f"  {label:42s} widths {np.diff(cuts).tolist()}")
    ev_part = "test" if a.test else "val"                      # the test pairs only with --test, once, without training
    if a.test:
        out = out.with_name(out.name + "_test")
        out.mkdir(parents=True, exist_ok=True)
    val_store = sh.PairStore(d["ptr"], d["ix"], d["iy"], d["k"], d["e"], d["pos"], d["exists"], shw[ev_part][:2],
                             evals[ev_part][0], 0, k_near=1)
    val_view = Merged(val_store)
    val_ids = torch.arange(len(evals[ev_part][0]), device="cuda")
    pv = np.maximum(d["momentum"][evals[ev_part][0][:, 0]], d["momentum"][evals[ev_part][0][:, 1]])
    rows, per_event = [], {}
    for label, cuts in named.items():
        tag = "".join(ch if ch.isalnum() else "_" for ch in label).strip("_").lower()
        for seed in range(a.seeds):
            path = ckpt / f"{tag}_synth{a.synth}_seed{seed}.pt"
            model = SparseFactorisedSegNet().cuda()
            if path.exists():
                model.load_state_dict(torch.load(path, map_location="cuda"))
                info = json.loads(path.with_suffix(".json").read_text())
            elif a.test:
                continue
            else:
                torch.manual_seed(1000 + seed)
                log(f"training {label}, seed {seed}")
                t0 = time.time()
                hist = tr.train(model, store, torch.arange(a.synth, device="cuda"), lambda r, cuts=cuts: cuts,
                                epochs=a.epochs, seed=seed, log=log)
                info = {"loss_per_epoch": hist, "seconds": time.time() - t0, "max_loss_increase": float(max(np.diff(hist), default=0))}
                torch.save(model.state_dict(), path)
                path.with_suffix(".json").write_text(json.dumps(info))
            model.eval()
            m = tr.evaluate(model, val_view, val_ids, cuts)
            per_event[(label, seed)] = m
            cls = evals[ev_part][1]
            row = dict(partition=label, seed=seed, C=len(cuts) - 1, widths=" ".join(map(str, np.diff(cuts))),
                       unstable=info["max_loss_increase"] > 0.05, **rm.summarise(m),
                       **{f"mae_layer_J{c}": m["mae_layer"][cls == int(c)].mean() for c, _, _ in J_CLASSES},
                       **{f"mae_layer_p{lo:.0f}_{hi:.0f}": m["mae_layer"][(pv >= lo) & (pv < hi)].mean()
                          for lo, hi in zip(P_BINS[:-1], P_BINS[1:])})
            rows.append(row)
            log(f"  {label:42s} seed {seed}: per-layer MAE {row['mae_layer']:.4f} (J classes "
                + " ".join(f"{row[f'mae_layer_J{c}']:.3f}" for c, _, _ in J_CLASSES) + "; max p bins "
                + " ".join(f"{row[f'mae_layer_p{lo:.0f}_{hi:.0f}']:.3f}" for lo, hi in zip(P_BINS[:-1], P_BINS[1:]))
                + f"), floor {row['floor_layer']:.4f}")
            del model
            torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(out / "specialists_val.csv", index=False, float_format="%.6g")
    comps = []
    avg = lambda label: np.mean([per_event[(label, s)]["mae_layer"] for s in range(a.seeds) if (label, s) in per_event], axis=0)  # noqa: E731
    labels = [x for x in named if any((x, s) in per_event for s in range(a.seeds))]
    for i, x in enumerate(labels):
        for y in labels[i + 1:]:
            dd, lo, hi = rm.paired(avg(x), avg(y))
            comps.append(dict(a=x, b=y, mean_diff=dd, ci_lo=lo, ci_hi=hi))
            log(f"  {x} - {y}: {dd:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    pd.DataFrame(comps).to_csv(out / "paired_val.csv", index=False, float_format="%.6g")
    (out / "summary.json").write_text(json.dumps(dict(showers={k: int(len(v)) for k, v in shw.items()}, synth=a.synth,
                                                      epochs=a.epochs, seeds=a.seeds), indent=1))
    log(f"written to {out}")


if __name__ == "__main__":
    main()
