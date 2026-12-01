"""Particle issue #3: paired comparison of the trained specialists over seeds and events (hierarchical bootstrap).

Every specialist checkpoint (net3 + new pairs, grouped split) of the listed partitions is evaluated on val_opt (or on the
test split with --split test, once at the end). For two partitions, the difference of the per-layer MAE is resampled in
two levels: the seeds of each partition (with replacement) and then the events (the same events for both). The interval
therefore contains the spread between trainings as well as the event sample.

    python lib/scripts/readout_compare.py [--dataset combined_20k_v3_coords] [--split val] [--threshold-mip 0]
"""

import argparse
import importlib.util
import json
import sys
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

spec = importlib.util.spec_from_file_location("rm", HERE.parent / "readout_models.py")
rm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rm)
L = 60


def candidates(W_tv, profile):
    out = {"every layer (C = 60)": np.arange(L + 1), "oracle optimum (DP)": pt.optimal_partitions(W_tv, L, 13)[13][1],
           "optimum, widths 2/3/8 (B)": pt.optimal_partitions(W_tv, L, 13, allowed_widths={2, 3, 8})[13][1],
           "equal energy quantiles": pt.equal_quantiles(profile / profile.sum(), 13), "near uniform": pt.near_uniform(L, 13),
           "ePIC readout, 7 segments": pt.cuts_from_widths([5, 5, 10, 10, 10, 10, 10])}
    for W in (6, 8, 10, 12, 15, 20, 25):
        out["optimum, widths <= 10 (A)" if W == 10 else f"optimum, widths <= {W}"] = \
            pt.optimal_partitions(W_tv, L, 13, allowed_widths=range(1, W + 1))[13][1]
    return out


@torch.no_grad()
def ensemble(models, store, ids, cuts, batch=64):
    """Per-event metrics of the mean prediction of several models (the same tokens for all of them)."""
    parts = []
    for s in range(0, len(ids), batch):
        tb = store.batch(ids[s:s + batch], cuts)
        ps = []
        for m in models:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ps.append(torch.sigmoid(m(tb, store.pos.float(), store.exists).float()).double())
        # each network labels the two showers arbitrarily (permutation-invariant training): before averaging, turn every
        # member per event to the orientation that agrees best with the first member (no truth is used)
        w = tb["E64"] / tb["E_tot"][tb["tok_b"]]
        zero = lambda: torch.zeros(int(tb["B"]), dtype=torch.float64, device=w.device)  # noqa: E731
        p = ps[0].clone()
        for q in ps[1:]:
            same = zero().index_add_(0, tb["tok_b"], w * (q - ps[0]).abs())
            flip = zero().index_add_(0, tb["tok_b"], w * (1 - q - ps[0]).abs())
            p += torch.where((flip < same)[tb["tok_b"]], 1 - q, q)
        parts.append(tr.event_metrics(p / len(ps), tb))
    return {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}


def hier_boot(a_runs, b_runs, n=2000, seed=0):
    """a_runs, b_runs: lists of per-event arrays (one per seed). Mean difference and 95 % interval."""
    rng = np.random.default_rng(seed)
    A, B = np.stack(a_runs), np.stack(b_runs)
    n_ev = A.shape[1]
    d = np.empty(n)
    for i in range(n):
        sa = A[rng.integers(0, len(A), len(A))].mean(0)
        sb = B[rng.integers(0, len(B), len(B))].mean(0)
        ev = rng.integers(0, n_ev, n_ev)
        d[i] = (sa[ev] - sb[ev]).mean()
    return float(A.mean() - B.mean()), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", default="combined_20k_v3_coords")
    ap.add_argument("--split", choices=("val", "test"), default="val")
    ap.add_argument("--threshold-mip", type=float, default=0.0)
    ap.add_argument("--synth", type=int, default=15000)
    ap.add_argument("--extra", nargs="*", default=[], help="explicit partitions LABEL=w1,w2,... (as given to readout_models.py)")
    a = ap.parse_args()
    name = a.dataset
    c = rm.load_cells(name)
    store = tr.CellStore(c)
    store.threshold = a.threshold_mip * 0.675e-3
    _, sa, sb = sh.event_showers(name)
    ov = np.minimum(c["overlap"], 40)
    split, _ = sh.grouped_split(sa, sb, cls=ov)
    part = 1 if a.split == "val" else 2
    ids = torch.as_tensor(np.flatnonzero(split == part), device="cuda")
    Wm, _, _ = rm.oracle_events(name, c["event_number"])
    W_tv = Wm[split < 2].mean(0)
    cell_tv = (split < 2)[c["ev"]]
    profile = np.bincount(c["k"][cell_tv].astype(np.int64), weights=(c["ea"] + c["eb"])[cell_tv], minlength=L)
    named = candidates(W_tv, profile)
    for spec_ in a.extra:
        lab, ws = spec_.rsplit("=", 1)
        named[lab] = pt.cuts_from_widths([int(x) for x in ws.split(",")])
    sfx = f"_net3_gs_synth{a.synth}" + (f"_thr{a.threshold_mip:g}mip" if a.threshold_mip else "")
    ckdir = rm.CACHE / "readout_models" / name
    runs, rows, ens, per_event = {}, [], {}, {}
    for label, cuts in named.items():
        tag = "spec_" + "".join(ch if ch.isalnum() else "_" for ch in label).strip("_").lower()
        paths = sorted(ckdir.glob(f"{tag}{sfx}_seed*.pt"))
        res, models = [], []
        for p in paths:
            info = json.loads(p.with_suffix(".json").read_text())
            if info.get("max_loss_increase", 0) > 0.05:
                continue
            model = SparseFactorisedSegNet().cuda()
            model.load_state_dict(torch.load(p, map_location="cuda"))
            model.eval()
            m = tr.evaluate(model, store, ids, cuts)
            res.append(m["mae_layer"])
            per_event[p.stem] = np.stack([m["mae_layer"], m["ea_rel"]])
            rows.append(dict(partition=label, widths=" ".join(map(str, np.diff(cuts))), checkpoint=p.name, mae_layer=m["mae_layer"].mean(),
                             ea_abs_median=float(np.nanmedian(np.abs(m["ea_rel"]))), lost=float(np.mean(m["lost"]))))
            models.append(model)
        if len(models) > 1:
            ens[label] = ensemble(models, store, ids, cuts)["mae_layer"]
            print(f"  {label}: ensemble of {len(models)} seeds {ens[label].mean():.4f}", flush=True)
        del models
        torch.cuda.empty_cache()
        if res:
            runs[label] = res
            print(f"{label:28s} {len(res)} seed(s): " + " ".join(f"{r.mean():.4f}" for r in res), flush=True)
    out = rm.RESULTS / f"compare_{name}{sfx}_{a.split}"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "checkpoints.csv", index=False, float_format="%.6g")
    np.savez(out / "per_event.npz", event_number=c["event_number"][ids.cpu().numpy()], overlap_class=ov[ids.cpu().numpy()],
             **per_event)
    comps = []
    for ref in ("every layer (C = 60)", "oracle optimum (DP)"):
        if ref not in runs:
            continue
        for label, res in runs.items():
            if label == ref:
                continue
            d, lo, hi = hier_boot(res, runs[ref])
            comps.append(dict(a=label, b=ref, seeds_a=len(res), seeds_b=len(runs[ref]), mean_diff=d, ci_lo=lo, ci_hi=hi))
            print(f"  {label} - {ref}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}] (seeds {len(res)} vs {len(runs[ref])})")
    pd.DataFrame(comps).to_csv(out / "paired_hierarchical.csv", index=False, float_format="%.6g")
    if ens:
        rng = np.random.default_rng(0)
        er = []
        for ref in ("every layer (C = 60)", "oracle optimum (DP)"):
            if ref not in ens:
                continue
            for label, v in ens.items():
                d = v - ens[ref]
                bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
                er.append(dict(a=label, b=ref, ensemble_a=v.mean(), ensemble_b=ens[ref].mean(), mean_diff=d.mean(),
                               ci_lo=np.quantile(bs, 0.025), ci_hi=np.quantile(bs, 0.975)))
        pd.DataFrame(er).to_csv(out / "paired_ensemble.csv", index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
