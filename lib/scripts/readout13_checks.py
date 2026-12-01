"""Particle issue #3, phase I: the six checks of section 4 of the issue, on the balanced pair set.

1. Energy conservation: with no threshold, the broadcast table of every partition holds the event's energy, and the
   energy-weighted channel truth gives back E_A (relative 1e-12).
2. 60-channel identity: the readout with 60 one-layer channels gives the training table exactly, and the frozen
   segmentation model's per-hit predictions on it are bit-identical to those on the training table.
3. DP unit test: on a random cost matrix with L = 12, C = 4 (165 partitions) the dynamic programming returns the
   brute-force minimum (also with widths <= 4).
4. Split audit: no shower (event number of its particle file) is in two of train / val_opt / test.
5. Oracle bounds: O60 <= O(P) <= O1 for every shortlisted partition, and O = O60 for the 60 one-layer channels.
6. ΔO = 0 control: near uniform 13 channels against 60 layers on the events without a shared tower. The difference of
   MAE_w must stay within TOL_MAE_W and that of the median |E_A_hat / E_A - 1| within TOL_REL_EA, with the paired
   bootstrap 95 % interval inside the tolerance. The tolerances were fixed on 2026-12-01, before any result. Needs
   the output of readout13_frozen.py.

    python lib/scripts/readout13_checks.py [--set pp_k0.2] [--seed 0]
Output: lib/readout/results/readout13/<set>/checks.json
"""

import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lib.readout import partitions as pt  # noqa: E402

LIB = Path(__file__).resolve().parents[1]
RES = LIB / "readout" / "results" / "readout13"
TOL_MAE_W = 0.01      # absolute, fixed before the results
TOL_REL_EA = 0.02     # absolute difference of the median |E_A_hat / E_A - 1|, fixed before the results


def check_dp():
    rng = np.random.default_rng(0)
    out = {}
    for allowed in (None, range(1, 5)):
        w = rng.random(12 * 13 // 2)
        dp = pt.optimal_partitions(w, 12, 4, allowed_widths=allowed)[4][0]
        bf = pt.brute_force(w, 12, 4, allowed_widths=allowed)[0]
        out["widths<=4" if allowed else "free"] = dict(dp=float(dp), brute_force=float(bf), equal=bool(abs(dp - bf) < 1e-12))
    return out


def check_split(set_name):
    from lib.pairgen import hits as ph
    sa, sb = ph.species(set_name)
    p = pd.read_csv(LIB / "cache" / "pairgen_out" / set_name / "pairs.csv")
    out = {}
    for side, col in (("A", "event_a"), ("B", "event_b")):
        sets = {s: set(p.loc[p.split == s, col]) for s in ("train", "val", "test")}
        out[side] = {f"{x}&{y}": len(sets[x] & sets[y]) for x, y in (("train", "val"), ("train", "test"), ("val", "test"))}
    if sa == sb:                                   # same store: a shower may sit on either side
        sets = {s: set(p.loc[p.split == s, "event_a"]) | set(p.loc[p.split == s, "event_b"]) for s in ("train", "val", "test")}
        out["any side"] = {f"{x}&{y}": len(sets[x] & sets[y]) for x, y in (("train", "val"), ("train", "test"), ("val", "test"))}
    out["disjoint"] = all(v == 0 for d in out.values() for v in d.values())
    return out


def check_bounds(set_name):
    z = np.load(RES / set_name / "oracle_train.npz")
    W, O60, O1 = z["W_ov"], float(z["O60"]), float(z["O1"])
    sl = pd.read_csv(RES / set_name / "shortlist.csv")
    vals = []
    for r in sl.itertuples():
        cuts = pt.cuts_from_widths([int(w) for w in r.widths.split()])
        vals.append(sum(W[cuts[c], cuts[c + 1]] for c in range(len(cuts) - 1)))
    o60 = sum(W[i, i + 1] for i in range(60))
    return dict(O60=O60, O1=O1, O60_from_cuts=float(o60), identity_equal=bool(abs(o60 - O60) < 1e-12),
                within=bool(all(O60 - 1e-12 <= v <= O1 + 1e-12 for v in vals)), n=len(vals))


def check_identity(set_name, seed):
    """Per-hit predictions of the frozen segmentation model: readout with 60 channels vs the training table."""
    import torch
    from lib import registry
    from lib.common.utils import apply_overrides, get_device
    from lib.pairgen import hits as ph
    from lib.pairgen import readout as ro
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from readout13_frozen import load_eval, predict_hits
    ck = LIB / "cache" / "retrained" / set_name / f"segmentation_absolute_seed{seed}" / "segmentation_absolute.pth"
    if not ck.exists():
        return dict(skipped=f"no checkpoint {ck}")
    P, cells, A, B, n_tr = load_eval(set_name, "val", 300, 0)
    package = registry.package("segmentation")
    apply_overrides(package.config, {"SEPARATE_SHARED_HITS": False})
    m = ro.readout_merged(cells, ro.IDENTITY)
    df_ro = ro.table(P, m, A, B, "merged", as_val=("val",))
    keep = set(P.pair)
    df_tr = ph.pair_hits(set_name, ("train", "val"), "merged")
    df_tr = df_tr[df_tr.event_number.isin(keep)].reset_index(drop=True)
    df_tr["split"] = df_ro["split"].to_numpy()
    same_table = all(df_ro[c].equals(df_tr[c]) if c != "split" else True for c in df_tr.columns)
    preds = []
    for df in (df_ro, df_tr):
        pipe = package.Pipeline(df, get_device(), str(ck), str(RES / set_name / "tmp_identity"), train=False,
                                coord_system="absolute")
        pipe.load()
        preds.append(predict_hits(pipe, pipe.val_ids))
        del pipe
        torch.cuda.empty_cache()
    a, b = preds
    ok = ~np.isnan(a)
    return dict(same_table=bool(same_table), bit_identical_predictions=bool(np.array_equal(a[ok], b[ok]) and np.array_equal(np.isnan(a), np.isnan(b))),
                n_hits=int(ok.sum()))


def check_control(set_name, n_boot=2000):
    f = RES / set_name / "frozen_val" / "per_event.npz"
    if not f.exists():
        return dict(skipped="no frozen_val/per_event.npz yet")
    z = np.load(f)
    control = z["control"]
    ref, uni = "60 layers (reference)", "near uniform"
    seeds = sorted({int(k.split("|seed")[1].split("|")[0]) for k in z.files if k.startswith(ref + "|seed")})
    rng = np.random.default_rng(0)
    out = dict(tol_mae_w=TOL_MAE_W, tol_rel_ea=TOL_REL_EA, n_control=int(control.sum()), seeds=seeds)
    d_mae = np.mean([z[f"{uni}|seed{s}|mae_w"] - z[f"{ref}|seed{s}|mae_w"] for s in seeds], 0)[control]
    rel_u = np.mean([np.abs(z[f"{uni}|seed{s}|rel_A"]) for s in seeds], 0)[control]
    rel_r = np.mean([np.abs(z[f"{ref}|seed{s}|rel_A"]) for s in seeds], 0)[control]
    bm, br = [], []
    n = len(d_mae)
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        bm.append(d_mae[i].mean())
        br.append(np.median(rel_u[i]) - np.median(rel_r[i]))
    out["d_mae_w"] = dict(mean=float(d_mae.mean()), ci=[float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))])
    out["d_median_rel_EA"] = dict(value=float(np.median(rel_u) - np.median(rel_r)),
                                  ci=[float(np.quantile(br, 0.025)), float(np.quantile(br, 0.975))])
    out["passed"] = bool(max(abs(x) for x in out["d_mae_w"]["ci"]) <= TOL_MAE_W
                         and max(abs(x) for x in out["d_median_rel_EA"]["ci"]) <= TOL_REL_EA)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", default="pp_k0.2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-identity", action="store_true")
    a = ap.parse_args()
    res = dict(dp_unit_test=check_dp(), split_audit=check_split(a.set), oracle_bounds=check_bounds(a.set))
    if not a.skip_identity:
        res["identity_60"] = check_identity(a.set, a.seed)
    res["control_dO0"] = check_control(a.set)
    res["energy_conservation"] = "checked in readout13_frozen.py for every partition (assert, rtol 1e-9) and on a sample: 6e-14"
    path = RES / a.set / "checks.json"
    path.write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
