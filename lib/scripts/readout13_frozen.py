"""Particle issue #3, phase I: frozen old models on the readout of candidate partitions (Uniform Broadcast).

For every partition, the pairs of one split (val = val_opt for the search, test once at the end) go through the
readout of lib/pairgen/readout.py: channel sums per tower, broadcast back to 60 layers, then the model's own
transformations. The retrained old models (lib/scripts/retrain_old_models.py, no contribution time) predict on it
without any retraining.

Segmentation (FractionResUNet3D, absolute frame, merged cells). Per hit, the prediction of its voxel is taken.
Per channel cell (tower x channel), the mean over the cell's broadcast hits; with C = 60 the cells are the original
cells. Per event, in the orientation that fits better, as the networks label A and B arbitrarily (issue section
3.1):
- MAE_w = sum_cells E_chan |f_hat - f_true| / E_tot (the issue's metric; its truth is the channel average, so it gets
  easier as channels merge A and B);
- MAE_w60: the channel prediction on every original cell of the channel against the per-cell truth, which is the
  same for every partition, so the mixing caused by the channels counts as error;
- the reconstructed shower energies E_A_hat = sum f_hat E_chan and E_B_hat, relative to the truth;
- the decisiveness <|2 f_hat - 1|>, energy-weighted.
Every event also carries its momenta, the distance D of the A and B energy centroids and the control flag: no tower
shared by A and B, so no partition can mix anything (issue section 3.3).

Angle and energy models (single particles, perfect segmentation assumed): every particle's own cells go through the
same readout; the lib's validation metrics are reported.

    python lib/scripts/readout13_frozen.py --split val [--partitions shortlist] [--models seg_absolute angle_absolute energy_absolute]
Output: lib/readout/results/readout13/<set>/frozen_<split>/ (per_event.npz, summary.csv, models.csv)
"""

import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lib import registry  # noqa: E402
from lib.common.pipeline import read_checkpoint  # noqa: E402
from lib.common.utils import apply_overrides, get_device  # noqa: E402
from lib.pairgen import readout as ro  # noqa: E402
from lib.readout import partitions as pt  # noqa: E402

LIB = Path(__file__).resolve().parents[1]
RES = LIB / "readout" / "results" / "readout13"


def log(t0, msg):
    print(f"[{time.time() - t0:7.1f} s] {msg}", flush=True)


def load_eval(set_name, split, limit, seed):
    """The pairs of the split plus 16 train pairs (the old pipelines look at a few training events even when only
    evaluating; their statistics come from the checkpoint). Train pairs come first (smaller pair ids)."""
    Pt, ct, A, B = ro.side_cells(set_name, ("train",), limit=16, seed=seed)
    Pe, ce, _, _ = ro.side_cells(set_name, (split,), limit=limit, seed=seed)
    P = pd.concat([Pt, Pe], ignore_index=True)
    cells = {s: {k: np.concatenate([ct[s][k], ce[s][k] + (len(Pt) if k == "owner" else 0)]) for k in ct[s]} for s in "AB"}
    return P, cells, A, B, len(Pt)


def event_info(P, cells, A, n_train):
    """Per eval event: p_A, p_B, D (mm, energy centroids in x-y), E_A, E_B, control (no shared tower)."""
    n = len(P)
    pos = A["pos"]
    info = {}
    towers = {}
    for s in "AB":
        c = cells[s]
        x = pos[0][c["ix"], c["iy"]].astype(np.float64)
        y = pos[1][c["ix"], c["iy"]].astype(np.float64)
        E = np.bincount(c["owner"], c["e"], minlength=n)
        info[f"E_{s}"] = E
        info[f"cx_{s}"] = np.bincount(c["owner"], c["e"] * x, minlength=n) / E
        info[f"cy_{s}"] = np.bincount(c["owner"], c["e"] * y, minlength=n) / E
        towers[s] = np.unique(c["owner"] * (1 << 14) + c["ix"] * 128 + c["iy"])
    shared = np.intersect1d(towers["A"], towers["B"]) >> 14
    control = np.ones(n, bool)
    control[shared] = False
    out = pd.DataFrame(dict(pair=P["pair"].to_numpy(), p_A=P["momentum_a"].to_numpy(), p_B=P["momentum_b"].to_numpy(),
                            overlap=P["overlap"].to_numpy(), E_A=info["E_A"], E_B=info["E_B"],
                            D=np.hypot(info["cx_A"] - info["cx_B"], info["cy_A"] - info["cy_B"]), control=control))
    return out.iloc[n_train:].reset_index(drop=True)


@torch.no_grad()
def predict_hits(pipe, ids, bs=64):
    """Per hit of the pipeline's table, the predicted A fraction of its voxel (NaN for hits of other events)."""
    t = pipe.table
    out = np.full(len(t.energy), np.nan, np.float32)
    pipe.model.eval()
    ix, iy, iz = (torch.as_tensor(v, device=pipe.device) for v in (t.ix, t.iy, t.iz))
    for batch in pipe.voxels.batches(ids, bs, False, 0):
        x, _, _, _, _ = batch.dense(pipe.coord_grids, pipe.energy_mean, pipe.energy_std)
        with torch.autocast(device_type=pipe.device.type, dtype=torch.float16, enabled=pipe.amp):
            logits, _ = pipe.model(x)
        pred = torch.sigmoid(logits.float())[:, 0]
        n = t.end_idx[batch.ids] - t.start_idx[batch.ids]
        rows = np.repeat(t.start_idx[batch.ids], n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
        b = torch.as_tensor(np.repeat(np.arange(len(batch.ids)), n), device=pipe.device)
        r = torch.as_tensor(rows, device=pipe.device)
        out[rows] = pred[b, ix[r], iy[r], iz[r]].cpu().numpy()
    return out


def channel_metrics(m, fhat, owners, n_owner, m60=None, chan_of_layer=None):
    """Per event (owner) metrics of issue section 3.1 from the per-row predictions of readout_merged rows m."""
    cell = m["cell"]
    ok = ~np.isnan(fhat)
    n_cell = len(m["c_EA"])
    s = np.bincount(cell[ok], fhat[ok], minlength=n_cell)
    cnt = np.bincount(cell[ok], minlength=n_cell)
    f_hat = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
    E = m["c_EA"] + m["c_EB"]
    f_true = m["c_EA"] / E
    o = m["c_owner"]
    sel = cnt > 0
    E_tot = np.bincount(o[sel], E[sel], minlength=n_owner)
    e1 = np.bincount(o[sel], (E * np.abs(f_hat - f_true))[sel], minlength=n_owner)
    e2 = np.bincount(o[sel], (E * np.abs(1 - f_hat - f_true))[sel], minlength=n_owner)
    flip = e2 < e1
    fo = np.where(flip[o], 1 - f_hat, f_hat)
    EA_hat = np.bincount(o[sel], (fo * E)[sel], minlength=n_owner)
    EA = np.bincount(o[sel], m["c_EA"][sel], minlength=n_owner)
    EB = E_tot - EA
    dec = np.bincount(o[sel], (E * np.abs(2 * f_hat - 1))[sel], minlength=n_owner) / E_tot
    res = dict(mae_w=np.minimum(e1, e2) / E_tot, rel_A=EA_hat / EA - 1, rel_B=(E_tot - EA_hat) / EB - 1, decisiveness=dec,
               flipped=flip.astype(np.float64))
    if m60 is not None:
        # the channel prediction applied to every original (60-layer) cell of the channel, against the per-cell truth.
        # Unlike MAE_w, the truth does not change with the partition: merged A and B cells get one prediction, so the
        # mixing a channel causes counts as error (as in the oracle), on top of the model's own error.
        key_c = (m["c_owner"] << 20) | (m["c_tower"] << 6) | m["c_chan"]
        key_60 = (m60["c_owner"] << 20) | (m60["c_tower"] << 6) | chan_of_layer[m60["c_chan"]]
        idx = np.searchsorted(key_c, key_60)
        if not np.array_equal(key_c[np.minimum(idx, len(key_c) - 1)], key_60):
            raise RuntimeError("a 60-layer cell without its channel cell")
        f60 = f_hat[idx]
        E60 = m60["c_EA"] + m60["c_EB"]
        t60 = m60["c_EA"] / E60
        o60 = m60["c_owner"]
        ok60 = ~np.isnan(f60)
        g1 = np.bincount(o60[ok60], (E60 * np.abs(f60 - t60))[ok60], minlength=n_owner)
        g2 = np.bincount(o60[ok60], (E60 * np.abs(1 - f60 - t60))[ok60], minlength=n_owner)
        T60 = np.bincount(o60[ok60], E60[ok60], minlength=n_owner)
        res["mae_w60"] = np.minimum(g1, g2) / T60
    return {k: v[owners] for k, v in res.items()}


def checkpoints(set_name, task, frame, seeds):
    base = LIB / "cache" / "retrained" / set_name
    out = []
    for s in seeds:
        p = base / f"{task}_{frame}_seed{s}" / f"{task}_{frame}.pth"
        if p.exists():
            out.append((s, p))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", default="pp_k0.2")
    ap.add_argument("--split", choices=("val", "test"), default="val")
    ap.add_argument("--partitions", default="shortlist", help="'shortlist' or LABEL=w1,w2,... entries separated by ';'")
    ap.add_argument("--models", nargs="*", default=["segmentation_absolute"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ckpt-set", default=None, help="checkpoint folder name (default: the set)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-reference", action="store_true", help="skip the 60-layer reference (searches)")
    ap.add_argument("--save-reference-cells", action="store_true",
                    help="also save the per-cell predictions of the 60-layer reference (~1.9 GB per seed; only for checks)")
    ap.add_argument("--broadcast", choices=("uniform", "profile"), default="uniform",
                    help="uniform: the issue's Uniform Broadcast; profile: by the train-mean depth profile (robustness)")
    a = ap.parse_args()
    t0 = time.time()
    device = get_device()
    out = RES / a.set / f"frozen_{a.split}{a.tag}"
    out.mkdir(parents=True, exist_ok=True)
    parts = {} if a.no_reference else {"60 layers (reference)": ro.IDENTITY}
    if a.partitions == "shortlist":
        sl = pd.read_csv(RES / a.set / "shortlist.csv")
        for r in sl.itertuples():
            parts[r.name] = pt.cuts_from_widths([int(w) for w in r.widths.split()])
    else:
        for spec_ in a.partitions.split(";"):
            lab, ws = spec_.rsplit("=", 1)
            parts[lab] = pt.cuts_from_widths([int(w) for w in ws.split(",")])
    P, cells, A, B, n_tr = load_eval(a.set, a.split, a.limit, 0)
    m60 = ro.readout_merged(cells, ro.IDENTITY)            # the original cells (per-cell truth)
    owners = np.arange(n_tr, len(P))
    info = event_info(P, cells, A, n_tr)
    log(t0, f"{len(owners):,} {a.split} pairs; control events {info.control.mean():.3f}")
    per_event = {"pair": info.pair.to_numpy(), "p_A": info.p_A.to_numpy(), "p_B": info.p_B.to_numpy(),
                 "D": info.D.to_numpy(), "control": info.control.to_numpy(), "overlap": info.overlap.to_numpy()}
    rows, model_rows, per_particle = [], [], {}
    ck_set = a.ckpt_set or a.set
    for label, cuts in parts.items():
        widths = " ".join(map(str, np.diff(cuts)))
        for key in a.models:
            task, frame = key.split("_")
            cks = checkpoints(ck_set, task, frame, a.seeds)
            if not cks:
                log(t0, f"no checkpoints for {key}")
                continue
            package = registry.package(task)
            # USE_TTA_FINAL_EVAL off: only the plain predictions are used here; the 8x test-time augmentation of the
            # lib's validate() made one angle evaluation take ~23 min instead of ~3 min
            apply_overrides(package.config, {"SEPARATE_SHARED_HITS": False, "USE_TTA_FINAL_EVAL": False})
            if task == "segmentation" and frame == "absolute":
                if a.broadcast == "profile":
                    from lib.pairgen import readout_var as rv
                    prof = np.load(RES / a.set / "oracle_train.npz")["profile"]
                    m = rv.readout_merged_w(cells, cuts, prof)
                else:
                    m = ro.readout_merged(cells, cuts)
                df = ro.table(P, m, A, B, "merged", as_val=(a.split,))
                e_in = np.bincount(m["owner"], m["energy"], minlength=len(P))
                e_ref = info.E_A.to_numpy() + info.E_B.to_numpy()
                assert np.allclose(e_in[owners], e_ref, rtol=1e-9), "energy conservation"
            else:
                sr = {s: ro.readout_side(cells[s], cuts) for s in "AB"}
                df = ro.table(P, None, A, B, "separate", frame=frame, side_rows=sr, as_val=(a.split,))
            # the pipeline normalises with the statistics of the checkpoint it was built with; seeds whose checkpoints
            # carry other statistics (e.g. hit_scale) get their own pipeline, so every seed sees its own normalisation
            stat_keys = ("coord_stats", "hit_scale", "energy_stats")
            sig = lambda meta: json.dumps({k: meta.get(k) for k in stat_keys}, default=str, sort_keys=True)  # noqa: E731
            pipe, pipe_sig = None, None
            for seed, path in cks:
                state, meta = read_checkpoint(str(path))
                if pipe is None or sig(meta) != pipe_sig:
                    del pipe
                    gc.collect()
                    torch.cuda.empty_cache()
                    pipe = package.Pipeline(df, device, str(path), str(out / "tmp"), train=False, coord_system=frame)
                    pipe_sig = sig(meta)
                pipe.model.load_state_dict(state)
                if task == "segmentation" and frame == "absolute":
                    fhat = predict_hits(pipe, pipe.val_ids)
                    res = channel_metrics(m, fhat, owners, len(P), m60=m60, chan_of_layer=ro.channel_of(cuts))
                    if label == "60 layers (reference)" and a.save_reference_cells:   # per-cell predictions (~1.9 GB) for
                        # offline checks (readout13_metric_check.py reads frozen_val_v2_s0_g0)
                        np.savez(out / f"reference_cells_seed{seed}.npz", owner=m["c_owner"], tower=m["c_tower"], k=m["c_chan"],
                                 EA=m["c_EA"], EB=m["c_EB"], fhat=np.bincount(m["cell"], np.nan_to_num(fhat), minlength=len(m["c_EA"])),
                                 pair=P["pair"].to_numpy(), n_train=n_tr)
                    for k, v in res.items():
                        per_event[f"{label}|seed{seed}|{k}"] = v
                    rows.append(dict(partition=label, widths=widths, seed=seed, mae_w=np.nanmean(res["mae_w"]),
                                     mae_w60=np.nanmean(res["mae_w60"]),
                                     mae_w_control=np.nanmean(res["mae_w"][info.control.to_numpy()]),
                                     median_abs_rel_EA=np.nanmedian(np.abs(res["rel_A"])), bias_EA=np.nanmean(res["rel_A"]),
                                     decisiveness=np.nanmean(res["decisiveness"])))
                    log(t0, f"{label:40s} seed {seed}: MAE_w {rows[-1]['mae_w']:.4f} (control {rows[-1]['mae_w_control']:.4f}), "
                            f"MAE_w60 {rows[-1]['mae_w60']:.4f}, "
                            f"median |E_A rel| {rows[-1]['median_abs_rel_EA']:.4f}, bias {rows[-1]['bias_EA']:+.4f}")
                else:
                    pipe.best_source = "loaded_checkpoint"
                    met = pipe.validate()
                    met = {k: v for k, v in met.items() if isinstance(v, (int, float, np.floating))}
                    # per particle (plain prediction, no TTA): the relative momentum error or the theta error in mrad
                    ids, pred = pipe.val_order, np.asarray(pipe.val_pred, np.float64).reshape(-1)
                    tab = pipe.table
                    truth = tab.momentum[ids] if task == "energy" else tab.theta[ids]
                    err = pred / truth - 1 if task == "energy" else (pred - truth) * 1e3
                    pkey = f"{label}|{key}|seed{seed}"
                    per_particle[pkey + "|err"] = err
                    per_particle.setdefault(f"{key}|event", tab.particle_event_number[ids])
                    per_particle.setdefault(f"{key}|is_b", tab.particle_is_b[ids])
                    per_particle.setdefault(f"{key}|truth", truth)
                    q16, q50, q84 = np.quantile(err, [0.16, 0.5, 0.84])
                    extra = dict(sigma68=(q84 - q16) / 2, median=q50, mean=float(err.mean()), mean_abs=float(np.abs(err).mean()))
                    if task == "energy":
                        for lo, hi in ((0, 10), (10, 40), (40, 80.01)):
                            sel = (truth >= lo) & (truth < hi)
                            a16, a84 = np.quantile(err[sel], [0.16, 0.84])
                            extra[f"sigma68_p{lo}_{hi:g}"] = (a84 - a16) / 2
                    model_rows.append(dict(partition=label, widths=widths, model=key, seed=seed, **extra,
                                           **{f"lib_{k}": v for k, v in met.items()}))
                    log(t0, f"{label:40s} {key} seed {seed}: sigma68 {extra['sigma68']:.4g} ({'relative' if task == 'energy' else 'mrad'}), "
                            f"median {extra['median']:+.4g}")
            del pipe, df
            gc.collect()
            torch.cuda.empty_cache()
        if rows:
            pd.DataFrame(rows).to_csv(out / "summary.csv", index=False, float_format="%.6g")
            np.savez(out / "per_event.npz", **per_event)
        if model_rows:
            pd.DataFrame(model_rows).to_csv(out / "models.csv", index=False, float_format="%.6g")
            np.savez(out / "per_particle.npz", **per_particle)
    log(t0, f"written to {out}")


if __name__ == "__main__":
    main()
