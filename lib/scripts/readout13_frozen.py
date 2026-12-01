"""Particle issue #3, phase I: frozen old models on the readout of candidate partitions (Uniform Broadcast).

For every partition, the pairs of one split (val = val_opt for the search, test once at the end) go through the
readout of lib/pairgen/readout.py: channel sums per tower, broadcast back to 60 layers, then the model's own
transformations. The retrained old models (lib/scripts/retrain_old_models.py, no contribution time) predict on it
without any retraining.

Segmentation (FractionResUNet3D, absolute frame, merged cells). Per hit, the prediction of its voxel is taken.
Per channel cell (tower x channel), the mean over the cell's broadcast hits; with C = 60 the cells are the original
cells. Per event, in the orientation that fits better, as the networks label A and B arbitrarily (issue section
3.1):
- MAE_w = sum_cells E_chan |f_hat - f_true| / E_tot;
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


def channel_metrics(m, fhat, owners, n_owner):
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
            apply_overrides(package.config, {"SEPARATE_SHARED_HITS": False})
            if task == "segmentation" and frame == "absolute":
                m = ro.readout_merged(cells, cuts)
                df = ro.table(P, m, A, B, "merged", as_val=(a.split,))
                e_in = np.bincount(m["owner"], m["energy"], minlength=len(P))
                e_ref = info.E_A.to_numpy() + info.E_B.to_numpy()
                assert np.allclose(e_in[owners], e_ref, rtol=1e-9), "energy conservation"
            else:
                sr = {s: ro.readout_side(cells[s], cuts) for s in "AB"}
                df = ro.table(P, None, A, B, "separate", frame=frame, side_rows=sr, as_val=(a.split,))
            pipe = package.Pipeline(df, device, str(cks[0][1]), str(out / "tmp"), train=False, coord_system=frame)
            del df
            gc.collect()
            meta0 = read_checkpoint(str(cks[0][1]))[1]
            for seed, path in cks:
                state, meta = read_checkpoint(str(path))
                for k in ("coord_stats", "hit_scale", "energy_stats"):
                    if k in meta and k in meta0 and json.dumps(meta[k], default=str) != json.dumps(meta0[k], default=str):
                        raise RuntimeError(f"{path}: {k} differs from seed {cks[0][0]}; build the pipeline per seed")
                pipe.model.load_state_dict(state)
                if task == "segmentation" and frame == "absolute":
                    fhat = predict_hits(pipe, pipe.val_ids)
                    res = channel_metrics(m, fhat, owners, len(P))
                    for k, v in res.items():
                        per_event[f"{label}|seed{seed}|{k}"] = v
                    rows.append(dict(partition=label, widths=widths, seed=seed, mae_w=np.nanmean(res["mae_w"]),
                                     mae_w_control=np.nanmean(res["mae_w"][info.control.to_numpy()]),
                                     median_abs_rel_EA=np.nanmedian(np.abs(res["rel_A"])), bias_EA=np.nanmean(res["rel_A"]),
                                     decisiveness=np.nanmean(res["decisiveness"])))
                    log(t0, f"{label:40s} seed {seed}: MAE_w {rows[-1]['mae_w']:.4f} (control {rows[-1]['mae_w_control']:.4f}), "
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
            del pipe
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
