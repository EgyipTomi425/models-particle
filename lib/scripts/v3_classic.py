"""Classical momentum estimates without the networks, as references: does a network add anything to them?

- evis: the calorimetric estimate from the visible energy alone (the median ln p of 400 quantile bins of ln E_vis on the
  training split, linear interpolation);
- gbdt_<readout>: gradient-boosted trees (XGBoost, absolute error on ln p, i.e. median regression; robust like the
  networks' Huber loss) on what a readout gives without any x-y information: per channel the energy (ln(1 + E/MeV)) and the number of
  cells, the event's ln E_vis, ln(1 + cells), the energy-weighted mean and RMS depth (channel centres) and the first
  and last channel with a hit. Trained on the training split with early stopping on 5 % of it; val and test untouched.

- gbdtxy_60 (--with-position): the gbdt_60 features plus where the shower is: the energy-weighted x, y and their
  radius (mm), the transverse rms around them (mm), the energy-weighted distance to the nearest position without a tower
  (towers, as v3_reliability.py) and theta_geo; no other x-y information (no cell-level shape). It separates what the
  networks gain from knowing the shower's position from what they gain from its x-y shape.

Per-shower results in the networks' format (event_number, out = ln p̂, truth, err = p̂/p - 1, momentum, bin).

    python lib/scripts/v3_classic.py [--species proton pion electron] [--readouts 60 hw1 epic7 f7] [--threads 64]
    python lib/scripts/v3_classic.py --with-position          # gbdtxy_60 only
Output: lib/readout/results/v3/classic/<species>/energy_<estimator>_<split>.npz and energy_gbdt_<readout>.json (the trees' settings); the tables come from v3_reliability.py (reliability/reference_<split>.md)
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_train as v  # noqa: E402

OUT = v.RES / "classic"


def layer_profiles(sp):
    """(n, 60) energy (GeV) and cells per layer of every shower of a species (CPU, memory-mapped, in chunks)."""
    d = v.DATA / sp
    ptr = np.load(d / "ptr.npy")
    k, e = np.load(d / "k.npy", mmap_mode="r"), np.load(d / "e.npy", mmap_mode="r")
    n_sh = len(ptr) - 1
    en, cnt = np.zeros((n_sh, 60), np.float64), np.zeros((n_sh, 60), np.int32)
    for c in range(0, n_sh, 50000):
        c1 = min(n_sh, c + 50000)
        lo, hi = ptr[c], ptr[c1]
        kk = np.asarray(k[lo:hi]).astype(np.int64)
        sh = np.repeat(np.arange(c1 - c), np.diff(ptr[c:c1 + 1]))
        key = sh * 60 + kk
        en[c:c1] = np.bincount(key, weights=np.asarray(e[lo:hi], np.float64), minlength=(c1 - c) * 60).reshape(-1, 60)
        cnt[c:c1] = np.bincount(key, minlength=(c1 - c) * 60).reshape(-1, 60)
    return en, cnt


def features(en, cnt, widths):
    cuts = np.concatenate([[0], np.cumsum(widths)])
    ec = np.add.reduceat(en, cuts[:-1], axis=1)
    nc = np.add.reduceat(cnt, cuts[:-1], axis=1)
    zc = (cuts[:-1] + cuts[1:]) / 2.0
    etot = ec.sum(1)
    w = ec / np.maximum(etot, 1e-30)[:, None]
    zm = (w * zc).sum(1)
    zs = np.sqrt(np.maximum((w * (zc - zm[:, None]) ** 2).sum(1), 0))
    hit = nc > 0
    first = zc[np.argmax(hit, 1)]
    last = zc[len(zc) - 1 - np.argmax(hit[:, ::-1], 1)]
    return np.column_stack([np.log1p(1e3 * ec), nc, np.log(etot), np.log1p(nc.sum(1)), zm, zs, first, last]).astype(np.float32)


def position_features(sp):
    """(n, 6): energy-weighted x, y, radius (mm), transverse rms (mm), edge distance (towers), theta_geo (mrad)."""
    d = v.DATA / sp
    ptr = np.load(d / "ptr.npy")
    ix, iy, k, e = (np.load(d / f"{c}.npy", mmap_mode="r") for c in ("ix", "iy", "k", "e"))
    pos = np.load(d / "pos.npy").astype(np.float64)
    n_sh = len(ptr) - 1
    out = np.zeros((n_sh, 6))
    for c in range(0, n_sh, 50000):
        c1 = min(n_sh, c + 50000)
        lo, hi = ptr[c], ptr[c1]
        sh = np.repeat(np.arange(c1 - c), np.diff(ptr[c:c1 + 1]))
        ee = np.asarray(e[lo:hi], np.float64)
        jx, jy = np.asarray(ix[lo:hi], np.int64), np.asarray(iy[lo:hi], np.int64)
        x, y = pos[0][jx, jy], pos[1][jx, jy]
        z = np.asarray(k[lo:hi], np.float64) + 0.5
        E = np.bincount(sh, ee, c1 - c)
        ex, ey, ez = (np.bincount(sh, ee * q, c1 - c) / E for q in (x, y, z))
        rr = np.sqrt(np.bincount(sh, ee * ((x - ex[sh]) ** 2 + (y - ey[sh]) ** 2), c1 - c) / E)
        out[c:c1, 0], out[c:c1, 1], out[c:c1, 2], out[c:c1, 3] = ex, ey, np.hypot(ex, ey), rr
        out[c:c1, 5] = 1e3 * np.arctan2(np.hypot(ex, ey), 3662.4 + ez * 20.5)
    out[:, 4] = np.load(v.CK / f"edge_{sp}.npy")
    return out.astype(np.float32)


def evis_baseline(evis, p, split, n_q=400):
    tr = split == 0
    x, y = np.log(evis[tr]), np.log(p[tr])
    edges = np.quantile(x, np.linspace(0, 1, n_q + 1))
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, n_q - 1)
    xc = np.array([np.median(x[idx == i]) for i in range(n_q)])
    yc = np.array([np.median(y[idx == i]) for i in range(n_q)])
    return np.interp(np.log(evis), xc, yc)


def save(sp, name, out_all, d, split_name):
    ids = np.flatnonzero(d["split"] == v.SPLITS[split_name])
    p = d["momentum"][ids]
    out = out_all[ids]
    np.savez(OUT / sp / f"energy_{name}_{split_name}.npz", event_number=d["event"][ids], out=out, truth=p,
             err=np.exp(out) / p - 1, momentum=p, bin=d["bin"][ids])


def sigma68(x):
    q16, q84 = np.quantile(x, [0.16, 0.84])
    return (q84 - q16) / 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--species", nargs="+", default=["proton", "pion", "electron"])
    ap.add_argument("--readouts", nargs="+", default=list(v.READOUTS))
    ap.add_argument("--threads", type=int, default=64)
    ap.add_argument("--with-position", action="store_true", help="only gbdtxy_60: the 60-layer features plus the shower's position")
    a = ap.parse_args()
    import xgboost as xgb
    t0 = time.time()
    for sp in a.species:
        (OUT / sp).mkdir(parents=True, exist_ok=True)
        dd = v.DATA / sp
        d = dict(split=np.load(dd / "split.npy"), momentum=np.load(dd / "momentum.npy"), event=np.load(dd / "event_number.npy"),
                 bin=np.load(dd / "bin.npy"))
        en, cnt = layer_profiles(sp)
        v.log(t0, f"{sp}: layer profiles of {len(en):,} showers")
        evis = en.sum(1)
        if not a.with_position:
            out = evis_baseline(evis, d["momentum"], d["split"])
            for s in ("val", "test"):
                save(sp, "evis", out, d, s)
        else:
            posf = position_features(sp)
        tr = np.flatnonzero(d["split"] == 0)
        rng = np.random.default_rng(11)
        es = np.zeros(len(tr), bool)
        es[rng.choice(len(tr), len(tr) // 20, replace=False)] = True
        y = np.log(d["momentum"]).astype(np.float32)
        for ro in (["60"] if a.with_position else a.readouts):
            X = features(en, cnt, v.READOUTS[ro])
            name = f"gbdt_{ro}"
            if a.with_position:
                X, name = np.column_stack([X, posf]), f"gbdtxy_{ro}"
            model = xgb.XGBRegressor(objective="reg:absoluteerror", base_score=float(np.median(y[tr])), n_estimators=10000, learning_rate=0.1,
                                     max_depth=8, subsample=0.8, colsample_bytree=0.8, min_child_weight=20, tree_method="hist",
                                     max_bin=256, n_jobs=a.threads, early_stopping_rounds=60, eval_metric="mae", random_state=0)
            model.fit(X[tr[~es]], y[tr[~es]], eval_set=[(X[tr[es]], y[tr[es]])], verbose=False)
            pred = np.zeros(len(X))
            rest = np.flatnonzero(d["split"] != 0)
            pred[rest] = model.predict(X[rest])
            for s in ("val", "test"):
                save(sp, name, pred, d, s)
            va = np.flatnonzero(d["split"] == 1)
            v.log(t0, f"{sp} {name}: {X.shape[1]} features, {model.best_iteration + 1} trees; val sigma68 "
                      f"{100 * sigma68(np.exp(pred[va]) / d['momentum'][va] - 1):.2f} %")
            if model.best_iteration + 1 >= model.n_estimators:
                raise RuntimeError(f"{sp} {name}: early stopping did not trigger; raise n_estimators")
            (OUT / sp / f"energy_{name}.json").write_text(json.dumps(dict(features=int(X.shape[1]), trees=int(model.best_iteration + 1),
                                                                            train=int((~es).sum()), early_stopping=int(es.sum()))))
            del X


if __name__ == "__main__":
    main()
