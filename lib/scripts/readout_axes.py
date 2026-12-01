"""Particle issue #3: a classical (untrained) segmentation per partition - two shower axes through the interaction point.

lib/readout/axes.py fits two IP-pointing axes with energy-weighted EM to the readout cells of each val_opt event (grouped
split) and assigns every cell by its lateral distance to the axes. The per-layer MAE is the networks' metric. There is no
training, so differences between partitions are not affected by seeds; the event sample is the only noise, and the
differences are paired by event.

    python lib/scripts/readout_axes.py [--dataset combined_20k_v3_coords] [--workers 48]
"""

import argparse
import importlib.util
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))

from lib.readout import axes  # noqa: E402
from lib.readout import partitions as pt  # noqa: E402
from lib.readout import showers as sh  # noqa: E402

CACHE = HERE.parents[1] / "cache"
RES = HERE.parents[1] / "readout" / "results"
L = 60
_G = {}


def _init(name):
    _G["c"] = dict(np.load(CACHE / f"readout_cells_{name}.npz"))


def _work(args):
    events, cuts = args
    c = _G["c"]
    return axes.segment(c, events, cuts, c["pos"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", default="combined_20k_v3_coords")
    ap.add_argument("--workers", type=int, default=48)
    a = ap.parse_args()
    name = a.dataset
    c = dict(np.load(CACHE / f"readout_cells_{name}.npz"))
    _, sa, sb = sh.event_showers(name)
    ov = np.minimum(c["overlap"], 40)
    split, _ = sh.grouped_split(sa, sb, cls=ov)
    val = np.flatnonzero(split == 1)
    spec = importlib.util.spec_from_file_location("rc", HERE.parent / "readout_compare.py")
    rc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rc)
    z = np.load(CACHE / f"readout_{name}.npz")
    W_tv = z["Wm"][np.searchsorted(z["event_number"], c["event_number"])][split < 2].mean(0)
    cell_tv = (split < 2)[c["ev"]]
    profile = np.bincount(c["k"][cell_tv].astype(np.int64), weights=(c["ea"] + c["eb"])[cell_tv], minlength=L)
    named = rc.candidates(W_tv, profile)
    named["learned ST from uniform"] = pt.cuts_from_widths([1, 2, 1, 13, 14, 8, 3, 3, 2, 4, 3, 4, 2])
    named["one channel (C = 1)"] = np.array([0, L])
    chunks = np.array_split(val, a.workers * 2)
    res, rows = {}, []
    with Pool(a.workers, initializer=_init, initargs=(name,)) as pool:
        for label, cuts in named.items():
            t0 = time.time()
            r = np.concatenate(pool.map(_work, [(ch, cuts) for ch in chunks]))
            res[label] = r
            rows.append(dict(partition=label, C=len(cuts) - 1, widths=" ".join(map(str, np.diff(cuts))) if len(cuts) < 30 else "60 x 1",
                             mae_layer=r.mean(), **{f"ov{v}": r[ov[val] == v].mean() for v in (0, 10, 20, 30, 40)}))
            print(f"{label:32s} per-layer MAE {r.mean():.4f}  by class " + " ".join(f"{rows[-1][f'ov{v}']:.3f}" for v in (0, 10, 20, 30, 40))
                  + f"  ({time.time() - t0:.0f} s)", flush=True)
    out = RES / f"axes_{name}"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "partitions_val.csv", index=False, float_format="%.6g")
    rng = np.random.default_rng(0)
    comps = []
    for ref in ("every layer (C = 60)", "oracle optimum (DP)"):
        for label, r in res.items():
            if label == ref:
                continue
            d = r - res[ref]
            bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
            comps.append(dict(a=label, b=ref, mean_diff=d.mean(), ci_lo=np.quantile(bs, 0.025), ci_hi=np.quantile(bs, 0.975)))
    pd.DataFrame(comps).to_csv(out / "paired_val.csv", index=False, float_format="%.6g")
    print(pd.DataFrame(comps).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
