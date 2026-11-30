"""Particle issue #3: the library's FractionResUNet3D (segmentation_absolute) in the readout metric, as a reference.

The library exported its per-hit predictions for the proton combined dataset (scripts/csv/hits_with_model_outputs.csv).
This script attaches them to the readout cells (lib/readout/towers.py) and computes, per event:
- the library's own metric (hit-level energy-weighted |pred - true|, the better A/B orientation), to check the reading
  against the library README (0.1263 on its validation events);
- the per-layer MAE of lib/readout/train.py at C = 60 (cell level, E_cell / E_tot weights, better orientation).
The library's validation events (lib/common/splits.py, 20 %, seed 42) are the only events the library model has not
been trained on; the comparison with the readout networks uses events that are held out for both.

    python lib/scripts/readout_lib_reference.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.csv as pv

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))

from lib.common.splits import validation_events  # noqa: E402
from lib.readout import showers as sh  # noqa: E402
from lib.readout import towers  # noqa: E402

NAME = "combined_20k_v3_coords"
EXPORT = HERE.parent / "csv" / "hits_with_model_outputs.csv"
OUT = HERE.parents[1] / "readout" / "results" / "lib_reference"
CACHE = HERE.parents[1] / "cache"
KEYS = ["incoming_momentum_A", "incoming_theta_A", "incoming_momentum_B", "incoming_theta_B"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["event_number", "x", "y", "z", "energy", "particle_origin", "segmentation_absolute_pred",
            "segmentation_absolute_true"] + KEYS
    df = pv.read_csv(EXPORT, convert_options=pv.ConvertOptions(include_columns=cols)).to_pandas()
    print(f"export: {len(df):,} rows, {df.event_number.nunique():,} events; particle_origin values "
          f"{sorted(df.particle_origin.astype(str).unique())[:6]}", flush=True)
    c = dict(np.load(CACHE / f"readout_cells_{NAME}.npz"))
    evn = c["event_number"]
    ev = np.searchsorted(evn, df.event_number.to_numpy())
    if not np.all(evn[np.clip(ev, 0, len(evn) - 1)] == df.event_number.to_numpy()):
        raise ValueError("export events missing from the readout cells")
    x, y, z = (df[k].to_numpy(np.float64) for k in ("x", "y", "z"))
    xs, cl, ys, _ = towers.lattice(x, y)
    ix = towers.to_index(x, xs, cl).astype(np.int64)
    iy = towers.to_index(y, ys, np.arange(len(ys))).astype(np.int64)
    k = np.rint((z - 3662.4) / 20.5).astype(np.int64)
    e = df.energy.to_numpy(np.float64)
    pred = df.segmentation_absolute_pred.to_numpy(np.float64)
    true = df.segmentation_absolute_true.to_numpy(np.float64)
    frac_true = float(((true > 1e-9) & (true < 1 - 1e-9)).mean())

    # the library's metric per event (hit level), both orientations
    M = len(evn)
    E_ev = np.bincount(ev, weights=e, minlength=M)
    hit = [np.bincount(ev, weights=e * np.abs(q - true), minlength=M) / np.maximum(E_ev, 1e-300) for q in (pred, 1 - pred)]
    lib_hit = np.minimum(*hit)

    # attach the predictions to the readout cells; all rows of a cell must carry the same prediction (one voxel)
    key_rows = ((ev * 128 + ix) * 128 + iy) * 64 + k
    c_ev = np.repeat(np.arange(M), np.diff(c["ptr"]))
    key_cells = ((c_ev * 128 + c["ix"].astype(np.int64)) * 128 + c["iy"].astype(np.int64)) * 64 + c["k"].astype(np.int64)
    if not np.all(np.diff(key_cells) > 0):
        raise ValueError("cells are not sorted by (event, tower, layer)")
    pos = np.searchsorted(key_cells, key_rows)
    if not np.all(key_cells[np.clip(pos, 0, len(key_cells) - 1)] == key_rows):
        raise ValueError("an export row has no readout cell")
    n_cell = len(key_cells)
    e_cell = np.bincount(pos, weights=e, minlength=n_cell)
    p_cell = np.bincount(pos, weights=e * pred, minlength=n_cell) / np.maximum(e_cell, 1e-300)
    spread = np.bincount(pos, weights=e * np.abs(pred - p_cell[pos]), minlength=n_cell) / np.maximum(e_cell, 1e-300)
    E_c = c["ea"] + c["eb"]
    energy_check = float(np.max(np.abs(e_cell - E_c) / E_c))
    f_cell = c["ea"] / E_c
    w = E_c / c["E_tot"][c_ev]
    lay = [np.bincount(c_ev, weights=w * np.abs(q - f_cell), minlength=M) for q in (p_cell, 1 - p_cell)]
    lib_layer = np.minimum(*lay)

    # splits: the library's validation events, and the readout's grouped split
    keys = df.groupby("event_number", sort=True)[KEYS].first().reset_index()
    lib_val = validation_events(keys, 0.2, 42).reindex(evn).to_numpy()
    _, sa, sb = sh.event_showers(NAME)
    ov = np.minimum(c["overlap"], 40)
    ro_split, _ = sh.grouped_split(sa, sb, cls=ov)
    t = pd.DataFrame(dict(event_number=evn, overlap_class=ov, lib_val=lib_val, readout_split=ro_split,
                          lib_hit_metric=lib_hit, lib_per_layer_mae=lib_layer))
    t.to_csv(OUT / "per_event.csv", index=False, float_format="%.6g")
    summary = dict(rows=len(df), share_of_rows_with_fractional_truth=frac_true,
                   max_rel_cell_energy_difference=energy_check, max_prediction_spread_in_a_cell=float(spread.max()))
    for lab, sel in (("lib validation", lib_val), ("lib validation and readout val_opt", lib_val & (ro_split == 1)),
                     ("lib validation and readout test", lib_val & (ro_split == 2))):
        d = t[sel]
        summary[lab] = dict(events=int(sel.sum()), lib_hit_metric=float(d.lib_hit_metric.mean()),
                            lib_per_layer_mae=float(d.lib_per_layer_mae.mean()),
                            by_class={int(v): dict(events=int((d.overlap_class == v).sum()),
                                                   lib_hit_metric=float(d.lib_hit_metric[d.overlap_class == v].mean()),
                                                   lib_per_layer_mae=float(d.lib_per_layer_mae[d.overlap_class == v].mean()))
                                      for v in (0, 10, 20, 30, 40)})
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
