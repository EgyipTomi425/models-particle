"""Particle issue #3: one table of all criteria per candidate partition (whatever results exist so far).

Criteria, each from its own study:
- oracle eta on the combined p+p set (val_opt of the grouped split) and on 0-80 GeV/c pairs (results/oracle_pairs_proton);
- segmentation network (net3 + new pairs, grouped split), per-layer MAE on val_opt: mean and spread over seeds, from all
  results/models_combined_20k_v3_coords_net3_gs_synth15000* directories;
- the partition-conditioned network (results/search_*): value on val_opt half B;
- segmentation network on 0-80 GeV/c pairs (results/models_pairs_proton_0_80);
- momentum of single showers (results/energy_proton*): validation loss and the 16-84 % width at 40-80 GeV/c.

    python lib/scripts/readout_summary.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))

RES = HERE.parents[1] / "readout" / "results"


def seg_runs():
    frames = []
    for d in sorted(RES.glob("models_combined_20k_v3_coords_net3_gs_synth15000*")):
        f = d / "specialists_val.csv"
        if f.exists():
            t = pd.read_csv(f)
            t["source"] = d.name
            frames.append(t)
    if not frames:
        return pd.DataFrame()
    t = pd.concat(frames).drop_duplicates(subset=["widths", "seed"])     # the same checkpoint evaluated twice
    g = t.groupby("widths").agg(partition=("partition", "first"), seeds=("seed", "nunique"), seg_mae=("mae_layer", "mean"),
                                seg_sd=("mae_layer", "std"), oracle_eta_val=("oracle_eta_val", "first"),
                                floor=("floor_layer", "first"))
    return g.reset_index()


def main():
    seg = seg_runs()
    rows = {r.widths: dict(partition=r.partition, widths=r.widths, oracle_eta_combined_val=r.oracle_eta_val,
                           seg_mae_0_20=r.seg_mae, seg_sd=r.seg_sd, seg_seeds=r.seeds, seg_floor=r.floor)
            for r in seg.itertuples()} if len(seg) else {}
    for d in sorted(RES.glob("search_combined_20k_v3_coords_net3_synth15000*")):
        f = d / "candidates.csv"
        if f.exists():
            c = pd.read_csv(f).drop_duplicates("widths").set_index("widths")
            col = "cond_mae_B" + d.name.replace("search_combined_20k_v3_coords_net3_synth15000", "")
            for w, r in c.iterrows():
                if w in rows:
                    rows[w][col] = r.mae_B
    f = RES / "models_pairs_proton_0_80" / "specialists_val.csv"
    if f.exists():
        p = pd.read_csv(f).groupby("widths").mae_layer.mean()
        for w, v in p.items():
            rows.setdefault(w, dict(widths=w))["seg_mae_pairs_0_80"] = v
    for d in sorted(RES.glob("energy_proton*")):
        f = d / "partitions_val.csv"
        if f.exists():
            e = pd.read_csv(f)
            for r in e.itertuples():
                rows.setdefault(r.widths, dict(widths=r.widths, partition=r.partition))
                rows[r.widths]["energy_loss_val"] = r.loss_val
                rows[r.widths]["energy_w68_40_80"] = np.mean([getattr(r, "w68_40_60"), getattr(r, "w68_60_80")])
    t = pd.DataFrame(list(rows.values()))
    if "seg_mae_0_20" in t:
        t = t.sort_values("seg_mae_0_20")
    t.to_csv(RES / "summary_partitions.csv", index=False, float_format="%.5g")
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 40):
        print(t.to_string(index=False))


if __name__ == "__main__":
    main()
