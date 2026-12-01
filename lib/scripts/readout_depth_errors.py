"""Particle issue #3: where in depth the segmentation networks' per-layer error arises, per partition.

For the specialist checkpoints (net3 + new pairs, grouped split) of the given partitions, every cell's contribution to
the per-layer MAE, (E_cell / E_tot) |p(channel of the cell) - f_A(cell)| with the event's better orientation, is summed
per layer group and averaged over the val_opt events and the seeds. The groups add up to the per-layer MAE.

    python lib/scripts/readout_depth_errors.py
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))

from lib.readout import showers as sh  # noqa: E402
from lib.readout import train as tr  # noqa: E402
from lib.readout.net3 import SparseFactorisedSegNet  # noqa: E402

spec = importlib.util.spec_from_file_location("rc", HERE.parent / "readout_compare.py")
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)
GROUPS = ((0, 6), (6, 12), (12, 24), (24, 36), (36, 60))


@torch.no_grad()
def depth_errors(model, store, ids, cuts, batch=64):
    out = np.zeros(len(GROUPS))
    k_all = store.k
    for s in range(0, len(ids), batch):
        b_ids = ids[s:s + batch]
        tb = store.batch(b_ids, cuts)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = torch.sigmoid(model(tb, store.pos.float(), store.exists).float()).double()
        cb, ct = tb["cell_b"], tb["cell_tok"]
        w = tb["cell_e"] / tb["E_tot"][cb]
        e1, e2 = (p[ct] - tb["cell_f"]).abs() * w, (1 - p[ct] - tb["cell_f"]).abs() * w
        B = int(tb["B"])
        s1 = torch.zeros(B, dtype=torch.float64, device=p.device).index_add_(0, cb, e1)
        s2 = torch.zeros(B, dtype=torch.float64, device=p.device).index_add_(0, cb, e2)
        err = torch.where((s2 < s1)[cb], e2, e1)
        _, idx = tr.gather_rows(store.ptr, b_ids)                    # the layer of every cell row, in the same order
        k = k_all[idx]
        for g, (lo, hi) in enumerate(GROUPS):
            out[g] += float(err[(k >= lo) & (k < hi)].sum())
    return out / len(ids)


def main():
    name = "combined_20k_v3_coords"
    c = rc.rm.load_cells(name)
    store = tr.CellStore(c)
    _, sa, sb = sh.event_showers(name)
    split, _ = sh.grouped_split(sa, sb, cls=np.minimum(c["overlap"], 40))
    ids = torch.as_tensor(np.flatnonzero(split == 1), device="cuda")
    Wm, _, _ = rc.rm.oracle_events(name, c["event_number"])
    W_tv = Wm[split < 2].mean(0)
    cell_tv = (split < 2)[c["ev"]]
    profile = np.bincount(c["k"][cell_tv].astype(np.int64), weights=(c["ea"] + c["eb"])[cell_tv], minlength=60)
    named = rc.candidates(W_tv, profile)
    rows = []
    for label in ("every layer (C = 60)", "oracle optimum (DP)", "optimum, widths <= 8", "optimum, widths 2/3/8 (B)",
                  "optimum, widths <= 12"):
        cuts = named[label]
        tag = "spec_" + "".join(ch if ch.isalnum() else "_" for ch in label).strip("_").lower()
        paths = sorted((rc.rm.CACHE / "readout_models" / name).glob(f"{tag}_net3_gs_synth15000_seed*.pt"))
        res = []
        for p in paths:
            if json.loads(p.with_suffix(".json").read_text()).get("max_loss_increase", 0) > 0.05:
                continue
            model = SparseFactorisedSegNet().cuda()
            model.load_state_dict(torch.load(p, map_location="cuda"))
            model.eval()
            res.append(depth_errors(model, store, ids, cuts))
        if res:
            m = np.mean(res, 0)
            rows.append(dict(partition=label, seeds=len(res), total=m.sum(), **{f"layers {lo}-{hi}": v for (lo, hi), v in zip(GROUPS, m)}))
            print(f"{label:28s} {len(res)} seeds: total {m.sum():.4f} | " + " | ".join(f"{lo}-{hi}: {v:.4f}" for (lo, hi), v in zip(GROUPS, m)), flush=True)
    out = rc.rm.RESULTS / "depth_errors"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "depth_errors_val.csv", index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
