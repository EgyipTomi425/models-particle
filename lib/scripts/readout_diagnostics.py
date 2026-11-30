"""Particle issue #3: diagnostics of the trained readout segmentation networks (grouped split).

1. Depth ablation: the C = 60 model evaluated with the depth input of every token replaced by a constant, or by a random
   layer. A model that uses the longitudinal information loses accuracy; one that does not, does not.
2. Library reference: on the val_opt events that are also in the library's validation set (no shower seen in training
   by either model), the per-layer MAE of each network against that of the library's FractionResUNet3D
   (results/lib_reference/per_event.csv), paired per event with a bootstrap interval.

    python lib/scripts/readout_diagnostics.py --runs _gs _gs_synth15000 _net3_gs _net3_gs_synth15000
"""

import argparse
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
from lib.readout.net import ReadoutSegNet  # noqa: E402
from lib.readout.net3 import SparseFactorisedSegNet  # noqa: E402

NAME = "combined_20k_v3_coords"
CACHE = HERE.parents[1] / "cache"
OUT = HERE.parents[1] / "readout" / "results" / "diagnostics"
CLASSES = (0, 10, 20, 30, 40)


def boot(d, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return float(d.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", default=["_gs", "_gs_synth15000", "_net3_gs", "_net3_gs_synth15000"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    c = dict(np.load(CACHE / f"readout_cells_{NAME}.npz"))
    store = tr.CellStore(c)
    _, sa, sb = sh.event_showers(NAME)
    ov = np.minimum(c["overlap"], 40)
    split, _ = sh.grouped_split(sa, sb, cls=ov)
    val = np.flatnonzero(split == 1)
    lib = pd.read_csv(HERE.parents[1] / "readout" / "results" / "lib_reference" / "per_event.csv")
    if not np.array_equal(lib.event_number.to_numpy(), c["event_number"]) or not np.array_equal(lib.readout_split.to_numpy(), split):
        raise ValueError("the library reference was computed with another event order or split")
    common = np.flatnonzero(lib.lib_val.to_numpy() & (split == 1))
    gen = torch.Generator(device="cuda").manual_seed(0)
    variants = {
        "normal": lambda tb: tb,
        "depth constant": lambda tb: {**tb, "z": torch.full_like(tb["z"], 0.5)},
        "depth random": lambda tb: {**tb, "z": (torch.randint(0, 60, tb["z"].shape, generator=gen, device="cuda").float() + 0.5) / 60},
    }
    rows, lib_rows = [], []
    orig = store.batch
    for run in a.runs:
        make = SparseFactorisedSegNet if "net3" in run else ReadoutSegNet
        path = CACHE / "readout_models" / NAME / f"spec_every_layer__c___60{run}_seed0.pt"
        model = make().cuda()
        model.load_state_dict(torch.load(path, map_location="cuda"))
        model.eval()
        res = {}
        for vname, mod in variants.items():
            store.batch = lambda ids, cuts, mod=mod: mod(orig(ids, cuts))
            res[vname] = tr.evaluate(model, store, torch.as_tensor(val, device="cuda"), np.arange(61))["mae_layer"]
            store.batch = orig
            rows.append(dict(run=run, input=vname, mae_layer=res[vname].mean(),
                             **{f"ov{v}": res[vname][ov[val] == v].mean() for v in CLASSES}))
        for vname in ("depth constant", "depth random"):
            m, lo, hi = boot(res[vname] - res["normal"])
            rows[-1 if vname == "depth random" else -2].update(diff_vs_normal=m, ci_lo=lo, ci_hi=hi)
        mine = tr.evaluate(model, store, torch.as_tensor(common, device="cuda"), np.arange(61))["mae_layer"]
        ref = lib.lib_per_layer_mae.to_numpy()[common]
        m, lo, hi = boot(mine - ref)
        lib_rows.append(dict(run=run, events=len(common), network=mine.mean(), library=ref.mean(), diff=m, ci_lo=lo, ci_hi=hi,
                             **{f"net_ov{v}": mine[ov[common] == v].mean() for v in CLASSES},
                             **{f"lib_ov{v}": ref[ov[common] == v].mean() for v in CLASSES}))
        print(f"{run}: depth ablation {[(r['input'], round(r['mae_layer'], 4)) for r in rows[-3:]]}; "
              f"vs library on {len(common)} events: {mine.mean():.4f} vs {ref.mean():.4f}, diff {m:+.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)
        del model
        torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(OUT / "depth_ablation.csv", index=False, float_format="%.6g")
    pd.DataFrame(lib_rows).to_csv(OUT / "vs_library.csv", index=False, float_format="%.6g")
    (OUT / "summary.json").write_text(json.dumps(dict(val_events=len(val), common_with_library_validation=len(common)), indent=1))


if __name__ == "__main__":
    main()
