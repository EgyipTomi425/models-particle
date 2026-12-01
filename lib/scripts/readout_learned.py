"""Particle issue #3: the 13-channel partition learned jointly with the segmentation network (lib/readout/learned.py).

Proton pairs, grouped split, net3 with 15 000 new pairs of training showers per epoch, 8 epochs; the temperature of the
soft layer-to-channel membership falls from 2 to 0.05 layers. Three starting partitions (near uniform, the oracle optimum,
the oracle optimum with widths <= 6) show whether the result depends on the start. For each run: the partition per
epoch, the learned hard partition, and the jointly trained network evaluated on val_opt with that hard partition.

    python lib/scripts/readout_learned.py [--inits uniform dp w6]
"""

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))

from lib.readout import learned as ln  # noqa: E402
from lib.readout import partitions as pt  # noqa: E402
from lib.readout import showers as sh  # noqa: E402
from lib.readout import train as tr  # noqa: E402
from lib.readout.net3 import SparseFactorisedSegNet  # noqa: E402

spec = importlib.util.spec_from_file_location("rm", HERE.parent / "readout_models.py")
rm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rm)
L = 60


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", default="combined_20k_v3_coords")
    ap.add_argument("--inits", nargs="+", default=["uniform", "dp", "w6"])
    ap.add_argument("--synth", type=int, default=15000)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr-part", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--straight-through", action="store_true",
                    help="hard partition in the forward pass, soft gradient in the backward pass (no input blurring)")
    ap.add_argument("--tau", type=float, nargs=2, default=(2.0, 0.05), help="start and end temperature (layers)")
    a = ap.parse_args()
    name = a.dataset
    out = rm.RESULTS / f"learned_{name}"
    out.mkdir(parents=True, exist_ok=True)
    c = rm.load_cells(name)
    store = tr.CellStore(c)
    _, sa, sb = sh.event_showers(name)
    ov = np.minimum(c["overlap"], 40)
    split, _ = sh.grouped_split(sa, sb, cls=ov)
    val = torch.as_tensor(np.flatnonzero(split == 1), device="cuda")
    Wm, o60, o1 = rm.oracle_events(name, c["event_number"])
    W_tv = Wm[split < 2].mean(0)
    inits = {"uniform": pt.near_uniform(L, 13), "dp": pt.optimal_partitions(W_tv, L, 13)[13][1],
             "w6": pt.optimal_partitions(W_tv, L, 13, allowed_widths=range(1, 7))[13][1],
             "w8": pt.optimal_partitions(W_tv, L, 13, allowed_widths=range(1, 9))[13][1],
             "w12": pt.optimal_partitions(W_tv, L, 13, allowed_widths=range(1, 13))[13][1],
             "b": pt.optimal_partitions(W_tv, L, 13, allowed_widths={2, 3, 8})[13][1]}
    train_store = sh.ShowerStore(c, sa, sb, split, n_synth=a.synth)
    train_ids = torch.arange(len(train_store.base) + a.synth, device="cuda")
    vnp = np.flatnonzero(split == 1)
    rows = []
    for init in a.inits:
        tag = f"learned_{init}_lr{a.lr_part:g}_seed{a.seed}" + ("_st" if a.straight_through else "") + \
            ("" if tuple(a.tau) == (2.0, 0.05) else f"_tau{a.tau[0]:g}-{a.tau[1]:g}")
        path = rm.CACHE / "readout_models" / name / f"{tag}.pt"
        torch.manual_seed(1000 + a.seed)
        model = SparseFactorisedSegNet().cuda()
        part = ln.SoftPartition(np.diff(inits[init])).cuda()
        if path.exists():
            state = torch.load(path, map_location="cuda")
            model.load_state_dict(state["model"])
            part.load_state_dict(state["part"])
            hist = json.loads(path.with_suffix(".json").read_text())["history"]
        else:
            log(f"learning from {init}: start widths {np.diff(inits[init]).tolist()}")
            hist = ln.train(model, part, train_store, train_ids, epochs=a.epochs, lr_part=a.lr_part, seed=a.seed, log=log,
                            straight_through=a.straight_through, tau=tuple(a.tau))
            torch.save({"model": model.state_dict(), "part": part.state_dict()}, path)
            path.with_suffix(".json").write_text(json.dumps({"history": hist}))
        cuts = part.hard_cuts()
        m = tr.evaluate(model, store, val, cuts)
        row = dict(init=init, start_widths=" ".join(map(str, np.diff(inits[init]))), learned_widths=" ".join(map(str, np.diff(cuts))),
                   soft_widths=hist[-1]["soft_widths"], oracle_eta_val=rm.eta_of(Wm[vnp], o60[vnp], o1[vnp], cuts),
                   joint_network_mae_val=m["mae_layer"].mean(),
                   **{f"ov{v}": m["mae_layer"][ov[vnp] == v].mean() for v in (0, 10, 20, 30, 40)})
        rows.append(row)
        log(f"  {init}: learned {row['learned_widths']}, oracle eta {row['oracle_eta_val']:.3f}, "
            f"joint network on val_opt {row['joint_network_mae_val']:.4f}")
        pd.DataFrame(hist).assign(init=init).to_csv(out / f"history_{tag}.csv", index=False)
        del model
        torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(out / (f"learned_lr{a.lr_part:g}_seed{a.seed}" + ("_st" if a.straight_through else "") + ".csv"),
                              index=False, float_format="%.6g")
    log(f"written to {out}")


if __name__ == "__main__":
    main()
