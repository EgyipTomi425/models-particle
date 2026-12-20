"""How fast the v3 networks can run on one GPU, and whether the faster versions still predict the same (particle issue #6).

Three ways to run the same trained weights, on a fixed random sample of the test split (seed 0, all momenta 0-80 GeV/c;
the test split is stored partly ordered by momentum, so its first showers are small ones):
- original: the code as used for the v3 results (readout/net3.FAST_INFERENCE = False), bf16 autocast, batches of 512
  showers / 64 pairs, as v3_speed.py;
- fast: net3.FAST_INFERENCE = True (neighbours by binary search instead of a dense (B, C, 130, 130) grid, the 3x3
  neighbourhood gathered in bf16 without a mask, the depth-and-width modulation computed once per channel, and in the
  segmentation networks the depth attention over the occupied channels of every tower only), bf16, batches of 2048
  showers / 256 pairs;
- compiled: fast + torch.compile(dynamic=True, mode="max-autotune-no-cudagraphs") (TorchDynamo graph capture, Inductor
  generates fused Triton GPU kernels), same batches.
Timed: from the cells on the GPU to the network output (token building + forward), median of 3 passes over the sample,
after a warm-up pass. Not timed: reading the data and copying it to the GPU.

Accuracy of each way on the whole test split, with bf16 as timed: sigma68 of p_hat/p - 1 (momentum), of theta_hat - theta
(polar angle, mrad), mean MAE_w60 (segmentation); and per shower / pair the share whose output differs from the original
by more than 1 % (momentum), 0.1 mrad (angle) or 0.01 in MAE_w60. The published v3 numbers are fp32 (v3_train.py).

    python lib/scripts/v3_speed_opt.py [--species pion] [--tasks energy,angle,seg]
    python lib/scripts/v3_speed_opt.py --species pion --tasks seg --timing-only   # time again on an idle GPU
Output: lib/readout/results/v3/speed_opt_<species>.json (--out: another file). --timing-only: only the speed is
measured again; the accuracy fields of the earlier run are kept (they do not depend on the load of the GPU), and the row
is marked timing_only. date: the day of the measurement.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_train as v  # noqa: E402
from lib.readout import net3  # noqa: E402
from lib.readout import train as tr  # noqa: E402

WAYS = {"original": dict(fast=False, compiled=False, reg_batch=512, seg_batch=64),
        "fast": dict(fast=True, compiled=False, reg_batch=2048, seg_batch=256),
        "compiled": dict(fast=True, compiled=True, reg_batch=2048, seg_batch=256)}


def sigma68(x):
    q16, q84 = np.quantile(x, [0.16, 0.84])
    return float((q84 - q16) / 2)


def forward(model, task, tb, pb, sb):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(tb, pb.pos, pb.exists) if task == "seg" else model(tb, sb.pos)


def batch(task, pb, sb, sel, cuts):
    return pb.batch(sel, cuts, merge=True) if task == "seg" else sb.batch(sel, cuts)


@torch.no_grad()
def throughput(model, task, pb, sb, sample, cuts, bs):
    sels = [torch.as_tensor(sample[s:s + bs], device="cuda") for s in range(0, len(sample) - bs + 1, bs)]
    for s in sels:                                   # warm-up (and, compiled, the remaining shapes)
        forward(model, task, batch(task, pb, sb, s, cuts), pb, sb)
    runs = []
    for _ in range(3):
        torch.cuda.synchronize()
        t = time.perf_counter()
        for s in sels:
            forward(model, task, batch(task, pb, sb, s, cuts), pb, sb)
        torch.cuda.synchronize()
        runs.append(len(sels) * bs / (time.perf_counter() - t))
    return float(np.median(runs)), [round(r) for r in runs]


@torch.no_grad()
def predictions(model, task, pb, sb, ids, cuts, bs):
    out = []
    for s in range(0, len(ids), bs):
        sel = torch.as_tensor(ids[s:s + bs], device="cuda")
        tb = batch(task, pb, sb, sel, cuts)
        o = forward(model, task, tb, pb, sb)
        out.append(tr.event_metrics(torch.sigmoid(o.float()), tb)["mae_layer"] if task == "seg"
                   else o.float().cpu().numpy().astype(np.float64))
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--species", default="pion", choices=tuple(v.PAIR_SET))
    ap.add_argument("--tasks", default="energy,angle,seg")
    ap.add_argument("--readouts", default=",".join(v.READOUTS))
    ap.add_argument("--sample", type=int, default=32768, help="showers in the timed sample (pairs: a quarter)")
    ap.add_argument("--timing-only", action="store_true", help="time again; keep the accuracy fields of the earlier run")
    ap.add_argument("--out", default=None, help="output JSON (default: lib/readout/results/v3/speed_opt_<species>.json)")
    a = ap.parse_args()
    sp = a.species
    sh = v.Showers(sp)
    sb = v.SingleBatches(sh)
    tab = pq.read_table(v.PAIRS / f"pairs_{v.PAIR_SET[sp]}" / "part-00000.parquet").to_pandas()
    pairs = np.stack([sh.index_of(tab.event_a.to_numpy()), sh.index_of(tab.event_b.to_numpy())], 1)
    pb = v.PairBatches(sh, pairs)
    rng = np.random.default_rng(0)
    reg_ids = np.flatnonzero(sh.split == 2)
    seg_ids = np.flatnonzero(tab.split.to_numpy() == "test")
    reg_sample = rng.permutation(reg_ids)[:a.sample]
    seg_sample = rng.permutation(seg_ids)[:a.sample // 4]
    truth = {"energy": sh.momentum[reg_ids], "angle": sh.theta[reg_ids]}
    f = Path(a.out) if a.out else v.RES / f"speed_opt_{sp}.json"
    earlier = f if f.exists() else v.RES / f"speed_opt_{sp}.json"          # a new --out file starts from the results
    res = json.loads(earlier.read_text()) if earlier.exists() else {}
    for task in a.tasks.split(","):
        for ro in a.readouts.split(","):
            ck = v.CK / sp / f"{task}_{ro}.pt"
            if not ck.exists():
                continue
            cuts = np.concatenate([[0], np.cumsum(v.READOUTS[ro])])
            net = v.make_model(task, len(v.READOUTS[ro]))
            net.load_state_dict(torch.load(ck, map_location="cuda"))
            net.eval()
            row, pred = {}, {}
            for way, w in WAYS.items():
                net3.FAST_INFERENCE = w["fast"]
                torch._dynamo.reset()
                model = torch.compile(net, dynamic=True, mode="max-autotune-no-cudagraphs") if w["compiled"] else net
                bs = w["seg_batch"] if task == "seg" else w["reg_batch"]
                t0 = time.time()
                rate, runs = throughput(model, task, pb, sb, seg_sample if task == "seg" else reg_sample, cuts, bs)
                if a.timing_only:
                    prev = {k: x for k, x in res.get(f"{task}|{ro}", {}).get(way, {}).items() if k != "seconds"}
                    row[way] = dict(prev, per_s=rate, runs=runs, batch=bs, timing_only=True, date=time.strftime("%Y-%m-%d"))
                    print(f"{sp} {task} {ro} {way}: {rate:,.0f}/s {runs} batch {bs} (timing only)", flush=True)
                    continue
                ids = seg_ids if task == "seg" else reg_ids
                pred[way] = predictions(model, task, pb, sb, ids, cuts, bs)
                if task == "energy":
                    acc = 100 * sigma68(np.exp(pred[way]) / truth[task] - 1)
                elif task == "angle":
                    acc = 1e3 * sigma68(pred[way] - truth[task])
                else:
                    acc = float(pred[way].mean())
                row[way] = dict(per_s=rate, runs=runs, batch=bs, accuracy=acc, seconds=round(time.time() - t0),
                                date=time.strftime("%Y-%m-%d"))
                if way != "original":
                    d = pred[way] - pred["original"]
                    d = (np.abs(np.exp(d) - 1) * 100 if task == "energy" else np.abs(d) * (1e3 if task == "angle" else 1))
                    lim = {"energy": 1.0, "angle": 0.1, "seg": 0.01}[task]
                    row[way].update(share_differing=float((d > lim).mean()), share_differing_5x=float((d > 5 * lim).mean()),
                                    max_difference=float(d.max()))
                print(f"{sp} {task} {ro} {way}: {rate:,.0f}/s {runs} batch {bs}; accuracy {acc:.5g}"
                      + (f"; differs from original by > {lim:g}: {100 * row[way]['share_differing']:.3f} % "
                         f"(> {5 * lim:g}: {100 * row[way]['share_differing_5x']:.3f} %), max {row[way]['max_difference']:.3g}"
                         if way != "original" else ""), flush=True)
            net3.FAST_INFERENCE = True
            res[f"{task}|{ro}"] = row
            f.write_text(json.dumps(res, indent=1))
            del net, model
            torch.cuda.empty_cache()
    print(f"written to {f}")


if __name__ == "__main__":
    main()
