"""Does the fourth inference change of net3.py compute the same as the v3 code? (particle issue #6)

The depth attention of the segmentation networks over the occupied channels of every tower only
(net3.PACKED_DEPTH_ATTENTION, the default) against the same attention padded to all channels of the readout (as in the
v3 code), with the same weights, on the first 2,048 of the seed-0 random test pairs of v3_speed_opt.py (batches of 256
pairs): the network's A share of every cell and MAE_w60 of every pair, in strict FP32 (TF32 off: only the order of the
floating-point operations differs) and in BF16 autocast (as the networks run; both compared with the FP32 output).
The other three inference changes are on in both. Accuracy only, no timing.

Writes readout/results/v3/depth_check_<species>.json.
  python lib/scripts/v3_depth_check.py --species pion
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_train as v                                          # noqa: E402
from lib.readout import net3                                  # noqa: E402
from lib.readout import train as tr                           # noqa: E402

WAYS = {"fp32 padded": (False, False), "fp32 packed": (True, False), "bf16 padded": (False, True),
        "bf16 packed": (True, True)}                          # (packed, bf16)
PAIRS = (("fp32 packed", "fp32 padded"), ("bf16 padded", "fp32 padded"), ("bf16 packed", "fp32 padded"),
         ("bf16 packed", "bf16 padded"))


@torch.no_grad()
def outputs(net, pb, sample, cuts, packed, bf16):
    net3.PACKED_DEPTH_ATTENTION = packed
    p_all, mae_all = [], []
    for s in range(0, len(sample), 256):
        tb = pb.batch(torch.as_tensor(sample[s:s + 256], device="cuda"), cuts, merge=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            o = net(tb, pb.pos, pb.exists)
        p = torch.sigmoid(o.float())
        p_all.append(p.cpu().numpy())
        mae_all.append(np.asarray(tr.event_metrics(p, tb)["mae_layer"]))
    net3.PACKED_DEPTH_ATTENTION = True
    return np.concatenate(p_all), np.concatenate(mae_all)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--species", default="pion", choices=tuple(v.PAIR_SET))
    ap.add_argument("--readouts", default=",".join(v.READOUTS))
    ap.add_argument("--pairs", type=int, default=2048)
    a = ap.parse_args()
    sp = a.species
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net3.FAST_INFERENCE = True
    sh = v.Showers(sp)
    tab = pq.read_table(v.PAIRS / f"pairs_{v.PAIR_SET[sp]}" / "part-00000.parquet").to_pandas()
    pairs = np.stack([sh.index_of(tab.event_a.to_numpy()), sh.index_of(tab.event_b.to_numpy())], 1)
    pb = v.PairBatches(sh, pairs)
    rng = np.random.default_rng(0)                            # the samples of v3_speed_opt.py
    rng.permutation(np.flatnonzero(sh.split == 2))            # (its single-shower sample comes first)
    sample = rng.permutation(np.flatnonzero(tab.split.to_numpy() == "test"))[:a.pairs]
    out = {}
    for ro in a.readouts.split(","):
        cuts = np.concatenate([[0], np.cumsum(v.READOUTS[ro])])
        net = v.make_model("seg", len(v.READOUTS[ro]))
        net.load_state_dict(torch.load(v.CK / sp / f"seg_{ro}.pt", map_location="cuda"))
        net.eval()
        res = {w: outputs(net, pb, sample, cuts, *flags) for w, flags in WAYS.items()}
        row = dict(pairs=len(sample), cells=int(len(res["fp32 padded"][0])),
                   mean_mae_w60={w: float(m.mean()) for w, (_, m) in res.items()}, compared={})
        for x, y in PAIRS:
            d = np.abs(res[x][0] - res[y][0])
            dm = np.abs(res[x][1] - res[y][1])
            row["compared"][f"{x} vs {y}"] = dict(
                cell_max=float(d.max()), cells_above_0p01=float((d > 0.01).mean()),
                cells_above_0p1=float((d > 0.1).mean()), pair_mae_w60_max=float(dm.max()),
                pairs_above_0p01=float((dm > 0.01).mean()))
            c = row["compared"][f"{x} vs {y}"]
            print(f"{sp} seg {ro}, {x} vs {y}: cells max {c['cell_max']:.2e}, > 0.01 {100 * c['cells_above_0p01']:.3f} %; "
                  f"pairs' MAE_w60 max {c['pair_mae_w60_max']:.2e}, > 0.01 {100 * c['pairs_above_0p01']:.2f} %", flush=True)
        print(f"{sp} seg {ro}: mean MAE_w60 " + ", ".join(f"{w} {m:.6f}" for w, m in row["mean_mae_w60"].items()),
              flush=True)
        out[ro] = row
        del net, res
        torch.cuda.empty_cache()
    f = v.RES / f"depth_check_{sp}.json"
    f.write_text(json.dumps(out, indent=1))
    print("written to", f)


if __name__ == "__main__":
    main()
