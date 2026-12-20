"""Do the faster versions of v3_speed_opt.py predict the same, shower by shower (particle issue #6)?

One momentum and one angle network (default: pion, 60 layers) on the whole test split, run as
- orig_bf16_1, orig_bf16_2: the v3 code (readout/net3.FAST_INFERENCE = False), bf16 autocast, twice (run-to-run noise);
- orig_fp32: the v3 code in FP32 (TF32 off), as the published v3 numbers;
- comp_bf16, comp_fp32, comp_tf32: the inference changes plus torch.compile, in bf16 autocast, in FP32 (TF32 off)
  and in FP32 with TF32 matrix products.
Written per task: sigma68 of every version (momentum: p_hat/p - 1 in %, angle: theta_hat - theta in mrad; errors and
differences in these units); for pairs of versions the share of showers whose outputs differ by more than 1 % / 5 %
(momentum) or 0.1 / 0.5 mrad (angle), the median and the largest difference; for the showers on which comp_bf16 and
orig_bf16_1 differ by more than these limits: how many, which version is closer to the truth, the median absolute
error, and how often both are off by more than 50 % / 5 mrad; and the throughput of the three compiled versions on the
32,768-shower sample of v3_speed_opt.py (batch 2048), measured one after the other, so that their ratio can be compared
even when the absolute rates vary with the load of a shared GPU.

    python lib/scripts/v3_speed_precision.py [--species pion] [--readout 60]
Output: lib/readout/results/v3/speed_precision_<species>.json (--out: another file)
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_train as v  # noqa: E402
from lib.readout import net3  # noqa: E402

PAIRS = (("orig_bf16_2", "orig_bf16_1"), ("comp_bf16", "orig_bf16_1"), ("orig_bf16_1", "orig_fp32"),
         ("comp_bf16", "orig_fp32"), ("comp_fp32", "orig_fp32"), ("comp_tf32", "orig_fp32"))


def tf32(on):
    torch.backends.cuda.matmul.allow_tf32 = on
    torch.backends.cudnn.allow_tf32 = on


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--species", default="pion", choices=("proton", "pion", "electron"))
    ap.add_argument("--readout", default="60")
    ap.add_argument("--out", default=None, help="output JSON (default: lib/readout/results/v3/speed_precision_<species>.json)")
    a = ap.parse_args()

    sh = v.Showers(a.species)
    sb = v.SingleBatches(sh)
    ids = np.flatnonzero(sh.split == 2)
    sample = np.random.default_rng(0).permutation(ids)[:32768]
    cuts = np.concatenate([[0], np.cumsum(v.READOUTS[a.readout])])

    def predict(model, bs, amp):
        out = []
        with torch.no_grad():
            for s in range(0, len(ids), bs):
                tb = sb.batch(torch.as_tensor(ids[s:s + bs], device="cuda"), cuts)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    out.append(model(tb, sb.pos).float().cpu().numpy().astype(np.float64))
        return np.concatenate(out)

    def speed(model, amp, bs=2048):
        sels = [torch.as_tensor(sample[s:s + bs], device="cuda") for s in range(0, len(sample) - bs + 1, bs)]

        def once():
            with torch.no_grad():
                for s in sels:
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                        model(sb.batch(s, cuts), sb.pos)
            torch.cuda.synchronize()
        once()
        rates = []
        for _ in range(3):
            t = time.perf_counter()
            once()
            rates.append(len(sels) * bs / (time.perf_counter() - t))
        return float(np.median(rates)), [round(r) for r in rates]

    res = dict(species=a.species, readout=a.readout, showers=len(ids))
    for task in ("energy", "angle"):
        net = v.make_model(task, len(v.READOUTS[a.readout]))
        net.load_state_dict(torch.load(v.CK / a.species / f"{task}_{a.readout}.pt", map_location="cuda"))
        net.eval()
        pred, per_s, runs = {}, {}, {}
        tf32(False)
        net3.FAST_INFERENCE = False
        pred["orig_bf16_1"] = predict(net, 512, True)
        pred["orig_bf16_2"] = predict(net, 512, True)
        pred["orig_fp32"] = predict(net, 512, False)
        net3.FAST_INFERENCE = True
        compiled = {}
        for name, amp, on in (("comp_bf16", True, False), ("comp_fp32", False, False), ("comp_tf32", False, True)):
            tf32(on)
            torch._dynamo.reset()
            compiled[name] = (torch.compile(net, dynamic=True, mode="max-autotune-no-cudagraphs"), amp, on)
            pred[name] = predict(compiled[name][0], 2048, amp)
            per_s[name], runs[name] = speed(compiled[name][0], amp)
            print(f"{task} {name}: {per_s[name]:,.0f} showers/s", flush=True)
        tf32(False)

        truth = sh.momentum[ids] if task == "energy" else sh.theta[ids]
        err = {k: ((np.exp(p) / truth - 1) * 100 if task == "energy" else (p - truth) * 1e3) for k, p in pred.items()}

        def diff(x, y):
            d = pred[x] - pred[y]
            return np.abs(np.exp(d) - 1) * 100 if task == "energy" else np.abs(d) * 1e3

        lim, big = (1.0, 50.0) if task == "energy" else (0.1, 5.0)
        r = dict(unit="%" if task == "energy" else "mrad", limits=[lim, 5 * lim], per_s=per_s, runs=runs, sigma68={}, pairs={},
                 moved={})
        for k, e in err.items():
            q16, q84 = np.quantile(e, [0.16, 0.84])
            r["sigma68"][k] = float((q84 - q16) / 2)
        for x, y in PAIRS:
            d = diff(x, y)
            r["pairs"][f"{x} vs {y}"] = dict(share_above=float((d > lim).mean()), share_above_5x=float((d > 5 * lim).mean()),
                                             median=float(np.median(d)), max=float(d.max()))
        d = diff("comp_bf16", "orig_bf16_1")
        for thr in (lim, 5 * lim):
            m = d > thr
            eo, ec = np.abs(err["orig_bf16_1"][m]), np.abs(err["comp_bf16"][m])
            r["moved"][f"> {thr:g}"] = dict(showers=int(m.sum()), share=float(m.mean()),
                                            compiled_closer_to_truth=float((ec < eo).mean()),
                                            median_abs_error=dict(original=float(np.median(eo)), compiled=float(np.median(ec))),
                                            both_off_by_more_than=big, share_both_off=float(((eo > big) & (ec > big)).mean()))
        r["date"] = time.strftime("%Y-%m-%d")
        res[task] = r
        for k, val in r["pairs"].items():
            print(f"{task} {k}: {val}", flush=True)
        print(f"{task} sigma68: {r['sigma68']}\n{task} moved: {r['moved']}", flush=True)
        del compiled, net
        torch.cuda.empty_cache()
    f = Path(a.out) if a.out else v.RES / f"speed_precision_{a.species}.json"
    f.write_text(json.dumps(res, indent=1))
    print(f"written to {f}")


if __name__ == "__main__":
    main()
