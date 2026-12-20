"""Where the GPU time of a v3 x-y network goes by kernel type, how much of the H200's arithmetic it uses, and how much
memory one batch needs (particle issue #6; complements v3_stage_time.py, which splits the time by network step).

The three ways of v3_speed_opt.py on the same trained weights: the v3 code (readout/net3.FAST_INFERENCE = False), the
inference changes (True), and those plus torch.compile; bf16 autocast, batches of --batch showers from a fixed
random sample of the test split (seed 0); --task seg: the segmentation network on the test pairs of v3_speed_opt.py
(the same seed-0 sample, 256 pairs per batch), per pair instead of per shower. Per way:
- the GPU kernel time by kernel type from the PyTorch profiler (matrix products: cuBLAS / CUTLASS / Triton template
  kernels; attention; fused Triton kernels; gathers and scatters; LayerNorm; casts and copies; other element-wise),
  and the largest kernels;
- the batch memory: peak allocated during one batch (token building + network) minus what was allocated before
  (the showers on the GPU and the weights are not counted);
- the achieved matrix-product rate: the matrix-product FLOPs per shower (torch.utils.flop_counter, the same for all three
  ways) times the throughput measured here without the profiler, against the H200's dense BF16 tensor-core peak
  (989.4 TFLOP/s, NVIDIA H200 SXM datasheet: 1,979 TFLOP/s with sparsity). Counted with the inference changes, so for
  the segmentation the depth attention's attention kernel (a custom op, net3.tower_attention) is not included; its
  queries, keys and values and its output projection are.
--task seg --padded: the depth attention padded to all channels in the two faster ways too (net3.PACKED_DEPTH_ATTENTION
= False, the other three inference changes only), as before the fourth change.

    python lib/scripts/v3_profile.py [--species pion] [--task energy] [--readout 60]
Output: lib/readout/results/v3/profile_<species>.json (--task seg: profile_<species>_seg.json, with --padded
profile_<species>_seg_padded.json)
"""

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.profiler import ProfilerActivity, profile
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_train as v  # noqa: E402
from lib.readout import net3  # noqa: E402

H200_BF16_DENSE = 989.4e12
MATMUL = ("gemm", "cutlass", "sm90_", "xmma", "nvjet", "triton_tem", "cublas", "matmul")


def kind(name):
    n = name.lower()
    if any(k in n for k in ("fmha", "flash", "attention")):
        return "attention"
    if any(k in n for k in MATMUL):
        return "matrix products"
    if n.startswith("triton_"):
        return "fused Triton kernels (element-wise, reductions, gathers)"
    if "layer_norm" in n:
        return "LayerNorm"
    if any(k in n for k in ("index", "gather", "scatter")):
        return "gathers and scatters"
    if any(k in n for k in ("copy", "cast")):
        return "casts and copies"
    if any(k in n for k in ("sort", "radix", "unique", "cub::")):
        return "sorting (token building, neighbours)"
    return "other element-wise"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--species", default="pion", choices=("proton", "pion", "electron"))
    ap.add_argument("--task", default="energy", choices=("energy", "angle", "seg"))
    ap.add_argument("--readout", default="60")
    ap.add_argument("--showers", type=int, default=8192, help="showers (pairs with --task seg) to profile")
    ap.add_argument("--batch", type=int, default=None, help="showers per batch (default 2048; pairs: 256)")
    ap.add_argument("--padded", action="store_true", help="--task seg: the depth attention padded to all channels")
    ap.add_argument("--out", default=None, help="output JSON (default: lib/readout/results/v3/profile_<species>[_seg].json)")
    a = ap.parse_args()
    seg = a.task == "seg"
    a.batch = a.batch or (256 if seg else 2048)

    sh = v.Showers(a.species)
    sb = v.SingleBatches(sh)
    rng = np.random.default_rng(0)
    sample = rng.permutation(np.flatnonzero(sh.split == 2))[:a.showers]
    if seg:                                                   # the pair sample of v3_speed_opt.py
        tab = pq.read_table(v.PAIRS / f"pairs_{v.PAIR_SET[a.species]}" / "part-00000.parquet").to_pandas()
        pb = v.PairBatches(sh, np.stack([sh.index_of(tab.event_a.to_numpy()), sh.index_of(tab.event_b.to_numpy())], 1))
        rng = np.random.default_rng(0)
        rng.permutation(np.flatnonzero(sh.split == 2))
        sample = rng.permutation(np.flatnonzero(tab.split.to_numpy() == "test"))[:a.showers]

    def forward(model, s):
        if seg:
            return model(pb.batch(s, cuts, merge=True), pb.pos, pb.exists)
        return model(sb.batch(s, cuts), sb.pos)

    cuts = np.concatenate([[0], np.cumsum(v.READOUTS[a.readout])])
    net = v.make_model(a.task, len(v.READOUTS[a.readout]))
    net.load_state_dict(torch.load(v.CK / a.species / f"{a.task}_{a.readout}.pt", map_location="cuda"))
    net.eval()
    net.requires_grad_(False)       # inference only; FlopCounterMode's module tracker fails on views of the slot parameters
    sels = [torch.as_tensor(sample[s:s + a.batch], device="cuda") for s in range(0, len(sample) - a.batch + 1, a.batch)]
    n = len(sels) * a.batch

    def run(model):
        with torch.no_grad():
            for s in sels:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    forward(model, s)
        torch.cuda.synchronize()

    net3.FAST_INFERENCE = True
    net3.PACKED_DEPTH_ATTENTION = not a.padded
    flops = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in sels:
            fc = FlopCounterMode(display=False)
            with fc:
                forward(net, s)
            flops += fc.get_total_flops()
    flops_per_shower = flops / n

    unit = "pair" if seg else "shower"                       # the *_per_shower values are per pair with --task seg
    out = dict(species=a.species, task=a.task, readout=a.readout, unit=unit, showers=n, batch=a.batch,
               depth_attention=("padded" if a.padded else "occupied channels only") if seg else None,
               matmul_flops_per_shower=flops_per_shower, peak_flops=H200_BF16_DENSE, ways={},
               date=time.strftime("%Y-%m-%d"))
    for way in ("original", "fast", "compiled"):
        net3.FAST_INFERENCE = way != "original"
        torch._dynamo.reset()
        model = torch.compile(net, dynamic=True, mode="max-autotune-no-cudagraphs") if way == "compiled" else net
        run(model)
        run(model)
        rates = []
        for _ in range(3):
            t = time.perf_counter()
            run(model)
            rates.append(n / (time.perf_counter() - t))
        per_s = float(np.median(rates))
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            forward(model, sels[0])
        torch.cuda.synchronize()
        batch_gb = (torch.cuda.max_memory_allocated() - before) / 1e9
        with profile(activities=[ProfilerActivity.CUDA]) as pr:
            run(model)
        by_kind, by_kernel, total = collections.Counter(), collections.Counter(), 0.0
        for e in pr.events():
            if e.device_type.name != "CUDA":
                continue
            total += e.device_time
            by_kind[kind(e.name)] += e.device_time
            by_kernel[e.name[:120]] += e.device_time
        out["ways"][way] = dict(
            per_s=per_s, runs=[round(r) for r in rates], batch_memory_gb=batch_gb,
            gpu_kernel_us_per_shower=total / n,
            share_by_kind={k: d / total for k, d in by_kind.most_common()},
            top_kernels=[[k, d / total] for k, d in by_kernel.most_common(12)],
            matmul_tflop_per_s=flops_per_shower * per_s / 1e12,
            share_of_bf16_peak=flops_per_shower * per_s / H200_BF16_DENSE)
        w = out["ways"][way]
        print(f"{way}: {per_s:,.0f} {unit}s/s, GPU kernels {w['gpu_kernel_us_per_shower']:.1f} us/{unit}, batch memory "
              f"{batch_gb:.1f} GB, {100 * w['share_of_bf16_peak']:.2f} % of the BF16 peak", flush=True)
        for k, s in w["share_by_kind"].items():
            print(f"    {100 * s:5.1f} %  {k}", flush=True)
    print(f"matrix-product FLOPs per {unit}: {flops_per_shower / 1e6:.0f} M")
    f = Path(a.out) if a.out else v.RES / f"profile_{a.species}{'_seg' if seg else ''}{'_padded' if a.padded else ''}.json"
    f.write_text(json.dumps(out, indent=1))
    print(f"written to {f}")


if __name__ == "__main__":
    main()
