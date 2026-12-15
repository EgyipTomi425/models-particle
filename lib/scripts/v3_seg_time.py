"""Why the v3 segmentation networks are slower than the momentum and angle networks (particle issue #6).

Four measurements on the same seed-0 random sample of the test pairs as v3_speed_opt.py (8,192 pairs), BF16 autocast,
one H200:
1. GPU time per step of the segmentation network (CUDA events around its steps, the inference fast path of net3.py,
   batches of 256 pairs, the first batch is a warm-up): building the tokens of a pair (the cells of both showers merged
   into the cells a readout sees, torch.unique), neighbour search, cell-token MLP, the three x-y blocks, the z
   transformer, the steps only the segmentation network has (back to the cells, depth attention per tower, a fourth x-y
   block, the two slots), and the rest of the forward pass (slice pooling and sums).
2. The size of the work: cells per pair and per single shower (the same test showers), towers per pair, and how many
   (tower, channel) places the depth attention fills: it pads every tower to all C channels of the readout.
3. Throughput and peak GPU memory against the batch size, with and without torch.compile (as v3_speed_opt.py: median
   of 3 passes after a warm-up pass). Compiled at most 512 pairs: with 1,024 pairs of the 60-layer network the
   max-autotune benchmarking of a Triton matrix-product template stopped with an illegal memory access (PyTorch 2.10),
   which ends the CUDA context.
4. How torch.compile captures the networks: graphs and graph breaks (torch._dynamo.explain), segmentation and momentum.
With --depth-eager instead: the compiled network at 256 pairs per batch with and without the depth attention's
nn.MultiheadAttention left out of torch.compile (torch.compiler.disable; its PyTorch path then runs as without compile),
stored under "depth_attention_eager" of each readout, the rest of the file kept.

Writes readout/results/v3/seg_time_<species>.json.
  python lib/scripts/v3_seg_time.py --species pion
  python lib/scripts/v3_seg_time.py --species pion --readouts 60 --depth-eager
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
import v3_train as v                                          # noqa: E402
from lib.readout import net3                                  # noqa: E402

GLUE = "slice pooling, sums and offsets (the rest)"
STEPS = {"token": "cell-token MLP", "xy": "x-y convolutions (3 blocks)", "z": "z transformer (4 layers)",
         "fuse": "back to the cells (MLP)", "depth": "depth attention per tower", "xy_out": "4th x-y block",
         "slots": "two slots (3 rounds)"}


def event():
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    return e


def forward(model, tb, pb):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(tb, pb.pos, pb.exists)


@torch.no_grad()
def stage_times(net, pb, sample, cuts, bs):
    """Microseconds per pair per step (eager, fast path) and the size of the work per pair."""
    marks, hooks = [], []

    def wrap(step, mod):
        hooks.append(mod.register_forward_pre_hook(lambda m, a: setattr(m, "_t0", event())))
        hooks.append(mod.register_forward_hook(lambda m, a, o: marks.append((step, m._t0, event()))))

    wrap(STEPS["token"], net.token)
    for blk in net.xy:
        wrap(STEPS["xy"], blk)
    wrap(STEPS["z"], net.z)
    wrap(STEPS["fuse"], net.fuse)
    wrap(STEPS["depth"], net.depth)
    wrap(STEPS["xy_out"], net.xy_out)
    neighbours, slot_logit = net3.SparseFactorisedSegNet.neighbours, net.slot_logit

    def timed_neighbours(tb, tw):
        t0 = event()
        r = neighbours(tb, tw)
        marks.append(("neighbour search", t0, event()))
        return r

    def timed_slots(h, tb, B):
        t0 = event()
        r = slot_logit(h, tb, B)
        marks.append((STEPS["slots"], t0, event()))
        return r

    net3.SparseFactorisedSegNet.neighbours = staticmethod(timed_neighbours)
    net.slot_logit = timed_slots
    tot, whole, n, size = {}, 0.0, 0, dict(cells=0, towers=0, padded=0)
    try:
        for i, s in enumerate(range(0, len(sample) - bs + 1, bs)):
            sel = torch.as_tensor(sample[s:s + bs], device="cuda")
            marks.clear()
            a = event()
            tb = pb.batch(sel, cuts, merge=True)
            b = event()
            forward(net, tb, pb)
            c = event()
            torch.cuda.synchronize()
            if i == 0:
                continue                                      # warm-up
            n += len(sel)
            size["cells"] += tb["tower"].numel()
            size["towers"] += int(tb["n_towers"])
            size["padded"] += int(tb["n_towers"]) * int(tb["C"])
            tot["token building (pair merge)"] = tot.get("token building (pair merge)", 0) + a.elapsed_time(b)
            fw, inside = b.elapsed_time(c), 0.0
            whole += a.elapsed_time(c)
            for step, e0, e1 in marks:
                t = e0.elapsed_time(e1)
                tot[step] = tot.get(step, 0) + t
                inside += t
            tot[GLUE] = tot.get(GLUE, 0) + fw - inside
    finally:
        net3.SparseFactorisedSegNet.neighbours = staticmethod(neighbours)
        del net.slot_logit
        for h in hooks:
            h.remove()
    return {k: 1e3 * t / n for k, t in tot.items()}, 1e3 * whole / n, {k: x / n for k, x in size.items()}


@torch.no_grad()
def throughput(model, pb, sample, cuts, bs):
    sels = [torch.as_tensor(sample[s:s + bs], device="cuda") for s in range(0, len(sample) - bs + 1, bs)]
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    for s in sels:                                            # warm-up (and, compiled, the remaining shapes)
        forward(model, pb.batch(s, cuts, merge=True), pb)
    runs = []
    for _ in range(3):
        torch.cuda.synchronize()
        t = time.perf_counter()
        for s in sels:
            forward(model, pb.batch(s, cuts, merge=True), pb)
        torch.cuda.synchronize()
        runs.append(len(sels) * bs / (time.perf_counter() - t))
    return float(np.median(runs)), [round(r) for r in runs], (torch.cuda.max_memory_allocated() - base) / 1e9


def capture(net, args):
    """Graphs and graph breaks of torch.compile on one batch (TorchDynamo)."""
    torch._dynamo.reset()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ex = torch._dynamo.explain(net)(*args)
    reasons = sorted({str(r.reason).splitlines()[0][:160] for r in ex.break_reasons})
    return dict(graphs=ex.graph_count, graph_breaks=ex.graph_break_count, reasons=reasons)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--species", default="pion", choices=tuple(v.PAIR_SET))
    ap.add_argument("--readouts", default=",".join(v.READOUTS))
    ap.add_argument("--batches", default="64,128,256,512,1024", help="pairs per batch for the throughput scan")
    ap.add_argument("--compiled-batches", default="64,128,256,512", help="the same with torch.compile")
    ap.add_argument("--depth-eager", action="store_true", help="only: compiled, with and without the depth attention")
    a = ap.parse_args()
    sp = a.species
    sh = v.Showers(sp)
    sb = v.SingleBatches(sh)
    tab = pq.read_table(v.PAIRS / f"pairs_{v.PAIR_SET[sp]}" / "part-00000.parquet").to_pandas()
    pairs = np.stack([sh.index_of(tab.event_a.to_numpy()), sh.index_of(tab.event_b.to_numpy())], 1)
    pb = v.PairBatches(sh, pairs)
    rng = np.random.default_rng(0)                            # the samples of v3_speed_opt.py
    reg_sample = rng.permutation(np.flatnonzero(sh.split == 2))[:32768]
    seg_sample = rng.permutation(np.flatnonzero(tab.split.to_numpy() == "test"))[:8192]
    f = v.RES / f"seg_time_{sp}.json"
    out = json.loads(f.read_text()) if f.exists() else {}     # other readouts of an earlier run are kept
    if a.depth_eager:
        net3.FAST_INFERENCE = True
        for ro in a.readouts.split(","):
            cuts = np.concatenate([[0], np.cumsum(v.READOUTS[ro])])
            res = {}
            for way in ("compiled", "compiled, depth attention eager"):
                net = v.make_model("seg", len(v.READOUTS[ro]))
                net.load_state_dict(torch.load(v.CK / sp / f"seg_{ro}.pt", map_location="cuda"))
                net.eval()
                if way != "compiled":
                    net.depth.attn.forward = torch.compiler.disable(net.depth.attn.forward)
                torch._dynamo.reset()
                model = torch.compile(net, dynamic=True, mode="max-autotune-no-cudagraphs")
                rate, runs, mem = throughput(model, pb, seg_sample, cuts, 256)
                res[way] = dict(per_s=rate, runs=runs, peak_memory_gb=mem)
                print(f"{sp} seg {ro}, {way}: {rate:,.0f} pairs/s {runs}, peak {mem:.1f} GB", flush=True)
                del model, net
                torch.cuda.empty_cache()
            out.setdefault(ro, {})["depth_attention_eager"] = res
            f.write_text(json.dumps(out, indent=1))
        torch._dynamo.reset()
        print("written to", f)
        return
    for ro in a.readouts.split(","):
        cuts = np.concatenate([[0], np.cumsum(v.READOUTS[ro])])
        net = v.make_model("seg", len(v.READOUTS[ro]))
        net.load_state_dict(torch.load(v.CK / sp / f"seg_{ro}.pt", map_location="cuda"))
        net.eval()
        net3.FAST_INFERENCE = True
        steps, total, size = stage_times(net, pb, seg_sample, cuts, 256)
        cells1 = 0
        for s in range(0, len(reg_sample), 2048):                # cells of one test shower, the same readout
            tb = sb.batch(torch.as_tensor(reg_sample[s:s + 2048], device="cuda"), cuts)
            cells1 += tb["tower"].numel()
        size["cells_per_single_shower"] = cells1 / len(reg_sample)
        size["depth_attention_fill"] = size["cells"] / size["padded"]
        row = dict(total_us=total, per_pair_us=steps, per_pair=size, batches={})
        print(f"{sp} seg {ro}: {total:.1f} us/pair; " + ", ".join(
            f"{k} {100 * t / total:.1f} %" for k, t in sorted(steps.items(), key=lambda x: -x[1])), flush=True)
        print(f"   cells per pair {size['cells']:.0f} (one shower {size['cells_per_single_shower']:.0f}), towers per "
              f"pair {size['towers']:.0f}, depth attention fills {100 * size['depth_attention_fill']:.1f} % of "
              f"{size['padded']:.0f} places", flush=True)
        for way in ("fast", "compiled"):
            torch._dynamo.reset()
            model = torch.compile(net, dynamic=True, mode="max-autotune-no-cudagraphs") if way == "compiled" else net
            for bs in map(int, (a.compiled_batches if way == "compiled" else a.batches).split(",")):
                try:
                    rate, runs, mem = throughput(model, pb, seg_sample, cuts, bs)
                except torch.OutOfMemoryError:
                    row["batches"][f"{way}|{bs}"] = "out of memory"
                    torch.cuda.empty_cache()
                    continue
                row["batches"][f"{way}|{bs}"] = dict(per_s=rate, runs=runs, peak_memory_gb=mem)
                print(f"   {way} batch {bs}: {rate:,.0f} pairs/s {runs}, peak {mem:.1f} GB", flush=True)
            del model
            torch.cuda.empty_cache()
        tb = pb.batch(torch.as_tensor(seg_sample[:256], device="cuda"), cuts, merge=True)
        row["compile_capture"] = capture(net, (tb, pb.pos, pb.exists))
        print(f"   torch.compile capture: {row['compile_capture']}", flush=True)
        reg = v.make_model("energy", len(v.READOUTS[ro]))
        reg.load_state_dict(torch.load(v.CK / sp / f"energy_{ro}.pt", map_location="cuda"))
        reg.eval()
        tb = sb.batch(torch.as_tensor(reg_sample[:2048], device="cuda"), cuts)
        row["compile_capture_momentum"] = capture(reg, (tb, sb.pos))
        print(f"   momentum network: {row['compile_capture_momentum']}", flush=True)
        if "depth_attention_eager" in out.get(ro, {}):
            row["depth_attention_eager"] = out[ro]["depth_attention_eager"]
        out[ro] = row
        f.write_text(json.dumps(out, indent=1))
        del net, reg
        torch.cuda.empty_cache()
    torch._dynamo.reset()
    print("written to", f)


if __name__ == "__main__":
    main()
