"""Where the GPU time of a v3 momentum network goes: CUDA events around its steps, original code and inference fast path.

Steps: token building (cells -> tokens), neighbour search, cell-token MLP, the three x-y convolution blocks, the slice
tokens (attention pooling and the slice sums, i.e. the forward pass minus the timed modules), the z transformer, the
head. Batches of 2,048 showers from the seed-0 random sample of the test split (16,384 showers, the first batch is a
warm-up), BF16 autocast as the networks run, one H200. Original: net3.FAST_INFERENCE = False (the v3 code as trained);
fast: the inference changes in net3.py (see FAST_INFERENCE there).

Writes readout/results/v3/stage_time_<species>.json: microseconds per shower per step and in all.
  python lib/scripts/v3_stage_time.py --species pion --readouts 60,hw1,epic7
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_train as v                                          # noqa: E402
from lib.readout import net3                                  # noqa: E402

GLUE = "slice tokens: pooling, slice sums"


def event():
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    return e


def stage_times(net, sb, sample, cuts, bs=2048):
    marks = []                                                # (step, start event, end event)

    def wrap(step, mod):
        mod.register_forward_pre_hook(lambda m, a: setattr(m, "_t0", event()))
        mod.register_forward_hook(lambda m, a, o: marks.append((step, m._t0, event())))

    wrap("cell-token MLP", net.token)
    for blk in net.xy:
        wrap("x-y convolutions (3 blocks)", blk)
    wrap("z transformer (4 layers)", net.z)
    wrap("head", net.head)
    neighbours = net3.SparseFactorisedSegNet.neighbours

    def timed_neighbours(tb, tw):
        t0 = event()
        r = neighbours(tb, tw)
        marks.append(("neighbour search", t0, event()))
        return r

    net3.SparseFactorisedSegNet.neighbours = staticmethod(timed_neighbours)
    tot, whole, n = {}, 0.0, 0
    try:
        with torch.no_grad():
            for i, s in enumerate(range(0, len(sample), bs)):
                sel = torch.as_tensor(sample[s:s + bs], device="cuda")
                marks.clear()
                a = event()
                tb = sb.batch(sel, cuts)
                b = event()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    net(tb, sb.pos)
                c = event()
                torch.cuda.synchronize()
                if i == 0:
                    continue                                  # warm-up
                n += len(sel)
                tot["token building"] = tot.get("token building", 0) + a.elapsed_time(b)
                fw, inside = b.elapsed_time(c), 0.0
                whole += a.elapsed_time(c)
                for step, e0, e1 in marks:
                    t = e0.elapsed_time(e1)
                    tot[step] = tot.get(step, 0) + t
                    inside += t
                tot[GLUE] = tot.get(GLUE, 0) + fw - inside
    finally:
        net3.SparseFactorisedSegNet.neighbours = staticmethod(neighbours)
    return {k: 1e3 * t / n for k, t in tot.items()}, 1e3 * whole / n


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--species", default="pion", choices=("proton", "pion", "electron"))
    ap.add_argument("--readouts", default="60,hw1,epic7")
    ap.add_argument("--out", default=None, help="output JSON (default: lib/readout/results/v3/stage_time_<species>.json)")
    a = ap.parse_args()
    sh = v.Showers(a.species)
    sb = v.SingleBatches(sh)
    sample = np.random.default_rng(0).permutation(np.flatnonzero(sh.split == 2))[:16384]
    out = {}
    for ro in a.readouts.split(","):
        cuts = np.concatenate([[0], np.cumsum(v.READOUTS[ro])])
        for mode, fast in (("original", False), ("fast", True)):
            net = v.make_model("energy", len(v.READOUTS[ro]))
            net.load_state_dict(torch.load(v.CK / a.species / f"energy_{ro}.pt", map_location="cuda"))
            net.eval()
            net3.FAST_INFERENCE = fast
            steps, total = stage_times(net, sb, sample, cuts)
            out[f"{ro}|{mode}"] = dict(total_us=total, per_shower_us=steps, date=time.strftime("%Y-%m-%d"))
            print(f"{a.species} {ro} {mode}: {total:.1f} us/shower; " + ", ".join(
                f"{k} {100 * t / total:.1f} %" for k, t in sorted(steps.items(), key=lambda x: -x[1])), flush=True)
            del net
            torch.cuda.empty_cache()
    net3.FAST_INFERENCE = True
    f = Path(a.out) if a.out else v.RES / f"stage_time_{a.species}.json"
    f.write_text(json.dumps(out, indent=1))
    print("written to", f)


if __name__ == "__main__":
    main()
