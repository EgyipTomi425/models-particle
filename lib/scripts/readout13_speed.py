"""Particle issue #3: predictions per second of the old networks and of the x-y networks, network forward only.

The time of the network's forward pass alone (inputs already built on the GPU, CUDA-synchronised before and after every
call), summed over the evaluation batches of 2048 test pairs; the first 3 batches (warm-up) are left out. The old
networks run inside their own pipelines (lib/models/<task>, absolute coordinates, without test-time augmentation),
with their own evaluation batch size (segmentation 64 events, momentum and angle 128 showers) and mixed precision;
the x-y networks with the same batch sizes and bf16 autocast. A readout does not change the old networks' input (the
32^3 grid), so the fine-tuned ones have the baseline's speed. Run it on an otherwise idle GPU.

    python lib/scripts/readout13_speed.py
Output: lib/readout/results/readout13/<set>/speed.csv
"""

import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import gc  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import registry  # noqa: E402
from lib.common.utils import apply_overrides, get_device  # noqa: E402
from lib.pairgen import hits as ph  # noqa: E402
from lib.readout.xyclsz import XYClsZReg  # noqa: E402
import arch_pairs as ap  # noqa: E402
import arch_single as asg  # noqa: E402

LIB = Path(__file__).resolve().parents[1]
SET, N_PAIRS, WARM = "pp_k0.2", 2048, 3
W_HW1 = [3, 2, 2, 2, 2, 3, 3, 3, 8, 8, 8, 8, 8]


def rate(sizes, times):
    return float(np.sum(sizes[WARM:]) / np.sum(times[WARM:]))


def old_network(task, mode):
    package = registry.package(task)
    apply_overrides(package.config, {"SEED": 42, "SEPARATE_SHARED_HITS": False, "USE_TTA_FINAL_EVAL": False})
    df = ph.pair_hits(SET, ("train", "test"), mode, frames=("absolute",), limit=N_PAIRS, as_val=("test",), seed=0)
    keep_train = df[df.split == "train"].event_number.drop_duplicates().iloc[:64]
    df = df[(df.split == "val") | df.event_number.isin(keep_train)].reset_index(drop=True)
    ck = LIB / "cache" / "retrained" / SET / f"{task}_absolute_seed0" / f"{task}_absolute.pth"
    with tempfile.TemporaryDirectory() as tmp:
        pipe = package.Pipeline(df, get_device(), str(ck), tmp, train=False, coord_system="absolute")
        pipe.load()
        fwd, sizes, times = pipe.model.forward, [], []

        def timed(x, *args, **kw):
            torch.cuda.synchronize()
            t = time.perf_counter()
            out = fwd(x, *args, **kw)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
            sizes.append(x.shape[0])
            return out

        pipe.model.forward = timed
        pipe.validate()
        n_par = sum(p.numel() for p in pipe.model.parameters())
        del pipe
    gc.collect()
    torch.cuda.empty_cache()
    return n_par, rate(np.array(sizes), np.array(times)), len(sizes)


@torch.no_grad()
def xy_network(model, batches, pos):
    model.eval()
    sizes, times = [], []
    for tb in batches:
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(tb, pos, None)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
        sizes.append(int(tb["B"]))
    return sum(p.numel() for p in model.parameters()), rate(np.array(sizes), np.array(times)), len(sizes)


def main():
    rows = []
    for task, mode, unit in (("segmentation", "merged", "events"), ("energy", "separate", "showers"), ("angle", "separate", "showers")):
        n_par, r, nb = old_network(task, mode)
        rows.append(dict(network=f"old {task} (FractionResUNet3D / ParticleCNNTransformer / AngleCNN3D)", task=task,
                         parameters=n_par, per_second=r, unit=unit, batches=nb))
        print(rows[-1], flush=True)
    cuts = np.concatenate([[0], np.cumsum(W_HW1)])
    _, store, _, _ = ap.build_stores(SET, limit=N_PAIRS, train=False, split="test")
    ids = torch.arange(N_PAIRS, device="cuda")
    batches = [ap.Merged(store).batch(ids[s:s + 64], cuts) for s in range(0, N_PAIRS, 64)]
    for name, model in (("x-y segmentation, shared filters", ap.make_model("xyclsz3")),
                        ("x-y segmentation, per-channel filters", ap.make_model("xyclsz4", n_channels=len(W_HW1)))):
        n_par, r, nb = xy_network(model, batches, store.pos.float())
        rows.append(dict(network=name, task="segmentation", parameters=n_par, per_second=r, unit="events", batches=nb))
        print(rows[-1], flush=True)
    del batches, store
    p = pd.read_csv(LIB / "cache" / "pairgen_out" / SET / "pairs.csv")
    tp = p[p.split == "test"].sort_values("pair").iloc[:N_PAIRS]
    sh = np.stack([tp.index_a.to_numpy(), tp.index_b.to_numpy()], 1).reshape(-1)
    st = asg.ShowerStore("0.2", sh)
    loc = torch.as_tensor(st.local[sh], device="cuda")
    batches = [st.batch(loc[s:s + 128], cuts) for s in range(0, len(loc), 128)]
    for name, model in (("x-y momentum/angle, shared filters", XYClsZReg("energy").cuda()),
                        ("x-y momentum/angle, per-channel filters", XYClsZReg("energy", per_channel=len(W_HW1)).cuda())):
        n_par, r, nb = xy_network(model, batches, st.pos)
        rows.append(dict(network=name, task="energy/angle", parameters=n_par, per_second=r, unit="showers", batches=nb))
        print(rows[-1], flush=True)
    out = LIB / "readout" / "results" / "readout13" / SET / "speed.csv"
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.6g")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
