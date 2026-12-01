"""Retrain the lib's old models on a balanced pair set (lib/pairgen), without the contribution time.

One run = one model (task x coordinate system) and one seed:
- the old architecture, input transformations and training settings (config of lib/models/<task>), except that
  no model reads the contribution time (USE_TIME_CHANNEL / USE_TIME_FEATURE off) and the A/B split of shared
  cells comes from the shower store (no source-file lookup);
- training on the train pairs, checkpoint selection on the val pairs (the lib's fit);
- then a single evaluation on the test pairs with the saved checkpoint.
Layouts (lib/pairgen/hits.py): segmentation in absolute coordinates gets merged cells (one row per cell, fractional
A share); the angle and energy models and segmentation in the trans/local frames get the A and B cells as
separate rows, as the old combined files did after splitting their A+B rows.

    python lib/scripts/retrain_old_models.py --task segmentation --frame absolute --seed 0 [--set pp_k0.2]
Output: lib/cache/retrained/<set>/<task>_<frame>_seed<seed>/ (checkpoint, metrics.json, test/metrics.json, run.json)
"""

import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lib import registry  # noqa: E402
from lib.common.utils import apply_overrides, get_device, json_default  # noqa: E402
from lib.pairgen import hits as ph  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", default="pp_k0.2")
    ap.add_argument("--task", choices=("segmentation", "angle", "energy"), required=True)
    ap.add_argument("--frame", choices=("absolute", "trans", "local"), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None, help="default: the model's NUM_EPOCHS")
    ap.add_argument("--limit", type=int, default=None, help="at most this many pairs per split (tests)")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "cache" / "retrained"))
    ap.add_argument("--test-only", action="store_true",
                    help="skip the training: evaluate the saved checkpoint on the test pairs and write run.json (e.g. after "
                         "the test step failed); the val metrics are read from metrics.json")
    ap.add_argument("--readout-aug", action="store_true",
                    help="segmentation/absolute only: read every train/val pair out with a random partition (readout-aware model)")
    a = ap.parse_args()
    t0 = time.time()
    package = registry.package(a.task)
    overrides = {"SEED": 42 + a.seed, "SEPARATE_SHARED_HITS": False}
    if a.epochs:
        overrides["NUM_EPOCHS"] = a.epochs
    apply_overrides(package.config, overrides)
    cfg = package.config
    assert not getattr(cfg, "USE_TIME_CHANNEL", False) and not getattr(cfg, "USE_TIME_FEATURE", False), "time input is on"
    mode = "merged" if (a.task == "segmentation" and a.frame == "absolute") else "separate"
    if a.readout_aug and not (a.task == "segmentation" and a.frame == "absolute"):
        raise SystemExit("--readout-aug is for segmentation in absolute coordinates")
    out = Path(a.out) / (a.set + ("_aware" if a.readout_aug else "") + (f"_limit{a.limit}" if a.limit else "")) / f"{a.task}_{a.frame}_seed{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / f"{a.task}_{a.frame}.pth"
    device = get_device()
    if a.test_only:
        if not ckpt.exists() or not (out / "metrics.json").exists():
            raise SystemExit(f"--test-only: no checkpoint and metrics.json in {out}")
        val = json.loads((out / "metrics.json").read_text())
    elif a.readout_aug:
        from lib.pairgen import readout as ro
        from lib.pairgen import readout_var as rv
        P, cells, A, B = ro.side_cells(a.set, ("train", "val"), limit=a.limit, seed=a.seed)
        cuts = rv.mixed_partitions(len(P), np.random.default_rng(300 + a.seed), rv.candidate_pool(a.set))
        np.save(out / "partitions.npy", cuts)
        df = ro.table(P, rv.readout_merged_multi(cells, cuts), A, B, "merged")
    else:
        df = ph.pair_hits(a.set, ("train", "val"), mode, frames=(a.frame,), limit=a.limit, seed=a.seed)
    if not a.test_only:
        print(f"[{time.time() - t0:7.1f} s] {a.task}_{a.frame} seed {a.seed}: {len(df):,} hit rows ({mode}), "
              f"{df.event_number.nunique():,} pairs", flush=True)
        pipe = package.Pipeline(df, device, str(ckpt), str(out), train=True, coord_system=a.frame)
        del df
        gc.collect()
        pipe.train()
        pipe.validate()
        val = pipe.save_metrics()
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
    print(f"[{time.time() - t0:7.1f} s] trained; now the test pairs", flush=True)
    # the lib's validation code evaluates the events marked "val": the test pairs are marked so; a few train pairs
    # stay in the table because the pipelines also look at their training events (statistics come from the checkpoint)
    df = ph.pair_hits(a.set, ("train", "test"), mode, frames=(a.frame,), limit=a.limit or None, as_val=("test",),
                      seed=a.seed)
    keep_train = df[df.split == "train"].event_number.drop_duplicates().iloc[:64]
    df = df[(df.split == "val") | df.event_number.isin(keep_train)].reset_index(drop=True)
    pipe = package.Pipeline(df, device, str(ckpt), str(out / "test"), train=False, coord_system=a.frame)
    del df
    gc.collect()
    pipe.load()
    pipe.validate()
    test = pipe.save_metrics()
    run = dict(set=a.set, task=a.task, frame=a.frame, seed=a.seed, layout=mode, epochs=cfg.NUM_EPOCHS, limit=a.limit,
               seconds=round(time.time() - t0, 1), checkpoint=str(ckpt))
    (out / "run.json").write_text(json.dumps(dict(run=run, val=val, test=test), indent=1, default=json_default))
    print(f"[{time.time() - t0:7.1f} s] done -> {out}", flush=True)


if __name__ == "__main__":
    main()
