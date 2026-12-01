"""Particle issue #3: short fine-tuning of the retrained segmentation model on the readout of one partition.

The frozen 60-layer model sees broadcast plateaus it never saw in training. On the control sample, where a partition
mixes nothing, most of its loss is already there, so the frozen measurement mixes the information loss with this
out-of-distribution effect. A short fine-tuning on the readout of the partition removes most of it. For every
partition the same budget is used, and the 60 layers get the same fine-tuning as the control:
- the retrained model (seed s) is loaded with its own input statistics (coordinates, energy, hit scale are not
  recomputed, so the normalisation stays as in training);
- --n-ft train pairs, read out with the partition, are trained on for NUM_EPOCHS = 1 with LR = --lr (OneCycle, EMA and
  lattice augmentation as in the training recipe);
- the checkpoint is chosen on --n-sel other train pairs (also read out), never on val_opt;
- the state is saved with the original checkpoint's meta in cache/retrained/<set>_ft_<tag>/segmentation_absolute_seed<s>/,
  where readout13_frozen.py evaluates it on val_opt (--ckpt-set).

    python lib/scripts/readout13_finetune.py --label "near uniform" --widths 5,4,5,4,5,5,4,5,5,4,5,4,5 [--seed 0]
"""

import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lib import registry  # noqa: E402
from lib.common.pipeline import read_checkpoint, save_checkpoint  # noqa: E402
from lib.common.utils import apply_overrides, get_device  # noqa: E402
from lib.models.segmentation.training import fit  # noqa: E402
from lib.pairgen import readout as ro  # noqa: E402

LIB = Path(__file__).resolve().parents[1]


def tag_of(label):
    return re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_").lower()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", default="pp_k0.2")
    ap.add_argument("--label", required=True)
    ap.add_argument("--widths", required=True, help="w1,w2,... or 'identity' for the 60 layers")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-ft", type=int, default=20000)
    ap.add_argument("--n-sel", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=1)
    a = ap.parse_args()
    t0 = time.time()
    cuts = ro.IDENTITY if a.widths == "identity" else np.concatenate([[0], np.cumsum([int(w) for w in a.widths.split(",")])])
    package = registry.package("segmentation")
    apply_overrides(package.config, {"SEPARATE_SHARED_HITS": False, "NUM_EPOCHS": a.epochs, "LR": a.lr, "SEED": 1042 + a.seed})
    cfg = package.config
    src = LIB / "cache" / "retrained" / a.set / f"segmentation_absolute_seed{a.seed}" / "segmentation_absolute.pth"
    out = LIB / "cache" / "retrained" / f"{a.set}_ft_{tag_of(a.label)}" / f"segmentation_absolute_seed{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    # train pairs only: a reproducible random subset, of which n_sel select the checkpoint
    P, cells, A, B = ro.side_cells(a.set, ("train",), limit=a.n_ft + a.n_sel, seed=100 + a.seed)
    rng = np.random.default_rng(200 + a.seed)
    split = np.full(len(P), "train", dtype=object)
    split[rng.permutation(len(P))[:a.n_sel]] = "val"
    P = P.assign(split=split)
    m = ro.readout_merged(cells, cuts)
    df = ro.table(P, m, A, B, "merged")
    print(f"[{time.time() - t0:7.1f} s] {a.label}: {len(df):,} rows, {int((split == 'train').sum())} fine-tuning / "
          f"{int((split == 'val').sum())} selection pairs", flush=True)
    device = get_device()
    pipe = package.Pipeline(df, device, str(src), str(out / "pipeline"), train=False, coord_system="absolute")
    del df
    pipe.load()
    train_batches = pipe.voxels.batches(pipe.train_ids, cfg.TRAIN_BATCH_SIZE, True, cfg.SEED)
    best, _, hist = fit(pipe.model, train_batches, pipe.val_batches, pipe.coord_grids, pipe.energy_mean, pipe.energy_std,
                        device, pipe.amp, symmetry=pipe.symmetry())
    _, meta = read_checkpoint(str(src))
    meta = {k: v for k, v in meta.items() if k != "format"}
    meta["finetune"] = dict(label=a.label, widths=" ".join(map(str, np.diff(cuts))), n_ft=a.n_ft, n_sel=a.n_sel, lr=a.lr,
                            epochs=a.epochs, source=str(src), history=hist, best_source=best["source"])
    save_checkpoint(str(out / "segmentation_absolute.pth"), best["state"], **meta)
    (out / "finetune.json").write_text(json.dumps(meta["finetune"], indent=1, default=str))
    print(f"[{time.time() - t0:7.1f} s] fine-tuned ({best['source']}, score {best['score']:.5f}) -> {out}", flush=True)
    del pipe
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
