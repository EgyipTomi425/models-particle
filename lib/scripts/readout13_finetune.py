"""Particle issue #3: short fine-tuning of a retrained old model on the readout of one partition.

--task segmentation (default): the segmentation model on the merged readout (A and B summed per channel cell).
--task energy / angle: the momentum or polar-angle model on each shower's own readout (separate layout, perfect
segmentation assumed, as in readout13_frozen.py); the frozen momentum model is biased by about +50 % on a 13-channel
readout (2026-12-01), so its cost has to be measured after the same adaptation as the segmentation's.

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
    ap.add_argument("--task", choices=("segmentation", "energy", "angle"), default="segmentation")
    a = ap.parse_args()
    if a.task in ("energy", "angle"):
        return finetune_single(a)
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


def finetune_single(a):
    """The momentum or angle model (<task>_absolute) on each shower's own readout, with the segmentation's recipe."""
    t0 = time.time()
    cuts = ro.IDENTITY if a.widths == "identity" else np.concatenate([[0], np.cumsum([int(w) for w in a.widths.split(",")])])
    package = registry.package(a.task)
    # SEPARATE_SHARED_HITS off as in readout13_frozen.py: the per-shower table has no A+B rows to split (the angle
    # pipeline would otherwise demand a cellID column; the energy pipeline found nothing to split)
    apply_overrides(package.config, {"SEPARATE_SHARED_HITS": False, "NUM_EPOCHS": a.epochs, "LR": a.lr, "SEED": 1042 + a.seed})
    cfg = package.config
    name = f"{a.task}_absolute"
    src = LIB / "cache" / "retrained" / a.set / f"{name}_seed{a.seed}" / f"{name}.pth"
    out = LIB / "cache" / "retrained" / f"{a.set}_ft_{tag_of(a.label)}" / f"{name}_seed{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    P, cells, A, B = ro.side_cells(a.set, ("train",), limit=a.n_ft + a.n_sel, seed=100 + a.seed)
    rng = np.random.default_rng(200 + a.seed)
    split = np.full(len(P), "train", dtype=object)
    split[rng.permutation(len(P))[:a.n_sel]] = "val"
    P = P.assign(split=split)
    sr = {s: ro.readout_side(cells[s], cuts) for s in "AB"}
    df = ro.table(P, None, A, B, "separate", frame="absolute", side_rows=sr)
    print(f"[{time.time() - t0:7.1f} s] {a.label} ({a.task}): {len(df):,} rows, {int((split == 'train').sum())} fine-tuning / "
          f"{int((split == 'val').sum())} selection pairs", flush=True)
    device = get_device()
    pipe = package.Pipeline(df, device, str(src), str(out / "pipeline"), train=False, coord_system="absolute")
    del df
    pipe.load()
    if a.task == "energy":
        from lib.models.energy.data import build_batches
        from lib.models.energy.training import fit as fit_energy
        train_batches = build_batches(pipe.store, pipe.table, pipe.train_ids, cfg.TRAIN_BATCH_SIZE, shuffle=True, seed=cfg.SEED)
        best, hist = fit_energy(pipe.model, train_batches, pipe.val_batches, pipe.table, device, pipe.amp, pipe.amp_dtype,
                                symmetry=pipe.symmetry())
    else:
        from lib.models.angle.training import fit as fit_angle
        train_batches = pipe._batches(pipe.train_ids, cfg.TRAIN_BATCH_SIZE, shuffle=True)
        best, hist = fit_angle(pipe.model, train_batches, pipe.val_batches, pipe.table, pipe.coord_grids, device, pipe.amp,
                               symmetry=pipe.symmetry())
    _, meta = read_checkpoint(str(src))
    meta = {k: v for k, v in meta.items() if k != "format"}
    meta["finetune"] = dict(label=a.label, widths=" ".join(map(str, np.diff(cuts))), n_ft=a.n_ft, n_sel=a.n_sel, lr=a.lr,
                            epochs=a.epochs, source=str(src), history=hist, best_source=best["source"])
    save_checkpoint(str(out / f"{name}.pth"), best["state"], **meta)
    (out / "finetune.json").write_text(json.dumps(meta["finetune"], indent=1, default=str))
    print(f"[{time.time() - t0:7.1f} s] fine-tuned ({best['source']}, score {best['score']:.5f}) -> {out}", flush=True)


if __name__ == "__main__":
    main()
