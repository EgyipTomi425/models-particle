"""One entry point for the notebook and the scripts: models by registry key, steps by flag.

    from lib import runner
    dataset, df = runner.load_dataset()
    runner.run(["segmentation_trans", "energy_local"], df, dataset, train=True)
"""

import fcntl
import gc
import json
import os
import time

import numpy as np
import torch

from . import registry
from .common import datasets
from .common.data import all_centroid_columns, export_csv, load_hits
from .common.pipeline import CSV_SUFFIXES
from .common.utils import apply_overrides, get_device, json_default
from .distill.surrogate import distill_surrogate


def load_dataset(name=None, nrows=None):
    dataset = datasets.get(name or datasets.DEFAULT_DATASET)
    return dataset, load_hits(list(dataset.paths), nrows)


def specs_from(keys):
    """Registry keys or ModelSpecs -> ModelSpecs."""
    return [registry.parse(k) if isinstance(k, str) else k for k in keys]


def build_pipeline(
    spec, df, dataset, device=None, train=False, config=None, checkpoint_dir=None, output_dir=None
):
    """checkpoint_dir / output_dir replace registry.CHECKPOINT_DIR / registry.OUTPUT_DIR."""
    package = registry.package(spec.task)
    apply_overrides(package.config, (config or {}).get(spec.task, {}))
    if spec.coord_system not in dataset.coordinate_systems:
        raise ValueError(f"{dataset.name} has no {spec.coord_system} coordinates")
    return package.Pipeline(
        df,
        device or get_device(),
        os.path.join(checkpoint_dir or registry.CHECKPOINT_DIR, f"{spec.key}.pth"),
        os.path.join(output_dir or registry.OUTPUT_DIR, spec.key),
        train=train,
        coord_system=spec.coord_system,
        source_csv_paths=list(dataset.source_paths),
    )


def summary_path(output_dir=None):
    return os.path.join(output_dir or registry.OUTPUT_DIR, "summary.json")


def _update_summary(key, summary, output_dir=None):
    """summary.json: the latest metrics of every model, read by ui/manifest.py."""
    path = summary_path(output_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # several runs may finish models at the same time
        summaries = {}
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                summaries = json.load(f)
        summaries[key] = summary
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(summaries, f, ensure_ascii=False, indent=2, default=json_default)
        os.replace(path + ".tmp", path)


def run(
    keys,
    df,
    dataset,
    device=None,
    train=False,
    validate=True,
    visualize=False,
    explain=False,
    surrogate=False,
    pysr=False,
    csv_columns=None,
    config=None,
    checkpoint_dir=None,
    output_dir=None,
    columns_dir=None,
    skip_done=False,
):
    """Train or load each model and run the chosen steps.

    train: True, False or "missing" (train only the models without a checkpoint).
    csv_columns: a dict that receives the model's per-hit CSV columns (None: skip).
    config: per-task setting overrides, e.g. {"angle": {"SHAPCAM_N_PERMUTATIONS": 512}}.
    columns_dir: also park each model's CSV columns there as <key>.npz, right away.
    skip_done: skip the models whose columns are already parked in columns_dir.
    """
    device = device or get_device()
    results = {}
    for spec in specs_from(keys):
        t0 = time.time()
        parked = os.path.join(columns_dir, f"{spec.key}.npz") if columns_dir else None
        if skip_done and parked and os.path.isfile(parked):
            print(f"\n===== {spec.key}: done earlier ({parked}), skipped =====")
            continue
        print(f"\n===== {spec.key} =====")
        checkpoint = os.path.join(checkpoint_dir or registry.CHECKPOINT_DIR, f"{spec.key}.pth")
        train_now = (not os.path.isfile(checkpoint)) if train == "missing" else bool(train)
        pipe = build_pipeline(
            spec, df, dataset, device, train_now, config, checkpoint_dir, output_dir
        )
        if train_now:
            pipe.train()
        else:
            pipe.load()
        if validate:
            pipe.validate()
        if visualize:
            pipe.visualize()
        elif explain:
            pipe.explain()
        report = None
        if surrogate:
            report = distill_surrogate(pipe, os.path.join(pipe.out_dir, "distill"), pysr=pysr)
        if csv_columns is not None or parked:
            columns = pipe.csv_columns(CSV_SUFFIXES)
            if parked:
                save_columns(columns, parked)
            if csv_columns is not None:
                csv_columns.update(columns)
        summary = pipe.save_metrics()
        summary.pop("history", None)
        if report is not None:
            summary["surrogate"] = {k: v for k, v in report.items() if k != "rules"}
        summary["dataset"] = dataset.name
        summary["seconds"] = round(time.time() - t0, 1)
        _update_summary(spec.key, summary, output_dir)
        results[spec.key] = summary
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
    return results


def save_columns(columns, path):
    """Park CSV columns on disk, so that separate processes can build one export."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez(path, **columns)
    print(f"Columns saved: {path} ({len(columns)})")


def load_columns(paths):
    """Merge .npz column files; a directory stands for every .npz in it."""
    columns = {}
    files = []
    for path in paths:
        if os.path.isdir(path):
            files += sorted(os.path.join(path, f) for f in os.listdir(path) if f.endswith(".npz"))
        else:
            files.append(path)
    for path in files:
        with np.load(path) as f:
            columns.update({k: f[k] for k in f.files})
    return columns


def export(df, dataset, csv_columns, out_path, nrows=None, drop_columns=()):
    """The dataset CSV with the centroid columns of every coordinate system and csv_columns."""
    columns = all_centroid_columns(df)
    columns.update(csv_columns)
    export_csv(
        list(dataset.paths), out_path, columns, nrows=nrows, drop_columns=drop_columns
    )
