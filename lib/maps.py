"""Explanation maps of every model in every coordinate system, from the per-hit CSV columns.

The per-hit Grad-CAM / Shap-CAM values do not depend on the frame they are drawn in, so any
model can be shown on the absolute, translated or local hit positions without rerunning it.
Output: vizualizations/<model>/detector_<view>_<system>.png (3D depth slices in the whole
detector box) and vizualizations/coordinate_systems/energy_map_<system>.png.
"""

import multiprocessing
import os

import numpy as np

from . import registry
from .common import coords
from .common.detector_views import VIEWS, aggregate, save_detector_views, save_energy_views

TARGETS = {
    "segmentation": "split_decisiveness",
    "angle": "predikált θ",
    "energy": "predikált impulzus",
}


def available_systems(df):
    return [n for n, s in coords.SYSTEMS.items() if all(c in df.columns for c in s.columns)]


_SHARED = {}


def _draw(task):
    key, system = task
    spec = registry.parse(key)
    shared = _SHARED
    save_detector_views(
        shared["positions"][system],
        shared["per_hit"][key],
        f"{spec.label} [{spec.key}]",
        TARGETS[spec.task],
        os.path.join(shared["out_root"], spec.key),
        system,
        energy=shared["energy"],
        agg=shared["aggs"][system],
    )
    return key, system


def draw_all(df, columns, out_root=None, keys=None, workers=9):
    """Every model x coordinate system in parallel processes (fork: the arrays are shared)."""
    out_root = out_root or registry.OUTPUT_DIR
    systems = available_systems(df)
    positions = {
        name: tuple(df[c].to_numpy(np.float64) for c in coords.get(name).columns)
        for name in systems
    }
    energy = df["energy"].to_numpy(np.float64)
    aggs = {name: aggregate(*positions[name], name) for name in systems}
    views_dir = os.path.join(out_root, "coordinate_systems")
    os.makedirs(views_dir, exist_ok=True)
    for name in systems:
        save_energy_views(positions[name], energy, views_dir, name, "összes esemény", aggs[name])
    per_hit = {}
    for spec in registry.all_specs():
        if keys is not None and spec.key not in keys:
            continue
        if all(f"{spec.key}_{v[0]}" in columns for v in VIEWS):
            per_hit[spec.key] = {v[0]: columns[f"{spec.key}_{v[0]}"] for v in VIEWS}
            os.makedirs(os.path.join(out_root, spec.key), exist_ok=True)
    _SHARED.update(
        positions=positions, energy=energy, aggs=aggs, per_hit=per_hit, out_root=out_root
    )
    tasks = [(key, name) for key in per_hit for name in systems]
    with multiprocessing.get_context("fork").Pool(max(1, min(workers, len(tasks)))) as pool:
        for key, name in pool.imap_unordered(_draw, tasks):
            print(f"Detector views done: {key} in {name}")
    _SHARED.clear()
