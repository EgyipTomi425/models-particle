"""The model catalogue: 3 tasks x 3 coordinate systems.

A model's key ("segmentation_trans", "energy_local", ...) names its checkpoint, its output
folder and the prefix of its CSV columns.
"""

import os
from dataclasses import dataclass

from .common import coords

LIB_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_DIR = os.path.join(LIB_DIR, "checkpoints")
OUTPUT_DIR = os.path.join(LIB_DIR, "scripts", "vizualizations")

TASKS = {
    "segmentation": dict(
        label="Szegmentáció (A/B energiafrakció voxelenként)",
        unit="A-frakció",
        target="voxelenkénti A energiafrakció",
    ),
    "angle": dict(
        label="Beesési szög (θ) regresszió részecskénként",
        unit="rad",
        target="incoming_theta",
    ),
    "energy": dict(
        label="Impulzus regresszió részecskénként",
        unit="GeV",
        target="incoming_momentum",
    ),
}


@dataclass(frozen=True)
class ModelSpec:
    task: str
    coord_system: str

    def __post_init__(self):
        if self.task not in TASKS:
            raise KeyError(f"Unknown task {self.task!r}; choose from {list(TASKS)}")
        coords.get(self.coord_system)

    @property
    def key(self):
        return f"{self.task}_{self.coord_system}"

    @property
    def checkpoint(self):
        return os.path.join(CHECKPOINT_DIR, f"{self.key}.pth")

    @property
    def out_dir(self):
        return os.path.join(OUTPUT_DIR, self.key)

    @property
    def label(self):
        return f"{TASKS[self.task]['label']} — {coords.get(self.coord_system).label}"


def all_specs():
    return [ModelSpec(t, c) for t in TASKS for c in coords.SYSTEMS]


def parse(key):
    task, _, system = key.partition("_")
    return ModelSpec(task, system)


def package(task):
    from .models import angle, energy, segmentation

    return {"segmentation": segmentation, "angle": angle, "energy": energy}[task]
