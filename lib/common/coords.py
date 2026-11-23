"""The three coordinate systems of the hit tables.

absolute  detector coordinates (x, y, z)
trans     translation only: each particle's shower origin, the energy-weighted centroid
          of its first (lowest-z) layer, moved to (0, 0, 0)
local     translation + rotation: z' runs along the incident direction (theta, phi);
          needs the true incident angle, so it only exists for simulation

The formula is Robi's calculate_event_local_coordinates (/home/user/robi/core.py),
explained in /home/user/robi/analysis/local-coords.ipynb. In a combined A+B event every
hit is expressed in the frame of the particle that produced it, so in trans/local the two
showers are superimposed on the same origin.

A model trained in one system can be looked at in any other: its per-hit outputs are
plotted on whichever coordinate columns the viewer picks.
"""

from dataclasses import dataclass

import numpy as np

# Symmetry elements (k, flip): rot90 k times in the x-y plane, then x -> -x.
D4 = tuple((k, flip) for k in range(4) for flip in (False, True))
# (2, True) is x -> -x twice and y -> -y: the mirror y -> -y.
MIRROR_Y = ((0, False), (2, True))


@dataclass(frozen=True)
class CoordinateSystem:
    name: str
    columns: tuple
    label: str
    description: str
    # Lattice symmetries of the voxel grid used for augmentation and TTA. In the local
    # frame the calorimeter layers are tilted along x' by the incident angle, so only the
    # mirror across the plane of incidence (y' -> -y') keeps the physics unchanged.
    symmetry: tuple
    # "mean": per-axis mean/std (detector frame); "origin": x and y centred on the
    # shower axis with one shared scale, so the grid symmetries are exact
    standardization: str
    needs_true_angle: bool
    needs_particle_labels: bool
    centroid_suffix: str


SYSTEMS = {
    "absolute": CoordinateSystem(
        name="absolute",
        columns=("x", "y", "z"),
        label="Abszolút (detektor) koordináták",
        description="A detektor x, y, z koordinátái.",
        symmetry=D4,
        standardization="mean",
        needs_true_angle=False,
        needs_particle_labels=False,
        centroid_suffix="",
    ),
    "trans": CoordinateSystem(
        name="trans",
        columns=("x_trans", "y_trans", "z_trans"),
        label="Transzverzális (eltolt) koordináták",
        description=(
            "Csak eltolás: minden részecske záporának kezdőpontja (az első réteg "
            "energiával súlyozott középpontja) az origóba kerül. A két zápor egymásra "
            "kerül, ez az összeadás szempontjából érdekes."
        ),
        symmetry=D4,
        standardization="origin",
        needs_true_angle=False,
        needs_particle_labels=True,
        centroid_suffix="_trans",
    ),
    "local": CoordinateSystem(
        name="local",
        columns=("x_local", "y_local", "z_local"),
        label="Lokális (eltolt + forgatott) koordináták",
        description=(
            "Eltolás és forgatás: z' a beesési irány mentén fut. A beesési szög "
            "ismerete kell hozzá, ezért csak szimulációban létezik."
        ),
        symmetry=MIRROR_Y,
        standardization="origin",
        needs_true_angle=True,
        needs_particle_labels=True,
        centroid_suffix="_local",
    ),
}

DEFAULT_SYSTEM = "absolute"


def get(name):
    if name not in SYSTEMS:
        raise KeyError(f"Unknown coordinate system {name!r}; choose from {list(SYSTEMS)}")
    return SYSTEMS[name]


def all_columns():
    return [c for system in SYSTEMS.values() for c in system.columns]


def with_model_coordinates(df, system):
    """A copy of the hit table whose x, y, z are the given system's coordinates."""
    columns = get(system).columns
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(
            f"Coordinate system {system!r} needs the columns {missing}; "
            "use a dataset built with scripts/build_combined_coords.py"
        )
    out = df.copy()
    if columns != ("x", "y", "z"):
        for target, source in zip(("x", "y", "z"), columns):
            out[target] = df[source].to_numpy()
    return out


def standardization_stats(df, system):
    """Centre and scale of the model coordinates (df already carries them as x, y, z)."""
    mode = get(system).standardization
    means = {c: float(df[c].mean()) for c in ("x", "y", "z")}
    stds = {c: float(df[c].std()) for c in ("x", "y", "z")}
    if mode == "origin":
        shared = float(np.sqrt(0.5 * (stds["x"] ** 2 + stds["y"] ** 2)))
        means["x"] = means["y"] = 0.0
        stds["x"] = stds["y"] = shared
    elif mode != "mean":
        raise ValueError(f"Unknown standardization {mode!r}")
    for c in ("x", "y", "z"):
        if not stds[c] > 0:
            raise ValueError(f"{c} std <= 0")
    return {
        "x_mean": means["x"],
        "y_mean": means["y"],
        "z_mean": means["z"],
        "x_std": stds["x"],
        "y_std": stds["y"],
        "z_std": stds["z"],
    }


def local_from_translated(dx, dy, dz, theta, phi):
    """Robi's rotation R(theta, phi) applied to translated coordinates."""
    ct, st, cp, sp = np.cos(theta), np.sin(theta), np.cos(phi), np.sin(phi)
    x_local = dx * ct * cp + dy * ct * sp - dz * st
    y_local = -dx * sp + dy * cp
    z_local = dx * st * cp + dy * st * sp + dz * ct
    return x_local, y_local, z_local
