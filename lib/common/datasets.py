"""The hit tables the models are trained and shown on."""

import os
from dataclasses import dataclass

DATA_DIR = "/home/user/data/simulations/regression-proton"
# On 2026-11-28 the data folders were reorganised: the files moved into subfolders of their particle folder.
_SUBDIRS = ("combined", "combined/standalone", "balanced/standalone", "raw/standalone")


def locate(path):
    """`path` if it exists, otherwise the single file of the same name in one of the particle folder's subfolders."""
    if os.path.isfile(path):
        return path
    base, name = os.path.split(path)
    hits = [os.path.join(base, s, name) for s in _SUBDIRS if os.path.isfile(os.path.join(base, s, name))]
    return hits[0] if len(hits) == 1 else path


@dataclass(frozen=True)
class Dataset:
    name: str
    label: str
    paths: tuple
    # single-particle file the combined events were drawn from (splits the rare A+B rows)
    source_paths: tuple
    coordinate_systems: tuple
    description: str = ""

    def exists(self):
        return all(os.path.isfile(p) for p in self.paths)


SOURCE_V3 = locate(os.path.join(DATA_DIR, "proton_standalone_N100000_M0_20GeV_reg_balanced_s1_v3.csv"))
PARTICLE_SOURCE_V3 = {
    particle: locate(os.path.join(
        DATA_DIR.replace("regression-proton", f"regression-{particle}"),
        f"{particle}_standalone_N100000_M0_20GeV_reg_balanced_s1_v3.csv",
    ))
    for particle in ("muon", "electron", "pion")
}

DATASETS = {
    "combined_20k_v3_coords": Dataset(
        name="combined_20k_v3_coords",
        label="20 ezer kombinált esemény (v3, abszolút + transzverzális + lokális)",
        paths=(
            locate(os.path.join(
                DATA_DIR, "proton_standalone_N20000_M0_20GeV_reg_2combined_s1_v3_coords.csv"
            )),
        ),
        source_paths=(SOURCE_V3,),
        coordinate_systems=("absolute", "trans", "local"),
        description=(
            "Ugyanazok az A+B eseménypárok, mint a combined_20k_v3-ban, kiegészítve az "
            "x/y/z_trans és x/y/z_local oszlopokkal (scripts/build_combined_coords.py)."
        ),
    ),
    "combined_20k_v3": Dataset(
        name="combined_20k_v3",
        label="20 ezer kombinált esemény (v3, csak abszolút koordináták)",
        paths=(
            locate(os.path.join(DATA_DIR, "proton_standalone_N20000_M0_20GeV_reg_2combined_s1_v3.csv")),
        ),
        source_paths=(SOURCE_V3,),
        coordinate_systems=("absolute",),
        description="Az eredeti, 18 oszlopos kombinált fájl (2026-09-08).",
    ),
}

for _particle, _source in PARTICLE_SOURCE_V3.items():
    DATASETS[f"combined_20k_v3_coords_{_particle}"] = Dataset(
        name=f"combined_20k_v3_coords_{_particle}",
        label=f"20 ezer kombinált {_particle} esemény (v3, abszolút + transzverzális + lokális)",
        paths=(
            locate(os.path.join(
                DATA_DIR.replace("regression-proton", f"regression-{_particle}"),
                f"{_particle}_standalone_N20000_M0_20GeV_reg_2combined_s1_v3_coords.csv",
            )),
        ),
        source_paths=(_source,),
        coordinate_systems=("absolute", "trans", "local"),
        description=(
            f"Önálló {_particle} forrásból generált 20 ezres A+B v3 adathalmaz, "
            "mindhárom koordinátarendszerrel."
        ),
    )

DEFAULT_DATASET = "combined_20k_v3_coords"


def get(name):
    if name not in DATASETS:
        raise KeyError(f"Unknown dataset {name!r}; choose from {list(DATASETS)}")
    return DATASETS[name]
