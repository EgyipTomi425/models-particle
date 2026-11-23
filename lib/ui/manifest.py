"""The contract between lib and the visualization UI: manifest.json.

It lists the datasets, the three coordinate systems (with their CSV columns), the
explanations, every model (task x coordinate system) with its CSV columns, metrics,
figures and surrogates, the admin defaults and the figures of the "Tamás" tab. Any model
can be drawn in any coordinate system: its per-hit values are plotted on the coordinate
columns the viewer picks.

python -m lib.ui.manifest                       writes scripts/csv/manifest.json
"""

import argparse
import datetime
import json
import os

from .. import registry
from ..common import coords, datasets
from ..common.detector_views import VIEWS
from ..common.pipeline import CSV_SUFFIXES, SALIENCY_KEYS
from ..common.utils import json_default
from ..runner import summary_path
from . import settings

CSV_DIR = os.path.join(registry.LIB_DIR, "scripts", "csv")
DEFAULT_CSV = os.path.join(CSV_DIR, "hits_with_model_outputs.csv")
DEFAULT_OUT = os.path.join(CSV_DIR, "manifest.json")
COORD_VIEWS_DIR = os.path.join(registry.OUTPUT_DIR, "coordinate_systems")

REAL_DATA = {
    "absolute": dict(available="yes", note="A detektor mérési koordinátái."),
    "trans": dict(
        available="uncertain",
        note=(
            "Részecskénkénti kezdőpont kell hozzá; valós kombinált eseményben ez még "
            "nyitott kérdés."
        ),
    ),
    "local": dict(available="no", note="A valódi beesési szög kell hozzá; csak szimulációban van."),
}
EXPLANATION_STYLE = {
    "gradcam": dict(signed=False, range=[0, 1], colormap="turbo"),
    "gradcam_energy": dict(signed=False, range=[0, 1], colormap="turbo"),
    "shapcam": dict(signed=True, range=[-1, 1], colormap="RdBu_r"),
    "shapcam_energy": dict(signed=True, range=[-1, 1], colormap="RdBu_r"),
}
VALUE_MEANING = {
    "segmentation": dict(
        pred=(
            "a hit voxelének predikált A energiafrakciója (0 = B, 1 = A), az igazsághoz "
            "igazított A/B címkézéssel"
        ),
        true="a hit voxelének valódi A energiafrakciója",
    ),
    "angle": dict(
        pred="a hitet leadó részecske predikált beesési szöge θ (rad)",
        true="a hitet leadó részecske valódi θ-ja (rad)",
    ),
    "energy": dict(
        pred="a hitet leadó részecske predikált impulzusa (GeV)",
        true="a hitet leadó részecske valódi impulzusa (GeV)",
    ),
}
HEADLINE = {
    "segmentation": ("energy_weighted_mae", "overlap_core_mae", "voxel_mae"),
    "angle": ("mae_mrad", "rmse_mrad", "bias_mrad"),
    "energy": ("mae_gev", "rmse_gev", "r2"),
}


def _csv_header(path):
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return f.readline().strip().split(",")


def _files(directory, extensions=(".png", ".json", ".md")):
    if not os.path.isdir(directory):
        return []
    out = []
    for root, _dirs, names in os.walk(directory):
        for name in sorted(names):
            if name.endswith(extensions):
                out.append(os.path.relpath(os.path.join(root, name), registry.LIB_DIR))
    return sorted(out)


def _existing(path):
    return os.path.relpath(path, registry.LIB_DIR) if os.path.isfile(path) else None


def detector_views(spec):
    """{coordinate system: {explanation: PNG}}: any model can be shown in any frame."""
    folder = os.path.join(registry.OUTPUT_DIR, spec.key)
    return {
        system: {
            key: _existing(os.path.join(folder, f"{stem}_{system}.png"))
            for key, *_, stem in VIEWS
        }
        for system in coords.SYSTEMS
    }


def summary_md():
    path = os.path.join(registry.OUTPUT_DIR, "summary.md")
    return path if os.path.isfile(path) else None


def _model_entry(spec, summaries, header):
    summary = summaries.get(spec.key, {})
    columns = {s: f"{spec.key}_{s}" for s in CSV_SUFFIXES}
    headline = {}
    for source in ("validation", "tta"):
        values = summary.get(source) or {}
        headline[source] = {k: values.get(k) for k in HEADLINE[spec.task] if k in values}
    surrogate = summary.get("surrogate") or {}
    return dict(
        key=spec.key,
        task=spec.task,
        coord_system=spec.coord_system,
        label=spec.label,
        columns=columns,
        columns_in_csv=None if header is None else all(c in header for c in columns.values()),
        value_meaning=VALUE_MEANING[spec.task],
        parameters=(summary.get("config") or {}).get("parameters"),
        metrics=headline,
        surrogate=dict(
            fidelity=surrogate.get("fidelity"),
            tree_depth=surrogate.get("max_depth"),
            pysr_equation=(surrogate.get("pysr") or {}).get("equation"),
        )
        if surrogate
        else None,
        detector_views=detector_views(spec),
        figures=_files(os.path.join(registry.OUTPUT_DIR, spec.key)),
    )


def build(csv_path=DEFAULT_CSV):
    header = _csv_header(csv_path)
    summaries = {}
    if os.path.isfile(summary_path()):
        with open(summary_path(), encoding="utf-8") as f:
            summaries = json.load(f)
    specs = registry.all_specs()
    return dict(
        manifest_version=2,
        generated_at=datetime.datetime.now().isoformat(timespec="seconds"),
        csv=dict(
            path=os.path.relpath(csv_path, registry.LIB_DIR),
            exists=header is not None,
            columns=header,
        ),
        defaults=settings.load(),
        datasets=[
            dict(
                name=d.name,
                label=d.label,
                paths=list(d.paths),
                exists=d.exists(),
                coordinate_systems=list(d.coordinate_systems),
                description=d.description,
            )
            for d in datasets.DATASETS.values()
        ],
        coordinate_systems=[
            dict(
                name=s.name,
                label=s.label,
                description=s.description,
                columns=dict(zip(("x", "y", "z"), s.columns)),
                centroid_columns={
                    f"{p}_{a}": f"centroid_{p}_{a}{s.centroid_suffix}"
                    for p in ("A", "B")
                    for a in ("x", "y", "z")
                }
                | {"AB_distance": f"centroid_AB_distance{s.centroid_suffix}"},
                real_data=REAL_DATA[s.name],
                training_symmetry=[list(e) for e in s.symmetry],
            )
            for s in coords.SYSTEMS.values()
        ],
        tasks=[dict(name=t, **info) for t, info in registry.TASKS.items()],
        explanations=[
            dict(
                key=k,
                label=settings.EXPLANATIONS[k],
                column_suffix=k,
                internal_key=SALIENCY_KEYS[k],
                **EXPLANATION_STYLE[k],
            )
            for k in settings.EXPLANATIONS
        ],
        models=[_model_entry(s, summaries, header) for s in specs],
        tabs=dict(
            tamas=dict(
                label="Tamás vizualizációi",
                description=(
                    "Modellenkénti ábrák (predikció, Grad-CAM, Shap-CAM, detektornézetek, "
                    "tanulási görbék, szurrogát fák), a koordináta-rendszerek összehasonlítása "
                    "és a kiértékelés."
                ),
                coordinate_views=_files(COORD_VIEWS_DIR),
                energy_maps={
                    system: _existing(os.path.join(COORD_VIEWS_DIR, f"energy_map_{system}.png"))
                    for system in coords.SYSTEMS
                },
                groups=[
                    dict(
                        model=s.key,
                        label=s.label,
                        figures=_files(os.path.join(registry.OUTPUT_DIR, s.key)),
                    )
                    for s in specs
                ],
                evaluation=_files(os.path.join(registry.OUTPUT_DIR, "evaluation")),
                ablations=_files(os.path.join(registry.OUTPUT_DIR, "ablations"), (".json", ".md")),
                summary_table=[os.path.relpath(p, registry.LIB_DIR) for p in [summary_md()] if p],
            )
        ),
        notes=[
            "Minden modell kimenete bármelyik koordináta-rendszerben kirajzolható: a hitenkénti "
            "értékeket a választott rendszer x/y/z oszlopaira kell tenni.",
            f"{len(specs)} modell (3 feladat × 3 koordináta-rendszer); a lepárlás a modellek "
            "distill/ mappájában: szurrogát döntési fa és PySR-képlet.",
        ],
    )


def write(csv_path=DEFAULT_CSV, out_path=DEFAULT_OUT):
    manifest = build(csv_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, default=json_default)
    print(f"Manifest saved: {out_path}")
    return manifest


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()
    write(args.csv, args.out)


if __name__ == "__main__":
    main()
