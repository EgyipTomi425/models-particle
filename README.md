**English** | [Magyar](README.hu.md)

# models-particle

Calorimeter neural-network models for the ePIC LFHCal simulation (part of the `particle` project): 3 tasks × 3 coordinate systems.

| task | model | output |
|---|---|---|
| segmentation | FractionResUNet3D + hit encoder | per voxel, the energy fraction of particle A in a combined A+B event |
| angle | AngleCNN3D | per particle, the incidence angle θ |
| momentum | ParticleCNNTransformer + hit encoder | per particle, the incoming momentum (GeV/c) |

Coordinate systems: absolute, translated (shower start at the origin), local (z' along the direction of incidence). Each of the 9 models
has a distillation (surrogate decision tree and PySR formula on physical features) and explanations (Grad-CAM, Shap-CAM). The code is
the `lib` Python package; the full description, tables and interpretation: [lib/README.md](lib/README.md).

## Contents

| path | content |
|---|---|
| `lib/registry.py`, `runner.py`, `evaluation.py` | catalogue of the 9 models, training/loading, evaluation per overlap bin |
| `lib/common/`, `lib/models/<task>/` | coordinates, datasets, split, layers; per task: model, loss, training, metrics, explanations |
| `lib/distill/` | surrogate trees and PySR, physical features |
| `lib/ui/` | UI contract (manifest, admin defaults) |
| `lib/scripts/` | running: `run_all.py`, `run_models.ipynb`, `smoke_test.py`, `ablations.py`, `build_combined_coords.py` |
| `lib/cpp/` | C++20/libcudf builder of the combined dataset |
| `lib/docs/` | literature notes (in Hungarian); the audit of the explanations (`audit-2026-11-08/`) |
| `lib/report_hu.pdf` | the team's shower-shape report (in Hungarian); its continuation: [shape-form-particle](https://github.com/EgyipTomi425/shape-form-particle) |

## Results

One results folder per particle, each with `summary.md` (summary tables), `metrics.json` per model, the distillation
(`distill/surrogate.json`, figure of the decision tree), the overlap breakdown (`evaluation/`) and the summary figures:

| particle | results |
|---|---|
| proton | [lib/scripts/vizualizations/](lib/scripts/vizualizations/summary.md) |
| electron | [lib/scripts/vizualizations_electron/](lib/scripts/vizualizations_electron/summary.md) |
| muon | [lib/scripts/vizualizations_muon/](lib/scripts/vizualizations_muon/summary.md) |
| pion | [lib/scripts/vizualizations_pion/](lib/scripts/vizualizations_pion/summary.md) |

The main tables and their interpretation are in the "Results" and "New particle datasets and results" chapters of
[lib/README.md](lib/README.md); the audit of the explanations is in `lib/docs/audit-2026-11-08/`. The generated `summary.md` files are in
Hungarian.

## Large files: GitHub release

The trained models (electron, muon, pion: 9 checkpoints each, ~20 MB per checkpoint) and the large explanation figures (Grad-CAM and
Shap-CAM detector views, 3D maps) are attached to the
[v1_2026_11 release](https://github.com/EgyipTomi425/models-particle/releases/tag/v1_2026_11); they are not part of the git history.
The weights of the first, proton run (`lib/scripts/vizualizations/`) were not kept; its results are in the repository, but rerunning it
requires `--train`.

- `checkpoints_<particle>.zip` → unpack into `lib/` (the zip contains the `checkpoints_<particle>/` folder), e.g.
  `unzip checkpoints_muon.zip -d lib/`;
- `vizualizations_<particle>.zip` → unpack into `lib/scripts/` (the zip contains the results folder; the proton folder is
  `vizualizations/`), e.g. `unzip vizualizations_muon.zip -d lib/scripts/`; together with the files in the repository this gives the
  complete results folder.

The simulation data (CSV) are not in the repository; their location is set in `lib/common/datasets.py`.

**Checksums (reproducibility).** `lib/docs/data.sha256`: SHA-256 of the simulation files the models were trained and evaluated on
(check a local copy with `cd <simulations folder> && sha256sum -c <repo>/lib/docs/data.sha256`); `lib/checkpoints.sha256`: SHA-256 of the
27 released checkpoints (after unpacking: `cd lib && sha256sum -c checkpoints.sha256`); `SHA256SUMS.txt` in the release: the zip files.
Package versions: `requirements.txt` (Python 3.10).

## Running

From the repository root (the folder that contains the `lib` package), with the simulation data in place and, for the second command,
the muon checkpoints of the release unpacked to `lib/checkpoints_muon/`:

```
python lib/scripts/smoke_test.py                                       # quick end-to-end test
python lib/scripts/run_all.py --dataset combined_20k_v3_coords_muon --checkpoint-dir lib/checkpoints_muon \
       --out-dir /tmp/vizualizations_muon --models segmentation_trans --explain     # one released model, figures to /tmp
python -m lib.ui.settings show                                         # admin defaults
```

All commands and options: [lib/README.md](lib/README.md) ("Commands").
