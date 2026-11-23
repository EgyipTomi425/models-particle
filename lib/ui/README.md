**English** | [Magyar](README.hu.md)

# UI contract (lib → visualisation front end)

The front end reads everything from `scripts/csv/manifest.json`, so nothing has to be hard-coded.
Regenerate it with `python -m lib.ui.manifest` (from the folder that contains `lib`, i.e. the repository root), or automatically at the
end of a `scripts/run_all.py --csv` / `--export-from` run.

## Data

- `csv.path`: the per-hit CSV (`scripts/csv/hits_with_model_outputs.csv`). One hit per row from the default dataset, together with the
  original columns: `x/y/z`, `x/y/z_trans`, `x/y/z_local`, `energy`, `particle_origin` etc.
- `coordinate_systems[]`: the three coordinate systems, `columns` (x/y/z → CSV column) and `centroid_columns` (the energy-weighted centre
  of showers A and B in that system). `real_data.available` is `yes` / `uncertain` / `no`: whether the system can also be built from real
  measurements (the local system needs the true incidence angle).

## Models

`models[]`: 3 tasks × 3 coordinate systems, 9 models in total. The key is e.g. `segmentation_trans` or `energy_local`.

- `columns`: the model's CSV columns: `pred`, `true`, `gradcam`, `gradcam_energy`, `shapcam`, `shapcam_energy`.
- **Any model can be shown in any coordinate system:** the per-hit values are drawn on the `columns` of the chosen system, regardless of
  the system the model was trained in.
- `value_meaning`: what `pred` and `true` mean (segmentation: the A fraction of the voxel; angle: θ in radians; energy: momentum in GeV
  of the particle that deposited the hit).
- `metrics`, `surrogate`: the main validation numbers and the fidelity (R²) of the surrogate tree.
- `columns_in_csv`: whether the model's columns are in the CSV (the checkpoints are not part of the output).
- `detector_views[<system>][<explanation>]`: a ready PNG (all events, six depth slices in 3D, in the full detector box) for any model in
  any coordinate system; `null` if not drawn yet.

## Explanations (SHAP-CAM selector)

`explanations[]`: `gradcam`, `gradcam_energy`, `shapcam`, `shapcam_energy`, each with a `column_suffix`. Grad-CAM is unsigned, in
[0, 1] (suggested colour scale: `turbo`). Shap-CAM is signed, in [−1, 1] (diverging scale `RdBu_r`: red = increases the output,
blue = decreases it).

## Defaults (admin)

The `defaults` block comes from `lib/ui/defaults.json`. If the file does not exist, the factory values apply:

| key | factory value |
|---|---|
| `default_dataset` | `combined_20k_v3_coords` (20 thousand combined events) |
| `default_model` | `segmentation_absolute` |
| `default_coordinate_system` | `trans` |
| `default_explanation` | `gradcam` |

Writing with validation (called by an admin page, or from the command line):

```
python -m lib.ui.settings show
python -m lib.ui.settings set default_model segmentation_trans --user martin
python -m lib.ui.settings reset
```

From Python: `lib.ui.settings.set_default(key, value, user)`. It raises `ValueError` for an invalid value, for example if the requested
coordinate system is not available in the dataset. After writing, the manifest has to be regenerated, or the front end reads
`defaults.json` directly.

## "Tamás's visualisations" tab

`tabs.tamas`:

- `coordinate_views`: comparison figures of the three coordinate systems (aggregated and per event).
- `energy_maps[<system>]`: the sum of the deposited energy in the same 3D slice view.
- `groups[]`: for each model, all figures (PNG), `metrics.json` and the `distill/` folder (surrogate tree, PySR formula).
- `evaluation`: validation per overlap bin and the summary of the distillation.
- `summary_table`: all models in one table (`vizualizations/summary.md`).

Paths are relative to the `lib` folder.
