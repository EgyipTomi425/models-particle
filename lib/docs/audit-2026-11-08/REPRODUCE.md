**English** | [Magyar](REPRODUCE.hu.md)

# Reproducing the audit

The interpretation and the corrections are in the [XAI chapter of the README](../../README.md). The detailed results are in
`results/`; the audited models are unchanged. The audit code writes only `/tmp/lib_audit_*` files and does not modify the original model
code or weights. Fitting the small diagnostic regressors is part of the check; no neural network is retrained.

The scripts contain the original absolute paths of the audited machine; on another machine they have to be adjusted. They need the
original simulation hit files in the `/home/user/data/simulations/regression-{particle}/` directories, the project's `scripts/csv*`
exports, the metrics in `scripts/vizualizations*`, and the existing muon/electron shared-hit energy-split caches. These large data files
and caches are intentionally not included in the repository. The versions are recorded in [environment.json](results/environment.json).

The full reproduction reads tens of gigabytes of CSV, and the proton/pion voxel reconstruction needs a lot of memory. The scripts partly
reuse results in `/tmp`; for different inputs a fresh working environment, or moving the corresponding audit files aside, is needed. Run
from the `lib/` folder:

```bash
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
python docs/audit-2026-11-08/scripts/lib_audit_load_electron.py
python docs/audit-2026-11-08/scripts/lib_audit_electron.py
python docs/audit-2026-11-08/scripts/lib_audit_electron_followup.py
python docs/audit-2026-11-08/scripts/lib_audit_muon.py
python docs/audit-2026-11-08/scripts/lib_audit_muon_shape.py
python docs/audit-2026-11-08/scripts/lib_audit_cell_overlap.py
python docs/audit-2026-11-08/scripts/lib_audit_source_aggregate.py proton
python docs/audit-2026-11-08/scripts/lib_audit_source_aggregate.py pion
python docs/audit-2026-11-08/scripts/lib_audit_proton_pion_recover.py
python docs/audit-2026-11-08/scripts/lib_audit_segmentation_extended.py --particle electron --input-cache /tmp/lib_audit_electron_source.parquet --output-cache /tmp/lib_audit_electron_output.parquet --out /tmp/lib_audit_electron_segmentation_baseline.json
python docs/audit-2026-11-08/scripts/lib_audit_segmentation_extended.py --particle muon --input-cache /tmp/lib_audit_muon_combined.pkl --out /tmp/lib_audit_muon_segmentation_baseline.json
python docs/audit-2026-11-08/scripts/lib_audit_segmentation_extended.py --particle proton --input-cache /tmp/lib_audit_proton_segchunks --event-meta /tmp/lib_audit_proton_events.csv --out /tmp/lib_audit_proton_segmentation_baseline.json
python docs/audit-2026-11-08/scripts/lib_audit_segmentation_extended.py --particle pion --input-cache /tmp/lib_audit_pion_segchunks --event-meta /tmp/lib_audit_pion_events.csv --out /tmp/lib_audit_pion_segmentation_baseline.json
python docs/audit-2026-11-08/scripts/lib_audit_checks.py
python docs/audit-2026-11-08/scripts/lib_audit_momentum_windows.py
```

The proton/pion source matching is provided by particle aggregates of 100,000 rows each, built from the full original hit data. The
stored proton result was still made with a unique `(p, θ)` key rounded to eight decimals; for the pion, because the two CSVs are rounded
differently, the final script uses a nearest-neighbour match at the rounding precision. It also checks the distance of the second-nearest
candidate, every hit count and energy conservation. This gives the same source identification for both particles. For the matches, the
per-hit energy converted to float32 (as in the network's preprocessing) is summed in float64.

The preserved version of `lib_audit_proton_pion_recover.py` contains the shared definitions of the original audit by itself and, in a
fresh environment, also produces the segmentation caches of both particles; it does not depend on the early, failed intermediate script.
The final statistical procedure did not change. Because of a different but mathematically equivalent weighted-mean evaluation,
differences at machine precision can occur.

The segmentation truth is reconstructed from the exported voxel fractions for electron/proton/pion, and from the original energies and
the existing shared-hit correction for the muon. The `n_train`/`n_val` voxel counts of the saved distillation are mandatory consistency
checks. The median of the constant is taken only from the original 4000 training events of the distillation.

`results/protected_files_sha256.json` holds the fingerprints of the 114 checked original files. The small numerical export/distillation
differences that were found, and the exported particles that are missing, are described in the report. The audit does not claim that it
used new, independent test data, or that it settled every physical causal question.
