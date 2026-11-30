**English** | [Magyar](README.hu.md)

# lib — calorimeter models (3 tasks × 3 coordinate systems)

| task | model | output |
|---|---|---|
| `segmentation` | FractionResUNet3D + hit encoder | per-voxel energy fraction of A in the combined A+B event |
| `angle` | AngleCNN3D | per-particle incidence angle θ |
| `energy` | ParticleCNNTransformer + hit encoder | per-particle momentum (GeV) |

## Coordinate systems (`common/coords.py`)

- `absolute`: x, y, z.
- `trans`: translation only; the starting point of the shower is moved to the origin.
- `local`: translation + rotation; z' runs along the direction of incidence, which requires the true angle.

Each of the 9 (task, coordinate) pairs has a distillation: a surrogate decision tree and a PySR formula
in physical units (`distill/`). The input is a 32³ voxel grid (±3σ window in the model's own
coordinates). The physical voxel size differs by particle and by frame: for example, the transverse
resolution of the muon energy model is 237 mm in absolute, 34.7 mm in translated and 5.48 mm in local
coordinates. The same grid size does not imply the same physical resolution. Hits outside the window
are clamped into the edge voxel by the code, not deleted.

## Architecture in brief

- **Width and parameter count:**
  - segmentation: 32/80/160 channels; in the translated and local frames with a particle-query
    head, 5.90 M parameters, in the absolute frame without it, 5.66 M;
  - angle: 40/80/160 channels, 4.72 M;
  - energy: CNN 56 (BatchNorm, with statistics recomputed for the EMA weights), transformer
    d = 288, 4³ tokens per scale, 5.02 M.
  The grid size is stored in the checkpoint.
- **Particle-query head (segmentation, `model.ParticleQueryHead`, in the translated and local
  frames):**
  - two interchangeable queries read, via cross-attention, two internal feature maps of the network
    at half and quarter resolution;
  - their dot product with the voxel embedding is added to the U-Net voxel logit through a small gate;
  - the head thus decides the fate of a voxel from the global picture of the two showers
    (Mask2Former, Slot Attention, deep clustering).
- **Time channel (angle):** time relative to the first voxel of the particle; the shower propagates
  in the direction of incidence, so the direction of time is a second carrier of the angle.
- **Hit encoder:** `common/layers.py: VoxelHitEncoder`, PointNet/PVCNN-style. In each voxel the
  highest-energy hits are encoded by a shared MLP, followed by mean and max pooling.
  The number of slots is 16 in the absolute frame and 4 in the translated and local frames. At 32³
  there are on average 5.1 and 1.4 hits per voxel, respectively; the 99th percentile is 31 and 3,
  respectively.
  - segmentation: energy, xy radius within the voxel, z offset;
  - energy: the same, plus the time relative to the first hit of the shower (software compensation).
- **Symmetry:** augmentation and TTA use the actual symmetries of the coordinate system.
  In the absolute and translated frames this is D4, in the local frame only the y' reflection.
- **Data path:** the data reside on the GPU; there is no DataLoader. The occupied voxels are stored
  per event in CSR rows (`common/voxels.py: SparseVoxels`, `VoxelTable` for segmentation). The
  dense 32³ input is built only per batch, on the GPU (`LazyBatch`).
- **Explanations:**
  - Grad-CAM;
  - Shap-CAM is exact for segmentation and runs on the occupied voxels for the angle model.
    For the energy model the players are 4×4×4 voxel blocks, and the φ of a block is distributed
    over the voxels according to their energy; the sum of the φ values thus remains p − p_alap.
- **Split:** grouped by source shower (`common/splits.py`); no source shower can be in both the
  training and the validation set.
- Background to the decisions: `docs/literature.md`.

Despite the name `energy`, the target variable is the incident **momentum**, `p` (GeV/c),
not the total or kinetic energy. In the earlier tables the "GeV" unit of the momentum error is to be
read in natural units; `E_sum` is the detected energy in GeV.

## Results (2026-09-24)

Setup:
- 32³ input, 8 epochs, one H200 GPU;
- validation grouped by source shower: 4,065 combined events, i.e. 8,130 particles;
- detailed tables and figures: `scripts/vizualizations/summary.md` and `evaluation/`.

### Accuracy (validation)

| model | parameters | main metric | with TTA | additional |
|---|---|---|---|---|
| `segmentation_absolute` | 5,661,932 | E-weighted MAE 0.1263 | 0.1273 | overlap-core MAE 0.248 |
| `segmentation_trans` | 5,900,429 | E-weighted MAE 0.2135 | 0.2120 | overlap-core MAE 0.233 |
| `segmentation_local` | 5,900,429 | E-weighted MAE 0.2277 | 0.2288 | overlap-core MAE 0.233 |
| `angle_absolute` | 4,722,922 | MAE 1.96 mrad | 1.93 mrad | RMSE 6.8 mrad, bias −0.1 mrad |
| `angle_trans` | 4,722,922 | MAE 63.6 mrad | 62.7 mrad | RMSE 92.5 mrad, bias +11.9 mrad |
| `angle_local` | 4,722,922 | MAE 16.7 mrad | 16.3 mrad | RMSE 34.1 mrad, bias +0.6 mrad |
| `energy_absolute` | 5,022,743 | MAE 1.177 GeV | 1.145 GeV | RMSE 2.02 GeV, R² 0.879 |
| `energy_trans` | 5,022,743 | MAE 1.130 GeV | 1.113 GeV | RMSE 2.11 GeV, R² 0.867 |
| `energy_local` | 5,022,743 | MAE 1.074 GeV | 1.065 GeV | RMSE 1.89 GeV, R² 0.893 |

### Hit-level validation by overlap bin

| model | all | 0% | 10% | 20% | 30% | 40–100% |
|---|---|---|---|---|---|---|
| `segmentation_absolute` (E-MAE) | 0.127 | 0.014 | 0.101 | 0.285 | 0.213 | 0.163 |
| `segmentation_trans` (E-MAE) | 0.214 | 0.154 | 0.221 | 0.275 | 0.252 | 0.207 |
| `segmentation_local` (E-MAE) | 0.229 | 0.197 | 0.227 | 0.278 | 0.238 | 0.183 |
| `angle_absolute` (mrad) | 1.93 | 2.28 | 1.98 | 1.35 | 1.91 | 2.40 |
| `angle_trans` (mrad) | 63.2 | 63.7 | 65.1 | 50.9 | 64.6 | 118.9 |
| `angle_local` (mrad) | 16.0 | 18.5 | 13.2 | 8.1 | 29.9 | 52.6 |
| `energy_absolute` (GeV) | 1.18 | 1.21 | 1.03 | 1.18 | 1.61 | 1.74 |
| `energy_trans` (GeV) | 1.14 | 1.12 | 0.94 | 1.08 | 1.87 | 2.37 |
| `energy_local` (GeV) | 1.08 | 1.09 | 0.93 | 1.05 | 1.63 | 1.74 |
| events evaluated in the export | 4,054 | 1,297 | 1,384 | 1,002 | 204 | 167 |

### Distillation (surrogate tree, depth 4, and PySR)

The R² of the tree is measured on the validation events against the network's own predictions. The
"tree on truth" is a **separate** tree with the same settings, trained directly on the truth; it is
not the error of the distilled tree measured against the truth, nor a proven capacity limit.
For segmentation, the distillation target is `d = |2f_A − 1|` and its metric is the unweighted
voxel MAE; the main metric, by contrast, is the energy-weighted fraction error of `f_A`.

| model | tree R² vs. network | tree R² on truth | most important features | PySR formula (in physical units) | PySR R² |
|---|---|---|---|---|---|
| `segmentation_absolute` | 0.161 | 0.213 | r from the centroid, voxel count, z | 0.047·√voxelszám | ≈ 0 |
| `segmentation_trans` | 0.078 | 0.741 | spread, neighbour E, depth | (no meaningful formula) | < 0 |
| `segmentation_local` | 0.092 | 0.415 | z, E fraction, neighbours | (no meaningful formula) | 0.08 |
| `angle_absolute` | 0.991 | 0.990 | centroid θ | θ ≈ 1.008 · θ_súlypont | 0.996 |
| `angle_trans` | 0.303 | 0.171 | rms_z, rms_r, centroid θ | — | 0.06 |
| `angle_local` | 0.133 | 0.122 | rms_z, first layer, rms_r | — | ≈ 0 |
| `energy_absolute` | 0.902 | 0.821 | E_sum, hit count, centroid r | p ≈ 29.5 · E_sum + 0.0024 · r | 0.81 |
| `energy_trans` | 0.832 | 0.730 | E_sum, hit count, rms_r | p ≈ 26.1 · √E_sum | 0.80 |
| `energy_local` | 0.814 | 0.728 | E_sum, hit count, rms_z | p ≈ 26.2 · √E_sum | 0.77 |

### Speed (H200, network forward pass only, mixed precision, without TTA)

| model | throughput |
|---|---|
| segmentation | ~1,050 combined events/s (the query head slows it down by ~3%) |
| angle | ~980 particles/s |
| energy | ~6,800 particles/s |

TTA divides this by 8 in the absolute and translated frames and by 2 in the local frame. Grad-CAM and
Shap-CAM are slower: segmentation runs at ~30, angle at ~20–40 and energy at ~30 events/s alone on
the GPU.

### Interpretation and limitations

- **Input:** only segmentation receives the combined (A+B) event. The angle and energy models receive
  the hits of each particle separately, split by the true label (`particle_origin`); the energy of
  cells hit by both particles is divided into A and B parts based on the source file
  (`common/shared_hits.py`). Their input therefore contains no overlap: their accuracy assumes
  perfect segmentation, and in a segmentation → angle/energy chain the segmentation error would add
  to it. Their differences between the overlap bins come from the composition of the bins.
- **Energy:** in the 40–100% overlap bin the particles have low momentum (mean ≈ 3.2 GeV) and deposit
  almost nothing (~8 MeV); in the 30% bin they are also softer than average (mean ≈ 7.9 GeV, ≈ 0.12 GeV deposited). The larger error may be related to the
  information-poor input and to the composition of the sample; this alone does not rule out a
  model error.
- **Angle:**
  - In the absolute frame 1.9 mrad. The network essentially refines the polar angle of the centroid
    (according to the PySR formula, θ ≈ 1.008 · θ_súlypont).
  - The local frame rotates by the true incidence angle, so the ~16 mrad is not a genuine
    measurement accuracy: the angle can be read off from the tilt of the layers.
  - The translated frame gives ~63 mrad: without the impact point, the model can rely only on the
    shape and timing of the shower. The error, however, also includes effects of the model and of
    the preprocessing.
- **Segmentation:**
  - The network is indecisive. The energy-weighted |2f − 1| is 0.69 / 0.74 / 0.74 in the
    prediction (absolute / translated / local) and 0.86 / 0.95 / 0.94 in the truth. The network
    places 31 / 19 / 18% of the energy in the 0.3–0.7 band, the truth only 11 / 4 / 4%.
  - The translated and local frames are defined per particle, i.e. they use the very label that is
    to be segmented, and they superimpose the starting points of the showers. This may also affect
    the error of non-overlapping events, but alone it does not explain its value.
    Proposal: an event-level frame
    (see `docs/literature.md`, section "Feltárt gondok", i.e. "Identified issues").
- **Distillation:** the decisions of the angle (absolute) and energy models are well described by a
  few physical quantities (tree R² 0.81–0.99); the per-voxel decisiveness of segmentation only
  weakly (R² 0.08–0.16).

## New particle datasets and results

The electron and pion datasets were regenerated with the generator's new, explicit
`source_event_A/source_event_B` columns. For the muon, the electron and the pion alike, 20,000
combined events, all three coordinate systems and all 9 models were produced.
The results come from validation grouped by source shower (4,000 combined validation events),
and the distillation was run with a depth-4 decision tree and PySR symbolic regression.

| particle | combined CSV rows | model-output CSV (local, not distributed) | checkpoints |
|---|---:|---|---:|
| muon | about 2,000,000 | `scripts/csv_muon/muon_hits_with_model_outputs.csv` | 9 |
| electron | 5,440,515 | `scripts/csv_electron/electron_hits_with_model_outputs.csv` | 9 |
| pion | 21,278,865 | `scripts/csv_pion/pion_hits_with_model_outputs.csv` | 9 |

The combined datasets (`<particle>_standalone_N20000_M0_20GeV_reg_2combined_s1_v3_coords.csv`) were built from the single-particle
files with the C++ builder in `cpp/`: `combined_dataset_builder --input <particle>_standalone_N100000_M0_20GeV_reg_balanced_s1_v3.csv
--output <…>_2combined_s1_v3_coords.csv --seed 42 --sample-per-bin 5000 --zero-samples 5000 --max-combined-events 20000`; the
SHA-256 of the files used is in `docs/data.sha256`.

The tables below give the main validation metric and the fidelity R² of the decision tree with
respect to the network prediction. The segmentation metric is the energy-weighted MAE, the angle
metric is in mrad, the energy metric in GeV.

| particle | model | absolute | translated | local |
|---|---|---:|---:|---:|
| muon | segmentation (MAE / tree R²) | 0.1086 / 0.6315 | 0.1212 / 0.4716 | 0.1047 / 0.6643 |
| muon | angle (MAE mrad / R²; tree R²) | 0.458 / 1.0000; 0.9953 | 9.667 / 0.9840; 0.9723 | 1.851 / 0.9953; 0.7070 |
| muon | energy (MAE GeV / R²; tree R²) | 4.621 / 0.0176; 0.7292 | 4.599 / 0.0276; 0.6235 | 3.511 / 0.3390; 0.2183 |
| electron | segmentation (MAE / tree R²) | 0.1026 / 0.4778 | 0.0855 / 0.3707 | 0.0893 / 0.3693 |
| electron | angle (MAE mrad / R²; tree R²) | 0.421 / 1.0000; 0.9957 | 21.617 / 0.9585; 0.7665 | 0.892 / 0.9988; 0.3716 |
| electron | energy (MAE GeV / R²; tree R²) | 0.754 / 0.9354; 0.9247 | 0.671 / 0.9422; 0.9159 | 0.680 / 0.9454; 0.9176 |
| pion | segmentation (MAE / tree R²) | 0.1397 / 0.1730 | 0.1970 / 0.0701 | 0.2266 / 0.0788 |
| pion | angle (MAE mrad / R²; tree R²) | 1.888 / 0.9966; 0.9931 | 52.995 / 0.6969; 0.3836 | 14.078 / 0.9583; 0.1336 |
| pion | energy (MAE GeV / R²; tree R²) | 1.382 / 0.8265; 0.8709 | 1.358 / 0.8240; 0.7855 | 1.299 / 0.8303; 0.7790 |

### Hit-level and particle-level validation by overlap bin

Order of the values: all, 0%, 10%, 20%, 30%, 40--100% overlap bin.
The segmentation rows below are **hit-level** MAEs, energy-weighted within each event. The angle
and energy rows are **particle/shower-level** MAEs: each particle gets one value, so the same
prediction is not counted separately for every hit. This is the correct unit of comparison given
the different targets of the three tasks.

| particle/model | all | 0% | 10% | 20% | 30% | 40--100% |
|---|---:|---:|---:|---:|---:|---:|
| muon segmentation absolute | 0.1088 | 0.2374 | 0.1756 | 0.1216 | 0.1155 | 0.1048 |
| muon segmentation trans | 0.1215 | 0.1003 | 0.1433 | 0.1385 | 0.1255 | 0.1211 |
| muon segmentation local | 0.1050 | 0.1616 | 0.1276 | 0.1104 | 0.0857 | 0.1038 |
| muon angle absolute | 0.456 | 0.626 | 0.825 | 0.526 | 0.506 | 0.444 |
| muon angle trans | 9.675 | 15.579 | 22.028 | 14.899 | 9.832 | 9.235 |
| muon angle local | 1.848 | 2.448 | 3.193 | 1.556 | 1.478 | 1.825 |
| muon energy absolute | 4.619 | 4.656 | 4.943 | 4.926 | 4.723 | 4.605 |
| muon energy trans | 4.597 | 4.553 | 4.831 | 4.797 | 4.769 | 4.586 |
| muon energy local | 3.508 | 3.324 | 3.181 | 2.620 | 3.592 | 3.532 |
| electron segmentation absolute | 0.1024 | 0.2203 | 0.1323 | 0.1126 | 0.1036 | 0.1002 |
| electron segmentation trans | 0.0856 | 0.0928 | 0.1231 | 0.0857 | 0.0505 | 0.0854 |
| electron segmentation local | 0.0895 | 0.1903 | 0.1202 | 0.0840 | 0.0822 | 0.0878 |
| electron angle absolute | 0.420 | 0.609 | 0.765 | 0.480 | 0.497 | 0.410 |
| electron angle trans | 21.624 | 29.994 | 41.277 | 28.079 | 25.715 | 21.079 |
| electron angle local | 0.889 | 1.446 | 9.495 | 0.957 | 0.879 | 0.756 |
| electron energy absolute | 0.750 | 0.745 | 0.829 | 0.670 | 0.639 | 0.751 |
| electron energy trans | 0.668 | 0.706 | 1.045 | 0.590 | 0.596 | 0.664 |
| electron energy local | 0.684 | 0.657 | 0.885 | 0.550 | 0.618 | 0.684 |
| pion segmentation absolute | 0.1402 | 0.0220 | 0.1322 | 0.2756 | 0.2096 | 0.1640 |
| pion segmentation trans | 0.1974 | 0.1343 | 0.1909 | 0.2525 | 0.2715 | 0.2582 |
| pion segmentation local | 0.2271 | 0.1861 | 0.2189 | 0.2718 | 0.2711 | 0.2518 |
| pion angle absolute | 1.887 | 2.487 | 1.668 | 1.208 | 2.045 | 2.872 |
| pion angle trans | 53.048 | 55.373 | 56.837 | 49.179 | 43.994 | 47.107 |
| pion angle local | 14.008 | 15.970 | 12.556 | 8.627 | 20.723 | 31.713 |
| pion energy absolute | 1.376 | 1.291 | 0.984 | 1.101 | 2.621 | 4.816 |
| pion energy trans | 1.352 | 1.297 | 0.942 | 1.048 | 2.624 | 4.838 |
| pion energy local | 1.293 | 1.227 | 0.895 | 0.997 | 2.511 | 4.882 |

Sample counts per bin after dropping the `A+B` rows from the export evaluation:

| particle | all | 0% | 10% | 20% | 30% | 40–100% |
|---|---:|---:|---:|---:|---:|---:|
| muon | 3998 | 69 | 68 | 71 | 76 | 3714 |
| electron | 3999 | 54 | 55 | 51 | 50 | 3789 |
| pion | 4000 | 1268 | 1270 | 974 | 361 | 127 |

In all three cases the raw validation comprises 4000 events: the filter drops two high-overlap events
for the muon and one for the electron. For the proton, 4054 of 4065 remain; the raw 40–100% group
contains 178 events. Individual A/B particle predictions may be missing even when the event is
kept. The overlap label is the intersection-over-union ratio of the `cellID` sets of the sources,
rounded up to the nearest ten percentage points: the "40%" label already means an actual overlap in
`(30%, 40%]`. This is not the same as voxel mixing.

### PySR formulas

These are the formulas in physical units selected by PySR. The PySR R² is the fidelity of the
formula to the network's own validation predictions; at low values the formula must not be
interpreted as a physical law. The segmentation formulas use standardised voxel features.

| particle | model | formula | R² |
|---|---|---|---:|
| muon | segmentation absolute | `0.6973 exp(-2.4411 n_hits²/(n_hits(0.8762-277.6767 E_voxel)+1.9046 n_neighbours+14.4939 r_to_centroid)²)` | 0.590 |
| muon | segmentation trans | `1.274 n_hits exp(-0.5659 n_hits)` | 0.329 |
| muon | segmentation local | `0.847/n_hits` | 0.422 |
| muon | angle absolute | `centroid_theta` | 1.000 |
| muon | angle trans | `0.008772 rms_z(0.3466 sqrt(centroid_theta)-0.2848)+0.599` | 0.954 |
| muon | angle local | `log(exp(1.0252 n_voxels/(n_hits(0.04746 n_hits+3.0133)^(1/4))))²` | 0.661 |
| muon | energy absolute | `61.67 sqrt(E_sum max_hit_frac)+7.114` | 0.653 |
| muon | energy trans | `48.84 E_sum+8.299` | 0.385 |
| muon | energy local | `48.84 E_sum-0.1586 rms_r+11.78` | 0.104 |
| electron | segmentation absolute | `0.4749 max_hit_frac` | 0.245 |
| electron | segmentation trans | `0.8134/n_hits` | 0.188 |
| electron | segmentation local | `0.3453 sqrt(0.6322 n_neighbours+4.138)/n_hits` | 0.264 |
| electron | angle absolute | `centroid_theta` | 1.000 |
| electron | angle trans | `exp(-0.0389953 centroid_z/(0.0502829 centroid_r+2.3149))` | 0.689 |
| electron | angle local | `1.156 sqrt(max_hit_frac)` | 0.141 |
| electron | energy absolute | `25.97 E_sum+17.19 max_hit_frac` | 0.904 |
| electron | energy trans | `25.74 E_sum+17.19 max_hit_frac` | 0.893 |
| electron | energy local | `28.0 E_sum+11.16 centroid_theta` | 0.892 |
| pion | segmentation absolute | `exp(-1.9418/(0.8910 depth_from_first+0.01193 event_n_voxels+6.1700 r_to_centroid²))` | 0.126 |
| pion | segmentation trans | `sqrt((0.7209 exp(17.0997 neighbour_E_frac)-0.3786) exp(-17.0997 neighbour_E_frac-3.1614 sqrt(spread)))` | 0.059 |
| pion | segmentation local | `0.541(147.7 E_voxel_frac+1.616 dist_to_centroid/exp(1.3442 r_to_centroid)^0.5)^0.25` | 0.044 |
| pion | angle absolute | `1.006 centroid_theta` | 0.997 |
| pion | angle trans | `0.25 log(5.3424 centroid_theta+3.1745 early_frac+2.5294)` | 0.235 |
| pion | angle local | `0.6033-0.0009209 rms_z` | −0.024 |
| pion | energy absolute | `25.2 E_sum+6.713e-7 centroid_r²+1.947` | 0.770 |
| pion | energy trans | `23.66 sqrt(E_sum)` | 0.693 |
| pion | energy local | `23.99 sqrt(E_sum)` | 0.686 |

### Angle estimation: absolute error of the formula and of the neural network

The MAEs below are validation errors relative to the true incidence angle, in mrad. The formula
MAE is the error measured directly between the PySR formula and the true angle; the network MAE is
the error between the neural network and the true angle.

| particle | coordinate system | PySR formula MAE | neural network MAE |
|---|---|---:|---:|
| muon | absolute | 0.87 mrad | 0.46 mrad |
| muon | translated | 24.25 mrad | 9.67 mrad |
| muon | local | 74.06 mrad | 1.85 mrad |
| electron | absolute | 0.61 mrad | 0.42 mrad |
| electron | translated | 67.84 mrad | 21.62 mrad |
| electron | local | 113.50 mrad | 0.89 mrad |
| pion | absolute | 5.07 mrad | 1.89 mrad |
| pion | translated | 110.50 mrad | 53.00 mrad |
| pion | local | 120.99 mrad | 14.08 mrad |

On this basis, the PySR formulas in absolute coordinates are the most usable; in the translated and
local systems the neural network is substantially more accurate than the formula.

Note: the electron energy formulas are the most usable (R²=0.892--0.904), and the absolute angle
formulas are strong for all three particles. For the muon, the energy is poor with respect to the
true value (network R²=0.018 in the absolute frame), so the formula only approximates the
network's behaviour. In the high overlap bins of the pion, the energy error grows to
2.5--4.9 GeV.

### Momentum error in absolute coordinates around 5, 10 and 15 GeV

The values below were computed from the complete exported model output, counted once per particle
and per event. For example, "5 GeV" denotes true values in the 4--6 GeV range; the error is the
MAE, and the parentheses give the sample size and the mean signed error. This is not just the
validation subset.

| particle | 5 GeV/c MAE | 10 GeV/c MAE | 15 GeV/c MAE |
|---|---:|---:|---:|
| muon | 5.495 (n=4178; bias +5.495) | 1.071 (n=4282; bias +0.671) | 4.261 (n=4377; bias -4.261) |
| electron | 0.601 (n=1884; bias +0.420) | 0.706 (n=4822; bias +0.191) | 0.835 (n=6157; bias +0.079) |
| pion | 1.265 (n=2529; bias +0.907) | 1.305 (n=3863; bias +0.392) | 1.437 (n=5376; bias -0.212) |

Values recomputed during the audit; all errors are in GeV/c. One observation is one event–A/B
role, not one hit; the same source shower may appear in several events. Only available predictions
are counted. This table supersedes the earlier, non-reproducible counts and errors.

### Distillation formulas and main features

PySR symbolic regression was run for all three new particles. The formula table above contains the
PySR formulas and their R² with respect to the network; the table below, similarly to the proton
README, gives the R² of the depth-4 tree, its error with respect to the network and to the truth,
and the most important features. The last MAE column belongs to a separate tree trained on the
truth. For segmentation, we measure here the unweighted voxel error of the decisiveness; angle
errors are given in rad, momentum errors in GeV/c. The distillation is not a stand-alone physical
law. Model abbreviations: seg. = segmentation, mom. = momentum; abs. = absolute,
trans. = translated, loc. = local.

| model | particle | tree R² vs. network | tree MAE vs. network | network MAE vs. truth | direct tree MAE | most important features |
|---|---|---:|---:|---:|---:|---|
| seg. abs. | muon | 0.632 | 0.1357 | 0.1955 | 0.1309 | n_hits, n_neighbours, r_to_centroid |
| seg. trans. | muon | 0.472 | 0.2139 | 0.2129 | 0.1086 | n_hits, E_voxel, depth_from_first |
| seg. loc. | muon | 0.664 | 0.1338 | 0.1297 | 0.0247 | max_hit_frac, E_voxel, r_to_centroid |
| angle abs. | muon | 0.995 | 0.0086 | 0.00046 | 0.0087 | centroid_theta |
| angle trans. | muon | 0.972 | 0.0179 | 0.00967 | 0.0207 | centroid_theta, rms_z |
| angle loc. | muon | 0.707 | 0.0555 | 0.00185 | 0.0553 | n_hits, n_voxels, rms_z |
| mom. abs. | muon | 0.729 | 0.4316 | 4.6214 | 4.5868 | E_sum, max_hit_frac |
| mom. trans. | muon | 0.624 | 0.6200 | 4.5990 | 4.5965 | E_sum, n_voxels, max_hit_frac |
| mom. loc. | muon | 0.218 | 2.5311 | 3.5115 | 4.3881 | E_sum, centroid_r, rms_r |
| seg. abs. | electron | 0.478 | 0.1369 | 0.4046 | 0.1145 | max_hit_frac, E_voxel_frac, depth_from_first |
| seg. trans. | electron | 0.371 | 0.1905 | 0.2022 | 0.0026 | spread, n_neighbours, r_to_centroid |
| seg. loc. | electron | 0.369 | 0.1961 | 0.2177 | 0.0109 | max_hit_frac, n_neighbours, dist_to_centroid |
| angle abs. | electron | 0.996 | 0.0081 | 0.00042 | 0.0081 | centroid_theta |
| angle trans. | electron | 0.766 | 0.0519 | 0.0216 | 0.0565 | centroid_theta, rms_z, rms_r |
| angle loc. | electron | 0.372 | 0.0920 | 0.00089 | 0.0921 | z_first, early_frac, rms_z |
| mom. abs. | electron | 0.925 | 0.7864 | 0.7539 | 1.1033 | E_sum, rms_z, centroid_z |
| mom. trans. | electron | 0.916 | 0.8579 | 0.6708 | 1.1033 | E_sum, rms_z, centroid_z |
| mom. loc. | electron | 0.918 | 0.8651 | 0.6803 | 1.0854 | E_sum, rms_z |
| seg. abs. | pion | 0.173 | 0.2315 | 0.2498 | 0.0598 | r_to_centroid, event_n_voxels, neighbour_E_frac |
| seg. trans. | pion | 0.070 | 0.2599 | 0.3483 | 0.0101 | neighbour_E_frac, spread, r_to_centroid |
| seg. loc. | pion | 0.079 | 0.2524 | 0.4062 | 0.0200 | z, E_voxel_frac, r_to_centroid |
| angle abs. | pion | 0.993 | 0.0097 | 0.00189 | 0.0102 | centroid_theta |
| angle trans. | pion | 0.384 | 0.0797 | 0.0530 | 0.0965 | rms_z, centroid_theta, rms_r |
| angle loc. | pion | 0.134 | 0.1104 | 0.0141 | 0.1125 | rms_z, z_first, centroid_x |
| mom. abs. | pion | 0.871 | 1.3696 | 1.3822 | 1.9148 | E_sum, centroid_r, n_hits |
| mom. trans. | pion | 0.786 | 1.8722 | 1.3579 | 2.4177 | E_sum, n_hits, rms_r |
| mom. loc. | pion | 0.779 | 1.9095 | 1.2994 | 2.3611 | E_sum, rms_z, centroid_x |

`E_sum` is the total detected energy of the shower, `max_hit_frac` the relative share of the
largest hit; the meaning of the other features is given in the per-particle `distill/surrogate.json`
and `evaluation/surrogates.md` files.

### TTA, explanations and speed

The particle models use the same TTA strategy as the proton: the 8 transformations of the D4
symmetry in the absolute and translated systems, and the y' reflection in the local system. TTA is
reported separately in the saved validation results; the main table shows the results of a single
forward pass. Grad-CAM, Shap-CAM, coordinate-system figures, overlap figures and the model-output
CSV have been produced for all three new particles.

No separate H200 speed measurement was made for the new particles, so the numbers of the proton
speed table cannot be carried over to them. The network architecture, voxel grid, TTA factor and
explanation methods are, however, identical; the effective speed is affected by the hit and voxel
density of each particle.

### Interpretation and limitations by particle

- **Muon:** the absolute angle model is excellent (0.458 mrad), but the energy reconstruction is
  poor (absolute R²=0.018); the large errors around 5 and 15 GeV show an estimate pulled towards
  the middle of the range. The tree fidelity of segmentation is 0.472--0.664.
- **Electron:** all three energy coordinate systems are strong (R²=0.935--0.945), and the absolute
  angle model reaches 0.421 mrad. The translated angle error is 21.6 mrad; the loss of the absolute
  impact position is a possible factor, not a separately verified sole cause. The local angle
  outlier is linked to four particles that fall outside the voxel window to an extreme degree.
- **Pion:** the absolute angle is 1.888 mrad, the energy R² is 0.824--0.830.
  In the 30--100% overlap bins the energy MAE grows to 2.5--4.9 GeV, and the distillation of the
  network's decisiveness is weak in the translated and local frames (tree fidelity
  R²=0.070 and 0.079); this is not a direct segmentation accuracy.
- **Common pipeline limitation:** the angle and energy models receive particle hits that are already
  separated according to the actual `particle_origin`. These accuracies therefore assume perfect
  segmentation; with real segmentation errors the final performance of the chain will be worse.
- **Common validation:** the split is grouped by source particle, with no source overlap between
  training and validation; for each particle 4,000 combined events are used for validation, and the
  bin breakdown uses the event counts given in the table.

Detailed metrics, figures, `summary.json`, evaluation and distillation files are in the
`scripts/vizualizations_muon/`, `scripts/vizualizations_electron/` and
`scripts/vizualizations_pion/` directories.

## Alternative distillation formulas: physical interpretation (XAI)

The selection below was made from the preserved `pysr.hall_of_fame` candidate lists of **all
9 models of the four particles**, without any new fit. We highlight alternatives that expose a
geometric, shape or energy-deposition dependence in the approximation of the network; algebraically
equivalent variants are not repeated. The earlier selection used `model_selection="best"`: a
trade-off between accuracy and complexity, **not necessarily the formula with the lowest loss**
([PySR documentation](https://pysr.ai/api#model-selection)).

**Notation and evidence.** Every input name in the formulas here denotes the scaled variable
`x / feature_scale[x]`, **without mean subtraction**; the scale of each model is in the
`surrogate.json` file. The coefficients are rounded; **C** is the saved `complexity`, by which the
candidate can be looked up. The output is in rad for the angle and, for the "energy" task, the
network's estimated momentum in GeV/c. For segmentation the target is the network's
**decisiveness**, `d = |2 p_A − 1|` (here `p_A` is the predicted A fraction), not the A fraction
itself: 0 means 50/50, 1 a completely unambiguous assignment. These formulas alone do not tell
which particle the voxel belongs to.

The `loss` value of the candidates is the MSE with respect to the network on at most 5000 training
points of the search; it is comparable only within the same model. **No separate validation R² was
saved** for the alternatives, so we do not assign the R² of the previously selected formula to
them. The interpretations are hypotheses derived from the form of the formula and from the feature
definitions, not newly verified physical laws.

How to read the features:

- `E_sum`: total detected energy; `n_hits`: hit multiplicity; `n_voxels`: number of occupied
  voxels of one particle, `event_n_voxels`: in the combined event.
- `centroid_theta`, `centroid_r`, `centroid_z`: polar angle, radius from the axis and depth of the
  energy-weighted centroid, in the model's own frame.
  `rms_r`, `rms_z`: transverse and longitudinal RMS size around the centroid.
- `early_frac`: energy fraction in the 250 mm **z window** counted from the first hit; not a time
  fraction and not a direct electromagnetic fraction.
- For segmentation, `n_hits` and `max_hit_frac` are the **within-voxel** hit count and the energy
  fraction of the dominant hit; for angle/energy they are particle-level.
  `spread`: within-voxel, energy-weighted transverse hit spread, in units of the voxel size;
  `n_neighbours`: number of occupied neighbours in the 3×3×3 neighbourhood.
- `r_to_centroid`, `dist_to_centroid`: transverse and spatial distance, respectively, from the
  centroid of the combined event; `depth_from_first`: z depth relative to the first occupied voxel.
  The segmentation coordinates are already standardised model coordinates before the PySR scaling,
  so the distances are **not in mm**.

### Proton: energy, multiplicity and shower shape

Source: `scripts/vizualizations/<model>/distill/surrogate.json`.

- **Segmentation, absolute (C8):**
  `d ≈ log(r_to_centroid + depth_from_first + event_n_voxels)/2.320692`.
  The decisiveness is a joint function of event size, depth and distance from the centroid. This
  may point to distinct edge regions or to the event composition; given the negative validation R²
  of the selected formula, it is only a weak pattern.
- **Segmentation, translated (C5), local (C8):**
  `d ≈ 0.652706 − r_to_centroid/23.515028` and
  `d ≈ exp(0.074503*(z − r_to_centroid) − 0.501046)`, respectively.
  Both are radial; the second also uses the variation with depth. The sign depends on the frame, so
  this is not a general "edge = cleaner" rule; in the translated frame the R² of the selected,
  singularity-prone formula is −2.05.
- **Angle, absolute (C9):**
  `θ ≈ 0.148493*(centroid_theta + 0.048527/centroid_r − 0.075089)`.
  A correction that depends on the impact position is added to the centroid angle.
  This is a candidate for a detector-geometry calibration; because of the `1/centroid_r` term it
  must not be extrapolated close to the axis.
- **Angle, translated (C5):** `θ ≈ 0.356315 + 0.059030*early_frac`.
  The energy remaining in the fixed z window may correlate both with the projection of the
  trajectory and with the development of the shower. In the local frame we do not highlight a new
  angle formula: even the selected candidate has a negative validation R².
- **Energy, absolute (C9):**
  `p ≈ E_sum/0.277350 + 1.534320*centroid_r + n_hits`.
  Besides the energy sum, separate multiplicity and position-dependent responses appear: the
  network does not merely calibrate the total energy.
- **Energy, translated (C8):**
  `p ≈ 10.621285*sqrt(E_sum) + early_frac − 2.548436`.
  The square-root base calibration is corrected by the early deposition. The square-root form is a
  nonlinearity fitted to the studied sample, not a universal calorimeter law.
- **Energy, local (C11):**
  `p ≈ 2*log(n_hits) + 2.896875*E_sum − rms_z + 9.308189`.
  The hit count gives a logarithmic correction with decreasing slope, the longitudinal extent a
  subtraction. This indicates a shape-dependent network response even at the same visible energy.

### Muon: track geometry and the limit of momentum estimation

Source: `scripts/vizualizations_muon/<model>/distill/surrogate.json`.

- **Segmentation, absolute (C6), translated (C4):**
  `d ≈ exp(−0.226949 − n_hits/max_hit_frac)` and
  `d ≈ exp(−0.364817*n_hits)`, respectively.
  More hits go with lower decisiveness, a dominant hit with higher decisiveness: crowding and
  energy concentration within the voxel are the two important signals.
- **Segmentation, local (C11):**
  `d ≈ (2.111438/(n_hits + dist_to_centroid/exp(1.965943 + E_voxel)))²`.
  A voxel farther from the centroid is more uncertain; a higher voxel energy weakens this distance
  effect. The centroid of the combined event is not the axis of a single track.
- **Angle, translated (C9):**
  `θ ≈ (rms_r + 1.404518)/(2.934365*(rms_z + 0.738635))`.
  This is the most direct geometric alternative: for a nearly straight track at an angle θ to the
  detector z axis, the **unscaled** `rms_r/rms_z ≈ tan(θ)`.
  The constants and scales of the formula are empirical corrections; the width alone gives neither
  a sign nor an azimuthal angle.
- **Angle, local (C5):** `θ ≈ n_voxels/n_hits − 0.570518`.
  The ratio of occupied voxels to hits measures how the track spreads over the grid.
  In the frame rotated by the true angle this is a grid-orientation signal, not an independent
  angle measurement. In the absolute frame the further candidates are mainly small calibrations of
  the already known centroid angle, so we do not list them separately.
- **Energy, absolute (C5):** `p ≈ max_hit_frac*E_sum + 8.984321`.
  In native units the product is proportional to the energy of the strongest hit:
  `p ≈ 472.35*E_max + 8.9843` (energies in GeV). The large constant reveals that the network's
  estimate is pulled towards the middle of the range.
- **Energy, translated (C7), local (C11):**
  `p ≈ E_sum/0.602577 − rms_z + 9.276157` and
  `p ≈ 9.295559 + 1.970636*E_sum − 0.338343*rms_z*rms_r`, respectively.
  In these candidates a longer and a wider track, respectively, lead to a subtraction.
  The network's R² is 0.018 in the absolute frame but 0.339 in the local frame: the improvement is
  a genuine validation observation, but the effects of the true direction and of the finer grid
  have not been separated. The R² of the selected local formula with respect to the network is only
  0.104; no verified scattering law or stand-alone measurement method follows from it. This is
  consistent with the weakly momentum-dependent calorimeter signal of a traversing, nearly
  minimum-ionising muon
  ([PDG, 34.2 and 34.6](https://pdgweb.lbl.gov/2021/reviews/rpp2021-rev-passage-particles-matter.pdf)).

### Electron: common energy scale and concentration correction

Source: `scripts/vizualizations_electron/<model>/distill/surrogate.json`.

- **Segmentation, absolute (C8):**
  `d ≈ (1.148056 − sqrt(max_hit_frac))²*sqrt(n_hits)`.
  It uses concentration and multiplicity together. The U-shaped dependence does not mean a simple
  "more concentrated = cleaner" rule: it may also be a sign that several voxel populations are
  merged.
- **Segmentation, translated (C6), local (C8):**
  `d ≈ (n_neighbours + 8.108656)/n_hits²` and
  `d ≈ 2.894772/(n_hits + (dist_to_centroid/2.479430)²)`, respectively.
  The connected neighbourhood and the within-voxel hit multiplicity play separate roles; in the
  local frame the distance from the event centroid also modifies the decisiveness.
- **Angle, translated (C3):** `θ ≈ 0.169613*centroid_theta`.
  In native units `θ ≈ 0.9669*θ_súlypont`: the geometric direction relative to the first layer
  still carries information after the translation. In the absolute frame the alternatives
  essentially refine the already selected centroid angle.
- **Angle, local (C3):** `θ ≈ 2.174377/rms_r`.
  An inverse width correlation, but even the training loss is barely better than that of a
  constant (0.02038 versus 0.02143); this is not strong physical evidence. The limitation of the
  frame defined by the true angle applies here as well.
- **Energy, all three frames (C3):**
  `p ≈ 4.839863*E_sum` / `4.840223*E_sum` / `4.846011*E_sum`
  (absolute / translated / local).
  With `E_sum` given in GeV, the coefficients are 31.13 / 31.14 / 31.17: almost the same
  calorimetric base calibration. This is consistent with the summed energy signal of the
  electron's electromagnetic shower; the factor of about 31 is the calibration of the specific
  detector and sample ([PDG, 34.5](https://pdgweb.lbl.gov/2021/reviews/rpp2021-rev-passage-particles-matter.pdf)).
- **Energy, translated (C10):**
  `p ≈ 0.760617*(6.100302*E_sum − log(rms_z) + max_hit_frac)`.
  With the other variables held fixed, the length contributes a subtraction and the concentration
  an increment in the formula. In a flexible conditional control on the truth, however, the
  negative length relation is not robust (r = −0.0129; 95%: [−0.0556; +0.0291]).
  A weak negative relation remains in the network's prediction (r = −0.0614). We therefore
  attribute the term to correlated variables of the approximation, not to a general physical
  length–energy law or to a verified leakage compensation.
- **Energy, local (C7):**
  `p ≈ 4.322119*E_sum + 0.692678*max_hit_frac`.
  The concentration term of the selected absolute/translated formulas appears here as well. Hence
  the `centroid_theta` term of the earlier local formula cannot be regarded as the sole physical
  explanation.

### Pion: topology matters besides the visible energy

Source: `scripts/vizualizations_pion/<model>/distill/surrogate.json`.

- **Segmentation, absolute (C4), translated (C5), local (C5):**
  `d ≈ sqrt(event_n_voxels/5.283858)`,
  `d ≈ 1.811802/(spread + 2.891069)` and
  `d ≈ 0.475910 + 0.039347*depth_from_first`, respectively.
  Event size, within-voxel spread and longitudinal development: three separate signals.
  A larger hit spread goes with lower decisiveness, which is compatible with mixing, but a wide
  shower may also cause it. Given the validation R² of 0.044–0.126 of the selected formulas, these
  are only weak structural hypotheses.
- **Angle, absolute (C7):**
  `θ ≈ 0.147298*centroid_theta − 0.00127027*E_sum`.
  The centroid direction is corrected by the energy deposition; this may be a trace of an
  energy-dependent shower shape or of a centroid shift, without a causal explanation.
- **Angle, translated (C5):** `θ ≈ 0.350433 + 0.063360*early_frac`.
  The early z window is a proxy sensitive to the projection of the trajectory and to the shower
  development. In the local frame we do not choose a new physical explanation of the angle: the
  validation R² of the previously selected formula is −0.024.
- **Energy, absolute (C3):** `p ≈ 6.188026*E_sum`.
  With `E_sum` given in GeV, `p ≈ 37.66*E_sum`: a simple calorimetric baseline, to which the
  previously selected formula also adds a position-dependent correction.
  This 37.66 cannot be compared directly with the factor of 29.5 in the multi-term proton
  formula; the control with an identical form is given below.
- **Energy, translated (C9):**
  `p ≈ 3.534697*E_sum + n_hits + early_frac + 2.186136`.
  Visible energy, multiplicity and early deposition appear separately.
  This is an interpretable candidate for a shape-dependent network response to the hadron shower;
  the early fraction is not a direct measurement of the electromagnetic component.
- **Energy, local (C8):**
  `p ≈ 4.237514*E_sum + sqrt(centroid_theta) + 3.839994`.
  The deviation of the centroid from the local axis is added to the energy calibration: this may be
  an asymmetry or geometric response correction. Because the frame is built with the true angle,
  this does not prove stand-alone reconstructability.

The segmentation approximations may leave the [0, 1] range, and the reciprocal and logarithmic
terms may be unstable at the edge of the input range. The forms highlighted here are explanatory
candidates; replacing the network with them or verifying them against measured physics would
require a separate validation against the truth.

### Verification and limitations of the XAI interpretations (2026-11-08)

Besides the preserved formulas, we also computed controls from the original data; the networks and
checkpoints were not modified. The results below clarify which relation is verified and which
remains a hypothesis.

**Segmentation: separate target, separate tree.** The main metric is the per-event, energy-weighted
`f_A` error, with the more favourable choice of full A/B swap. The distillation measures the
unweighted mean of `|d_pred − d_true|` over all occupied voxels, with `d_true = |2f_A − 1|`. Hence
the electron absolute-frame errors of 0.4046 and 0.1026 are not a contradiction. Moreover, the
direct tree is not the tree that imitates the network: for the electron in the translated frame,
the truth error of the former is 0.002557, that of the latter 0.196672.

The baseline of the comparison is a constant median chosen on the 4000 training events of the
distillation, measured on the same validation voxel set:

| Particle | Frame | Constant MAE | Direct tree MAE | Distilled tree MAE |
|---|---|---:|---:|---:|
| proton | absolute | 0.040222 | 0.058545 | 0.253993 |
| proton | translated | 0.017522 | 0.009064 | 0.400714 |
| proton | local | 0.017488 | 0.019981 | 0.430096 |
| muon | absolute | 0.319571 | 0.130935 | 0.215480 |
| muon | translated | 0.209934 | 0.108560 | 0.258816 |
| muon | local | 0.115687 | 0.024740 | 0.139324 |
| electron | absolute | 0.260512 | 0.114502 | 0.401695 |
| electron | translated | 0.032453 | 0.002557 | 0.196672 |
| electron | local | 0.037922 | 0.010863 | 0.214281 |
| pion | absolute | 0.042990 | 0.059808 | 0.286090 |
| pion | translated | 0.017666 | 0.010060 | 0.372867 |
| pion | local | 0.017406 | 0.019967 | 0.436222 |

For the electron in the translated frame the mean true decisiveness is 0.9675: the nearly constant
target partly explains the small error, but the direct tree is still 92% better than even the
constant. For the proton and the pion in the absolute and local frames, by contrast, the constant
is better than the direct tree. The decisiveness carries no A/B identity, so none of the small
MAEs proves a better overall segmentation.

**Overlap and baseline error.** For the muon 92.9% and for the electron 94.75% of the raw
validation falls in the 40–100% label group. In the absolute frame, the MAE of the constant
estimate `f_A = 0.5` is close to 0.5 for both at 0% overlap, but only 0.1410 and 0.1817,
respectively, in the high-overlap group. The corresponding errors of the network are
0.2374/0.1048 and 0.2203/0.1002: the smaller raw MAE at high overlap follows partly from the
distribution of the mixed target. The baseline was computed on the events before the filter. For
the muon in the absolute frame there is no hit outside the window; for the electron in the absolute
frame at 0%, only 0.104% of the energy falls outside, so the window is not a general explanation
of this error ordering.

**Electron angle outlier.** The 10% bin contains 55 events and 110 particle occurrences. The
median error is 0.609 mrad, the mean 9.495 mrad. Four particles — 297/A, 276/A, 503/A, 299/B —
account for 84.0% of the absolute error; for them, 99.718–99.988% of the energy falls outside the
local window and is clamped into edge voxels. The rotation is numerically correct; the origin tied
to a very low-energy first layer and the window handling are strong candidate explanations. Without
these four entries the mean would be 1.575 mrad, but this is only a sensitivity check, not an
improved performance. A control with a changed origin/window is still needed.

**Muon: the origin of the local advantage is partly open.** In the 100,000 original sources
`corr(p, θ) = 0.00285`; a nonlinear control trained on the direction alone has a validation R² of
about 0.002. This does not explain the R² of 0.339 of the local network. On individual source
showers, with the same small regressor, `E_sum` and the hit count give an R² of 0.0364; with the
local RMS values the R² is 0.1225, and with a PCA shape estimated from the shower's own point cloud
it is only 0.0434. There is a shape signal relative to the true direction, but this does not prove
that the network measures the momentum from multiple scattering. The transverse voxel sizes of
237 / 34.7 / 5.48 mm and the use of the true direction are confounded; a new control would be
needed at identical physical resolution and with an estimated direction.

**Proton–pion: common calibration.** In the same `1 ≤ p < 20` GeV/c range, with individual source
showers, the original grouped split and equally weighted 1 GeV/c bins, fitted on training data
only:

| Form fitted to the truth | Proton | Pion |
|---|---|---|
| Through the origin | `p ≈ 41.606 E_sum` | `p ≈ 36.265 E_sum` |
| Free constant term | `p ≈ 29.886 E_sum + 3.838` | `p ≈ 26.419 E_sum + 3.643` |

Here `E_sum` is in GeV and `p` in GeV/c, **without PySR scaling**. The ordering also holds in the
5–15 GeV/c range. The mean `E_sum/p` ratio measured directly on the validation set is
0.02059/0.02460 in the 5–10 range and 0.02281/0.02557 in the 10–15 range (proton/pion): in this
sample the visible fraction of the proton is smaller. Comparing the coefficients of the original
formulas, which have different forms, is misleading; nor is the reciprocal of the inverse-regression
slope a direct detector response. The MAE of the controls is about 2.12 GeV/c, so they are not new
recommended models.

**Electron length correction.** `log(rms_z)` correlates strongly with the concentration (Spearman
−0.636) and with the true angle (−0.616). After a flexible spline control for `E_sum`, `θ` and
`max_hit_frac`, the 95% interval of the negative residual correlation contains zero for the true
momentum, whereas for the network it is [−0.1030; −0.0183]. The length as a separate nonlinear
term gives a small improvement (R² on the truth 0.9012 → 0.9045), but a general negative physical
sign is not verified. The control was performed on 6034 individual validation sources with 500
bootstrap samples and a fixed training fit; this is an observational relation, not causation.

**Data path and applicability to measurement.** Besides `cellID`, the merge key also contains the
translated/local coordinates. Contributions of shared physical cells can therefore remain in
separate A and B rows: for the electron there are only 10 `A+B` rows for 1,311,273 shared
event–cell pairs, for the muon 6653 for 574,995. The voxel energy is summed, but the hit encoder
and the concentration/hit-count features can obtain information from contributions that are stored
separately in the simulation. The effect of this has not been measured. The translated frame uses
the particle identity, the local frame also the true direction. This is extra information compared
with a measurement input, and it is not the same as a source overlap between training and
validation; the check found no such overlap. Because of the `A+B` filtering and the export that
stores only the B output for shared rows, some of the missing particles cannot be recovered from
the CSV.

Before further physical conclusions, a control with per-cell summation, full export coverage,
identical physical voxel size and frames with an estimated direction is needed. For now, the
formulas are interpretable approximations of the network and of the given simulation. The audit of
the existing validation is not an independent final test.

The [detailed numbers](docs/audit-2026-11-08/results/) and the
[reproduction code](docs/audit-2026-11-08/REPRODUCE.md) of the checks are kept as an appendix.
In all 12 segmentation cases the rebuilt and the saved voxel counts agree; the deviation of the
network decisiveness error computed from the CSV is at most 4.3×10⁻⁵. The SHA-256 hashes of
114 files confirm that the original models and result files are unchanged.

## Shower shape – a better 3D shape (continuation of `report_hu.pdf`, 2026-11-17)

The same data, split and per-event NLL as in the report; details, code and results:
[shape-form-particle](https://github.com/EgyipTomi425/shape-form-particle). Two new elements:
(1) inside the detector the shower is a solid of revolution truncated by the oblique entry plane
(the origin is the first layer with hits); a fixed template of the truncation (× Ā) improves the
result without any new parameter; (2) a new closed-form formula: shower (gamma or plateau depth
profile × Gaussian core + Cauchy body + exponential halo) + track up to the range (with
attenuation, widening according to multiple scattering) + entry spike at the entry point +
end-of-range blob + diffuse far halo; 75–143 parameters.

| particle | baseline (report) | baseline × Ā (refitted) | new formula | MLP (report / fine-tuned) | Δ new − baseline × Ā (test / independent second sample s2) | gap closed |
|---|---:|---:|---:|---:|---:|---:|
| electron | 14.8479 | 14.8406 | 14.8167 | 14.8068 / 14.8067 | −0.0239 / −0.0236 | 70% |
| pion | 18.1563 | 18.1420 | 18.1235 | 18.1221 / 18.1208 | −0.0186 / −0.0212 | 88% |
| proton | 18.2536 | 18.2331 | 18.1940 | 18.1922 / 18.1898 | −0.0391 / −0.0409 | 90% |
| muon | 16.0899 | 16.0846 | 16.0120 | 16.0046 / 16.0034 | −0.0726 / −0.0739 | 89% |

Reading: NLL = mean negative log-likelihood of the deposits per event (lower = better); Δ = paired
difference on the same events; "gap closed" = (old − new) / (old − network), with old = baseline × Ā and network = the fine-tuned MLP, i.e. the percentage of
the distance between the old formula and the network that the formula recovers. The data are a
standalone DD4hep simulation of the ePIC LFHCal (60 layers of 4 mm scintillator + 15.2 mm steel,
preceded by 40.4 mm of steel).

- **Physics:** the largest single improvement is the widening of the muon track according to
  multiple scattering (fitted c ≈ 74 mm, k ≈ 1.41; Highland for this detector ≈ 62–63 mm,
  1.35–1.41). The far halo of the electron (~1% of the energy) is prompt electromagnetic energy;
  half to three quarters of the far energy of hadrons comes from neutrons.
- **How well it describes the shower:** radially the mean profile is close to the network (better
  for the muon), in depth the network is better, but for hadrons (p ≥ 2 GeV) the deviation of the
  formula is only ~1.5–2%. Symbolic regression (PySR) adds ≤ 0.0025 nat: the formula is saturated.
- **Angle-dependent extension – not a model prediction:** if the incidence angle is given as an
  input and 6–8 entry parameters are fitted to the data together with the angle (empirical
  correction), the 3D likelihood improves by −0.045 for the muon, −0.008 for the proton, −0.009 for
  the pion and −0.002 nat for the electron. The final formula and the numbers above are angle-free;
  the network does not receive the angle either.
- **Missing:** the shower-to-shower fluctuation (the formula is a mean; for hadrons 3 principal
  components account for only ~40–50% of the variance) and the energy arriving after 100 ns (at
  least 3–5% for hadrons).
- **Shapes:** the report's 98% drop is close to optimal; the super-egg is 3.5% smaller for the
  proton and 3.8% smaller for the pion, and ~38 L for the muon.

Formulas, fitted values, glossary: the shape-form-particle repository and its per-particle cards
(`results/particles/<particle>/formula.md`).

## Structure

```
registry.py        catalogue of the 9 models (key → checkpoint, output folder, CSV prefix)
runner.py          model building, training/loading, steps, CSV export, resuming
evaluation.py      validation by overlap bin, distillation summary
common/            coordinates, datasets, split, A+B separation, layers, batches, figures
models/<task>/  config, data, model, loss, training, metrics, explain, plots, pipeline
distill/           surrogate trees and PySR, physical features
ui/                UI contract: manifest.json, admin defaults (see ui/README.md)
readout/           readout channels of particle issue #3: overlap oracle, exact partitions (readout/README.md)
docs/              literature
scripts/           run_models.ipynb, run_all.py, smoke_test.py, ablations.py,
                   build_combined_coords.py; outputs: csv/ (CSV + manifest), vizualizations/
checkpoints/       <key>.pth, created during training (not needed for the output)
```

## Commands (from the `scripts/` folder)

```
python build_combined_coords.py        # the 20k combined dataset with coordinates (needed once)
python smoke_test.py                   # quick end-to-end test, 1 epoch, the real weights are not changed
python run_all.py --train --surrogate --pysr --visualize --csv    # all models (8 epochs, 32³)
python run_all.py --models segmentation_trans --explain --csv     # outputs of one model
python run_all.py --export-from ../cache/columns                  # from the set-aside columns: CSV, evaluation, manifest
python ablations.py segmentation_no_hit_encoder segmentation_narrow   # output: vizualizations/ablations/
python -m lib.ui.settings show         # admin defaults (from the repository root)
```
