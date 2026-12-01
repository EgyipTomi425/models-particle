**English** | [Magyar](README.hu.md)

# Readout channels (particle issue #3), step 1: the overlap oracle

How much energy of two overlapping showers (A and B) a partition of the 60 tile layers into C contiguous readout
channels mixes inside one readout cell, measured without a network on the combined A+B datasets of this library.

## Definitions

- **Column**: one tower, i.e. a transverse position (x, y). **Channel** c: the layers [a_c, a_{c+1}). **Readout cell**:
  a column in a channel. The layer index is computed from z (60 layers from 3662.4 mm, pitch 20.5 mm); the cellID is
  not used.
- **Interval cost** of event m: W_m(i, j) = Σ over columns of min(E_A[i:j], E_B[i:j]) / E_tot,m.
- **Oracle** of a partition P: O(P) = mean over events of Σ_c W_m(a_c, a_{c+1}). It is additive over the channels, so
  the optimum over all 1 119 487 075 980 partitions into 13 channels is found exactly by dynamic programming.
- **O60**: every layer is its own channel, i.e. the mixing already present in single cells. **O1**: all layers in one
  channel. **η** = (O − O60) / (O1 − O60) ∈ [0, 1] is the share of the mixing between those two ends that the partition
  causes.
- O(P) measures how much a partition mixes. It is not a bound for a network that predicts energy fractions.

## Data

The library's datasets `combined_20k_v3_coords` (p + p), `_pion`, `_electron` and `_muon`:
- 20 000 pairs of the same particle type, 0–20 GeV/c, built from the balanced s1 v3 files.
- Pairing as built by Robert Lakatos: cell-Jaccard overlap classes with 5000 pairs each at 0, ≤ 10, 10–20 and 20–30 %,
  plus all pairs above 40 %.
- All deposits are used (no time cut), as the segmentation model receives them.
- The rare A+B rows (A and B in a single row) are split with the source file. The cell energy of the combined file is
  kept, and only the A:B ratio is taken from the source; the source energies agree with it to ≤ 1.1·10⁻⁶ relative.

## Results (C = 13 unless noted; η, smaller = less mixing)

| | p + p | π + π | e + e | μ + μ |
|---|---|---|---|---|
| O60 / O1 | 0.032 / 0.086 | 0.037 / 0.090 | 0.166 / 0.236 | 0.225 / 0.321 |
| optimum (exact) | **0.143** | **0.160** | **0.053** | **0.447** |
| its widths, front to back | 1 1 2 1 1 2 2 2 2 3 3 6 34 | 2 2 1 1 1 1 1 2 2 2 3 5 37 | 1 ×10, 2, 2, 46 | 2 3 3 4 4 4 5 5 5 6 7 6 6 |
| optimum, widths ≤ 10 (constraint A) | 0.178 | 0.188 | 0.150 | 0.447 |
| optimum, widths 2/3/8 (constraint B) | 0.205 | 0.206 | 0.228 | 0.464 |
| equal energy quantiles | 0.158 | 0.172 | 0.073 | 0.450 |
| near uniform | 0.358 | 0.347 | 0.508 | 0.472 |
| ePIC `lfhcal.xml`, 8 segments (C = 8) | 0.399 | 0.396 | 0.536 | 0.621 |
| ePIC readout, 7 segments (C = 7) | 0.466 | 0.467 | 0.562 | 0.665 |
| bootstrap s.d. of the optimum's η (500 replicates) | 0.0014 | 0.0019 | 0.0005 | 0.0015 |
| held-out half: η penalty of the other half's optimum | 0.0025 | 0.0016 | 0.0000 | 0.0006 |
| partitions within the 95 % bootstrap gap of the optimum | 98 | 17 | 1 | 516 |
| events without any column shared by A and B | 23.2 % | 23.3 % | 1.3 % | 1.8 % |

- The constraint-B optimum is the ordering with the fine channels at the front (2,2,2,2,3,3,3,3,8,8,8,8,8) for p, e
  and μ, and (3,2,2,2,2,3,3,3,8,8,8,8,8) for π.
- **The optimum depends on the event mix.** Applied to the other three samples, the p + p optimum gives η = 0.168 (π),
  0.130 (e) and 0.559 (μ), against their own optima 0.160, 0.053 and 0.447 (`results/comparison/cross_application.csv`).
- **D > 1000 mm does not guarantee that no column is shared:** 689 of the 5262 such p + p events and 561 of the 5073
  π + π events do share one. The control sample of the issue (ΔO = 0) is therefore defined here as "no shared column".

Figures per dataset: `eta_vs_C.png` (optimum for every C), `layouts.png` (channels, mean longitudinal profile, O60 per
layer), `landscape13.png` (η of all 1.1·10¹² partitions), `cut_stability.png` (bootstrap frequency of each cut).

## Checks (all four datasets)

- **Dynamic programme against full enumeration**: 1200 random cost vectors (L ≤ 14, also with width constraints), and
  all 1 119 487 075 980 partitions into 13 channels evaluated on the GPU (`cuda/exhaustive.cu`, a C++/CUDA program built
  with CMake by `exhaustive.py`, about 26 s per dataset). The exhaustive minimum and maximum equal the dynamic programme's exactly.
- **Constraint B**: all 90 090 orderings of the widths {2 ×4, 3 ×4, 8 ×5}. The best equals the constrained dynamic
  programme to 7·10⁻¹⁸.
- **Two independent paths**:
  - O60 and O1 from the interval costs agree with the direct cell and column sums to ≤ 4·10⁻¹⁶;
  - the GPU prefix sums agree with CPU interval sums on 300 events to ≤ 4·10⁻¹⁶.
- **Per event, 4000 random partitions**: O60 ≤ O(P) ≤ O1, and refining a channel never increases O, both to within
  2·10⁻¹⁶.
- **Events without a shared column** have W_m = 0 exactly.

## Files and running

- `results/<dataset>/`: `summary.json` (numbers and checks), `partitions.csv`, `W.csv` (the 1830 interval costs with
  standard errors), `cut_frequency.csv`, `landscape13.csv`, `overlap_classes.csv`, figures. `results/comparison/`: the
  cross-application table.
- `python lib/scripts/readout_study.py [--datasets ...]` runs everything. The per-event costs are cached in `lib/cache/`.
  `python -m lib.readout.checks` runs the small checks of `partitions.py`. Run both from the repository root.
- **Not covered yet:**
  - the network evaluation of the issue (model in the loop);
  - other event mixes (0–80 GeV/c, mixed particle types);
  - hardware details (constraint B assumes the same partition for every tower).

# Step 2: networks in the loop and other criteria

## Summary of step 2 (what the measurements show; the physics conclusions are the team's)

- **The oracle optimum depends on the event mix.**
  - On the combined files (0–20 GeV/c, overlap classes balanced), 92 % of what a partition can change comes from the 20 % and 30 % overlap classes, and the optimum has a 34–37-layer back channel.
  - Over 0–80 GeV/c the optimal back channel shortens to 13–19 layers.
  - The optimum with channels of at most 15 layers stays close to the optimum, for protons and pions:
    - in every momentum range, η within 0.006;
    - at every readout threshold up to 1 MIP, cost within 0.0006.
- **Segmentation networks, proton pairs, no threshold** (val_opt and the test split once; 1–3 seeds):
  - all 60 layers: 0.1576 (test 0.1569);
  - the oracle optimum is higher by +0.0080 [+0.0035, +0.0126] (test +0.0076 [+0.0029, +0.0126]);
  - near uniform is lower than the oracle optimum by 0.0046 [0.0006, 0.0088] (test 0.0048 [0.0000, 0.0101]);
  - B and widths ≤ 8 are lower by 0.002–0.003, which is not resolved with three seeds;
  - partitions with one seed spread over ±0.008, the size of single-run spreads.
  - The partition-conditioned network over 426 partitions gives the same order, with a flat optimum for channels of at most about 14 layers.
- **With a 0.25 MIP readout threshold, on pion pairs and on 0–80 GeV/c proton pairs** (one seed each; val_opt and test agree), the oracle optimum is among the lowest 13-channel partitions:
  - **with the threshold**, its widths ≤ 12 and ≤ 15 versions are equal to it, and widths ≤ 8 and near uniform are 0.006–0.007 higher;
  - **on 0–80 GeV/c pairs**, the widths ≤ 12 version is second, and the partitions with 4–5-layer first channels are 0.011–0.027 higher;
  - **on pion pairs**, the oracle optimum is lowest, and the widths ≤ 12 and ≤ 15 versions of the pion set are not (0.1723 and 0.1675, against 0.1663 for widths ≤ 8).
- **Momentum of single showers (0–80 GeV/c):**
  - for protons the oracle optimum has the highest loss of the 13-channel partitions on val_opt and on the test split, with both seeds;
  - for pions it is the highest on the test split, while on val_opt it lies within the spread between seeds of the others.
- **The training loss changes more than the partition:** with the per-layer error added to the cross-entropy, near uniform and B reach 0.151 and the oracle optimum 0.164 (one run each).
- **Hint for the choice:**
  - No partition is best in every criterion.
  - Fine first channels help the segmentation where a threshold, pions or higher momenta are involved.
  - A long back channel costs in the momentum and, without a threshold, in the proton segmentation.
  - The oracle optimum restricted to widths ≤ 12–15 keeps the fine front and limits the back channels. In the runs made it is:
    - among the best with a threshold and on 0–80 GeV/c proton pairs;
    - close to the best in proton momentum;
    - but not on pion pairs, and one single-seed proton run without threshold is high (widths ≤ 15: 0.1734).
  - A choice would need more seeds for that family and the real readout threshold and noise.

## Data: a split without shared showers

- **The combined files reuse showers.** Robert's pairing uses the same single-particle event in several pairs: the proton file holds 28 035 distinct showers in its 40 650 A/B slots, the pion file 28 018 in 40 000. A shower is identified by (momentum, θ, φ), and every repeated occurrence was checked to have the same cells (largest relative energy difference 9·10⁻¹⁶).
- **A split by event number therefore leaks:** 57 % (proton) and 56 % (pion) of the held-out events contain a shower that is also in a training event. The first network runs (`results/models_*` without `_gs`) used that split.
- **Grouped split (`showers.py`).** The combined events are split by the connected components of "shares a shower", as in `lib/common/splits.py`, extended to three parts. The largest component (proton: 4879 events) stays in training. Components are placed class by class, so that val_opt and test keep the overlap classes as far as the components allow:

  | | events | overlap classes 0 / 10 / 20 / 30 / 40+ % |
  |---|---|---|
  | val_opt, proton | 2 479 | 750 / 750 / 750 / 139 / 90 |
  | test, proton | 2 478 | 750 / 750 / 750 / 138 / 90 |

  No shower is on two sides.
- **New A+B pairs (`--synth`).** Every epoch adds 15 000 overlays of two training showers at their simulated positions, as the combined events are built: 75 % with one of the 64 nearest showers by energy centroid, 25 % with a random one. Pairs rebuilt from showers give bit-identical tokens to the combined events.

## Networks and metric

- **Input:** per occupied (tower, channel) cell, the energy and the energy per layer in MeV, the channel's mean depth and width, and the tower position on the absolute tower lattice. No standardisation, no time column. All data stay on the GPU (no DataLoader).
- **net1 (`net.py`):** the cells of a tower are pooled, and a 2D U-Net runs on the tower lattice.
- **net3 (`net3.py`):** in every block, attention among the channels of a tower (positions from depth and width, no kernel along the depth), then a 3×3 convolution among the towers of a channel, evaluated at occupied cells only; plus the 2D U-Net of net1. 5.35 M parameters.
- **Metric: per-layer MAE.** Per event, the sum over cells of (E_cell / E_tot) |p(channel of the cell) − f_A(cell)|, with the better A/B orientation; the mean over events. The prediction of a channel is applied to all of its layers, so the metric includes what merging costs. Its value for a perfect channel-level prediction is the partition's floor.

## Reference: the library's FractionResUNet3D

`scripts/readout_lib_reference.py` attaches the library's exported per-hit predictions (`segmentation_absolute`) to the cells.

- **Reading check:** the library's own metric is reproduced, 0.1263 on its 4 065 validation events.
- **The two metrics differ.** That metric compares with the voxel-level fraction: 45 % of the hit rows carry a fractional truth. In the cell-level metric above, the same predictions give 0.172.
- **Comparison:** on the 742 events that are held out for both the library model and this study, the library model has a per-layer MAE of 0.198. The networks below have 0.165–0.184 on the same events; for net3 with new pairs the difference is −0.034 [−0.040, −0.028].

## First comparison of the networks (proton, val_opt, one seed, 8 epochs)

| network | C = 60 | oracle optimum, C = 13 | difference (95 % bootstrap interval) | C = 60 with the depth input set to a constant |
|---|---|---|---|---|
| net1 | 0.1775 | 0.1796 | +0.0021 [+0.0003, +0.0039] | 0.1907 |
| net1 + new pairs | 0.1639 | 0.1688 | +0.0049 [+0.0032, +0.0066] | 0.1738 |
| net3 | 0.1748 | 0.1804 | +0.0056 [+0.0034, +0.0079] | 0.1925 |
| net3 + new pairs | 0.1605 | 0.1694 | +0.0088 [+0.0070, +0.0107] | 0.1798 |

- The new pairs lower the error of both networks by about 0.014.
- **The difference between 60 layers and the 13-channel oracle optimum grows as the network gets better.** The weaker networks use the depth less: their error rises less when the depth input is removed.
- By overlap class, net3 with new pairs at C = 60 gives 0.013, 0.087, 0.343, 0.310 and 0.251 for 0, 10, 20, 30 and 40+ %. The 20 % and 30 % classes carry most of the error.

## Other transverse granularities (oracle only)

`scripts/readout_transverse.py` groups gx × gy neighbouring towers of the lattice into one readout column.

| towers per cell | O60 (p + p) | optimum with C = 13 | channels C with 8752 × 13 readout channels in total | O at that C |
|---|---|---|---|---|
| 1 × 1 | 0.0321 | 0.0398 | 13 | 0.0398 |
| 2 × 1 | 0.0426 | 0.0516 | 26 | 0.0439 |
| 2 × 2 | 0.0559 | 0.0657 | 52 | 0.0559 |
| 4 × 2 | 0.0691 | 0.0799 | 60 | 0.0691 |

O is the share of the event energy mixed inside readout cells. At an equal number of readout channels, the single-tower cell has the lowest O; even 2 × 1 towers with all 60 layers (0.0426) mix more than single towers with 13 channels. O measures mixing only.

## The oracle over 0–80 GeV/c (pairs built from single showers)

The combined datasets cover 0–20 GeV/c. `scripts/readout_oracle_pairs.py` builds pairs from 100 296 single proton showers of the 2M-event sample (a deterministic 5 %, `scripts/readout_single_cells.py`, the train and val_opt showers only).

- **How the pairs are built:** both showers stay at their simulated positions, and pairs are drawn per cell-Jaccard class J. The combined files use exactly these classes: their overlap label is 10 · ⌈10 J⌉, which was checked on all 20 325 proton events.
- **The table:** the same classes J = 0, (0, 0.1] and (0.1, 0.2], 5000 pairs each, in every momentum range (both showers in the range).

| | 0–20 GeV/c | 20–40 GeV/c | 40–80 GeV/c | 0–80 GeV/c |
|---|---|---|---|---|
| optimum, widths front to back | 2 2 2 2 2 2 2 2 3 3 5 7 26 | 5 3 2 2 2 2 3 3 3 4 5 8 18 | 5 3 3 3 3 3 3 3 4 4 6 7 13 | 4 3 3 2 2 2 3 3 3 4 5 8 18 |
| η of the optimum | 0.122 | 0.121 | 0.100 | 0.118 |
| η of the combined set's optimum (… 6 34) | 0.142 | 0.212 | 0.223 | 0.199 |
| η of the optimum with widths ≤ 15 | 0.127 | 0.122 | 0.100 | 0.118 |
| η of near uniform | 0.229 | 0.162 | 0.119 | 0.156 |
| energy share behind layer 26 | 17 % | 27 % | 32 % | 28 % |

- The optimal back channel shortens as the momentum grows.
- The combined set's optimum, with its 34-layer back channel, mixes markedly more above 20 GeV/c.
- **The optimum with channels of at most 15 layers is within 0.005 of the optimum in every range.**
- With all five classes (including J in (0.2, 0.3], scarce below 20 GeV/c), the picture is the same: back channels 26, 22, 16 and 19. The η of the combined set's optimum is 0.142, 0.193, 0.241 and 0.220; that of the widths ≤ 15 optimum is 0.128, 0.146, 0.138 and 0.149 (`results/oracle_pairs_proton/`).
- O60 and O1 from the interval costs agree with direct cell sums to 7·10⁻¹⁶.

## Which events the oracle optimum is tuned to

`scripts/readout_oracle_classes.py`: the oracle per overlap class of the combined p + p set (`results/<dataset>/overlap_class_optima.csv`).

| overlap class | events | share of the total range Σ(O1 − O60) | optimum of the class alone | η of the overall optimum within the class (own optimum) |
|---|---|---|---|---|
| 0 % | 5000 | 0.0002 | 5 3 2 1 3 3 4 3 6 8 8 5 9 | 0.090 (0.004) |
| 10 % | 5000 | 0.041 | 3 2 3 2 2 2 2 4 4 4 5 7 20 | 0.163 (0.097) |
| 20 % | 5000 | 0.426 | 2 2 2 2 1 2 2 2 2 3 4 6 30 | 0.159 (0.142) |
| 30 % | 4728 | 0.493 | 2 1 1 1 1 1 1 1 1 2 3 4 41 | 0.128 (0.105) |
| 40 %+ | 597 | 0.039 | 1 1 1 1 1 1 1 1 2 47 1 1 1 | 0.128 (0.026) |

- The 20 % and 30 % classes make up 92 % of the range that a partition can influence. The overall optimum (… 6 34) is close to their optima, whose back channels are 30 and 41 layers.
- The 0 % and 10 % classes contribute almost nothing to the oracle, but as many events to a network's mean error. Their optima are more even.
- The pion set shows the same pattern: 42 % and 51 % for the 20 % and 30 % classes, back channels 29 and 41.

## A readout threshold (oracle)

`scripts/readout_oracle_threshold.py` adds a threshold T to every readout cell (tower × channel): a cell below T is not read out.

- **The data have no threshold.** The CSV files hold every Geant4 deposit: half of the proton cells have less than 16 keV.
- **The MIP scale is taken from the data:** 1 MIP is the most probable cell energy of the muon pairs, 0.675 MeV. Cells of at least 0.5 MIP are 15.5 % of the proton cells and carry 94 % of the energy.
- **Cost with a threshold:** per readout cell, the mixed energy min(E_A, E_B) if the cell is read out, its whole energy if it is not, over the event energy. With T = 0 this is the oracle of step 1, which the script checks. The cost stays additive over channels, so the optimum is exact for every C.

**Optimal number of channels (combined sets, 0–20 GeV/c):**

| T (MIP) | 0 | 0.1 | 0.25 | 0.5 | 1 |
|---|---|---|---|---|---|
| p + p | 60 | 23 | 20 | 17 | 8 |
| π + π | 60 | 32 | 27 | 22 | 9 |

At these thresholds the C = 13 optimum of the combined set has an even longer back channel (39–45 layers).

**Pairs over 0–80 GeV/c at T = 0.25 MIP (proton; cost, lower is better):**

| | 0–20 | 20–40 | 40–80 | 0–80 GeV/c |
|---|---|---|---|---|
| optimal C | 17 | 27 | 35 | 35 |
| C = 13 optimum at this threshold | 0.0589 (… 8 31) | 0.0612 (… 8 23) | 0.0598 (… 8 17) | 0.0698 (… 8 21) |
| optimum without threshold, widths ≤ 15 | 0.0594 | 0.0615 | 0.0599 | 0.0700 |
| combined set's optimum (… 6 34) | 0.0590 | 0.0631 | 0.0660 | 0.0737 |
| every layer (C = 60) | 0.0622 | 0.0610 | 0.0584 | 0.0672 |

- At every threshold up to 1 MIP and in every range, the widths ≤ 15 partition (found without a threshold) is within 0.0006 of the C = 13 optimum.
- Pions show the same, e.g. 40–80 GeV/c at 0.25 MIP: 0.0566 (optimum), 0.0566 (widths ≤ 15), 0.0663 (the combined pion set's optimum).
- Files: `results/oracle_threshold/` (combined sets) and `results/oracle_threshold/pairs_<particle>/`.

## Mean longitudinal profiles

`results/profiles/` (single showers, 0–80 GeV/c):

| proton, p (GeV/c) | 50 % of the energy before layer | 90 % before layer | share behind layer 24 | share behind layer 36 |
|---|---|---|---|---|
| 0–5 | 6 | 24 | 10 % | 3 % |
| 10–20 | 13 | 36 | 25 % | 10 % |
| 40–80 | 16 | 40 | 33 % | 14 % |

Pions are similar, slightly deeper.

## Files of step 2 (all run from the repository root)

| script | what it does | results |
|---|---|---|
| `scripts/readout_models.py` | specialists per partition on the combined sets (`--arch net1/net3`, `--split showers`, `--synth N`, `--max-widths`, `--threshold-mip`, `--seeds`) | `results/models_<dataset>_<settings>/` |
| `scripts/readout_compare.py` | all specialist checkpoints on val_opt (`--split test` once at the end), differences with a seed × event bootstrap | `results/compare_*` |
| `scripts/readout_search.py` | partition-conditioned net3, 426 candidates, ±1 local search; selection on half A of val_opt, value on half B | `results/search_*` |
| `scripts/readout_learned.py` | partition learned jointly with the network (soft or straight-through) | `results/learned_*` |
| `scripts/readout_diagnostics.py` | depth ablation, comparison with the library model | `results/diagnostics/` |
| `scripts/readout_lib_reference.py` | the library's FractionResUNet3D predictions in the cell-level metric | `results/lib_reference/` |
| `scripts/readout_single_cells.py` | 5 % of the 2M-event 0–80 GeV/c samples as cells (streamed) | `lib/cache/readout_single_*.npz` |
| `scripts/readout_energy.py` | momentum of single showers per partition | `results/energy_<particle>*/` |
| `scripts/readout_models_pairs.py` | segmentation networks on 0–80 GeV/c pairs of single showers | `results/models_pairs_*` |
| `scripts/readout_oracle_pairs.py` | the oracle on 0–80 GeV/c pairs per momentum range | `results/oracle_pairs_*` |
| `scripts/readout_oracle_threshold.py` | the oracle with a readout threshold (combined sets, `--pairs-from` for pairs) | `results/oracle_threshold/` |
| `scripts/readout_oracle_classes.py` | the oracle per overlap class | `results/<dataset>/overlap_class_optima.csv` |
| `scripts/readout_transverse.py` | the oracle for tower groupings | `results/transverse/` |
| `scripts/readout_summary.py` | all criteria per partition | `results/summary_partitions.csv` |
| `scripts/readout_depth_errors.py` | where in depth the networks' per-layer error arises (per layer group, mean over seeds) | `results/depth_errors/` |
| `scripts/readout_axes.py` | the classical two-axis segmentation (tried, not a criterion) | `results/axes_*` |
| `scripts/readout_queue.sh` | a GPU job queue with a memory limit, used for the night runs | – |

## How A and B separate with depth

`results/<dataset>/separation_by_depth.csv` (from `scripts/readout_oracle_classes.py`) shows, per overlap class and layer group:
- the energy-weighted distance between the centroids of A and B, in towers;
- the mixed share of the group's energy.

Only events in which both showers deposit in the group count.

| p + p, overlap class | layers 0–6 | 6–12 | 12–24 | 24–36 | 36–60 |
|---|---|---|---|---|---|
| 20 %: distance / mixed share | 2.23 / 0.032 | 2.21 / 0.041 | 2.53 / 0.033 | 3.89 / 0.018 | 6.28 / 0.008 |
| 30 %: distance / mixed share | 1.40 / 0.072 | 1.37 / 0.082 | 1.92 / 0.056 | 3.87 / 0.016 | 5.70 / 0.012 |

- In overlapping proton pairs the two showers are 3–4 times farther apart behind layer 36 than in front, and mix little there. The oracle counts only the mixing, so it rates merging these layers as cheap.
- Pions show the same in the 20 % class. In the 30 % class (8173 layer slices behind layer 36), the distance behind layer 36 is 1.7 towers and the mixed share 0.082.

## Momentum of single showers (proton, 0–80 GeV/c)

`scripts/readout_energy.py`: one network per partition (8 epochs, one seed) on 70 124 training showers, evaluated on 15 117 val_opt showers. The loss is mean((p̂ − p)² / p). The width is half the 16–84 % range of (p̂ − p) / p.

| partition | C | val loss | difference to 60 layers (95 % bootstrap) | width at 0–5 / 10–20 / 40–60 / 60–80 GeV/c |
|---|---|---|---|---|
| every layer | 60 | 1.502 | – | 0.301 / 0.117 / 0.086 / 0.082 |
| constraint B (2 2 2 2 3 3 3 3 8 8 8 8 8) | 13 | 1.551 | +0.049 [−0.009, +0.107] | 0.340 / 0.132 / 0.090 / 0.086 |
| near uniform | 13 | 1.633 | +0.131 [+0.042, +0.228] | 0.342 / 0.133 / 0.090 / 0.084 |
| ePIC readout (5 5 10 10 10 10 10) | 7 | 1.637 | +0.135 [+0.049, +0.234] | 0.319 / 0.134 / 0.093 / 0.087 |
| oracle optimum (… 3 6 36) | 13 | 1.700 | +0.198 [+0.119, +0.286] | 0.324 / 0.138 / 0.095 / 0.092 |

- The oracle optimum has the largest loss of the 13-channel partitions. Its 36-layer back channel holds a third of the energy at 40–80 GeV/c.
- B, whose back channels are 8 layers wide, is not distinguishable from all 60 layers in the loss.
- The oracle optimum is better than B only below 5 GeV/c, thanks to its finer front.
- Two seeds and the test split for more partitions are in the section on single showers below.

## Partition-conditioned network over 426 candidates

`scripts/readout_search.py` trains one net3 with new pairs on random 13-channel partitions:
- Dirichlet widths in random order;
- the same sorted from fine to coarse;
- perturbed oracle candidates.

The network then evaluates 426 candidates:
- the oracle optimum for every maximum width W = 5 … 60;
- the 200 best oracle partitions (k-best dynamic programme, checked against enumeration);
- 200 random partitions;
- B, equal quantiles, near uniform and geometric widths.

val_opt is split into two halves by event number. Selection uses half A, values are given on half B. The rankings of the two halves agree (Spearman 0.80). Results (`results/search_combined_20k_v3_coords_net3_synth15000/`):

| candidates | per-layer MAE on half B |
|---|---|
| oracle optimum with W ≤ 14 (W = 5 … 14) | 0.1622 – 0.1627 |
| oracle optimum with W = 15 … 31 | 0.1633 – 0.1640 |
| oracle optimum with W ≥ 32 (the unconstrained optimum has W = 36) | 0.1650 – 0.1663 |
| the 200 best oracle partitions | 0.1650 ± 0.0007 |
| 200 random partitions | 0.1633 (mean) |
| near uniform / B / equal quantiles | 0.1620 / 0.1628 / 0.1649 |

- Spearman between the oracle η and the network's MAE over all candidates: −0.28.
- **Compared with the oracle optimum** on half B (paired by event), the best partitions are lower by 0.003 [0.0015, 0.0045], among them W ≤ 6, 8, 10, 12 and the local-search results.
- **The local search** (±1 moves of one cut from the three best candidates on half A) improves half A by at most 0.0006 and half B by at most 0.0012; the optimum is broad and flat.
- The conditioned network sees the near-uniform partitions often in training, which may favour them. The specialists (below) do not have this bias.

## The floor of each partition and the networks' error

The floor is the per-layer MAE of a perfect channel-level prediction (p_c = f_A of the channel). It is the part of the error that merging alone causes. `results/floors_val.csv` (val_opt) gives:

| partition | widths | floor | oracle η |
|---|---|---|---|
| oracle optimum | 1 1 2 1 1 1 2 2 2 2 3 6 36 | 0.0134 | 0.166 |
| widths ≤ 12 | 1 1 2 2 2 2 2 3 3 6 12 12 12 | 0.0149 | 0.175 |
| widths ≤ 8 | 2 2 2 2 2 2 3 5 8 8 8 8 8 | 0.0188 | 0.216 |
| constraint B | 2 2 2 2 3 3 3 3 8 8 8 8 8 | 0.0189 | 0.216 |
| near uniform | 5 4 5 4 5 5 4 5 5 4 5 4 5 | 0.0283 | 0.353 |
| ePIC readout (C = 7) | 5 5 10 10 10 10 10 | 0.0353 | 0.471 |
| one channel | 60 | 0.0651 | 1 |

- The floor ranks the partitions like the oracle.
- The networks' errors are around 0.16, an order of magnitude above every floor. Most of their error is in predicting the fractions, not in the merging.
- The oracle optimum has the lowest floor but a higher network error than most 13-channel partitions (specialists below). Finer channels at the back help the prediction more than the extra merging costs.

## Methods tried and not used as criteria

**Partition learned jointly with the network** (`learned.py`, `scripts/readout_learned.py`). The 12 cuts are continuous parameters: layers belong to channels with a sigmoid membership of temperature τ, and the per-layer error is written with that membership. At τ → 0 the soft batch reproduces the hard tokens exactly (checked: same tokens, same metric).
- **Soft membership (τ 2 → 0.05):** the cuts drift to the empty back and give 1 1 1 1 1 47 2 1 1 1 1 1 1. At high τ every cut blurs its neighbours, which is cheapest where there is no energy.
- **Straight-through** (hard partition forward, soft gradient):
  - from near uniform it ends at 1 2 1 13 14 8 3 3 2 4 3 4 2; the jointly trained network scores 0.1512 on val_opt;
  - from the oracle optimum it ends at 1 1 1 1 1 34 4 4 5 3 1 2 2.
- **Check with standard training:** a specialist trained in the standard way on the first learned partition scores 0.1638, 0.1774 and 0.1763 (three seeds; mean 0.1725), worse than the oracle-type partitions below. The 0.1512 belongs to the joint training, which also optimises the per-layer error directly.
- **Reason:** the gradient of a cut sees the immediate change of the loss: a channel's target is purer when the channel is placed where f_A does not change with depth. It does not see what finer inputs give the network after retraining.

**Classical segmentation with two shower axes** (`axes.py`). Energy-weighted EM fits two straight lines (through the IP, or free) to the readout cells and assigns cells by their lateral distance. On 120 val_opt events it is best with one channel (0.207) and worse with all 60 layers (0.220–0.232). With a single Gaussian lateral profile it does not use the depth, so it does not rank partitions by the information they keep.

## The training loss matters more than the partition

The jointly trained network of the learned partition was tested against a control: the same code, with the partition frozen (`readout_learned.py --lr-part 0`).

| run | partition | per-layer MAE (val_opt) |
|---|---|---|
| partition learned from near uniform | 1 2 1 13 14 8 3 3 2 4 3 4 2 | 0.1512 |
| the same training, partition frozen at near uniform | 5 4 5 4 5 5 4 5 5 4 5 4 5 | 0.1510 |
| specialist (cross-entropy only), near uniform | 5 4 5 4 5 5 4 5 5 4 5 4 5 | 0.1633 |

- Learning the partition adds nothing. What lowers the error is the loss: the cross-entropy plus the per-layer MAE itself, trained through the straight-through code.
- This lowers the metric by about 0.012, more than any difference between 13-channel partitions measured here. All specialists in this study were trained with the cross-entropy only.
- **The same frozen training for other partitions** (one run each, val_opt): near uniform 0.1510, constraint B 0.1512, widths ≤ 8 0.1612, oracle optimum 0.1637.
  - With cross-entropy only, their seed means are 0.1610, 0.1636, 0.1625 and 0.1656.
  - The better loss lowers near uniform and B by about 0.01 and the oracle optimum by 0.002, so with it the oracle optimum is about 0.013 above near uniform and B.
  - Widths ≤ 8, almost the same partition as B, is 0.010 above B in this single run. That is the size of the spread between runs seen elsewhere, so single runs of this training do not separate partitions closer than about 0.01.

## Specialists with seeds (proton pairs, 0–20 GeV/c, no threshold)

`scripts/readout_compare.py` evaluates every specialist checkpoint (net3 with new pairs, grouped split, cross-entropy, 8 epochs). The differences are resampled over seeds and events (hierarchical bootstrap). The test split was evaluated once, after all training. Rows with one seed carry no seed spread in their interval.

| partition | widths | seeds | val_opt mean (sd) | − 60 layers, val_opt [95 %] | − oracle optimum, val_opt [95 %] | test mean | − oracle optimum, test [95 %] |
|---|---|---|---|---|---|---|---|
| every layer (C = 60) | 60 × 1 | 3 | 0.1576 (0.0030) | – | -0.0080 [-0.0126, -0.0035] | 0.1569 | -0.0076 [-0.0126, -0.0029] |
| optimum, widths ≤ 12 | 1 1 2 2 2 2 2 3 3 6 12 12 12 | 1 | 0.1587 (–) | +0.0011 [-0.0018, +0.0044] | -0.0069 [-0.0105, -0.0032] | 0.1567 | -0.0078 [-0.0125, -0.0035] |
| optimum of 0–80 GeV/c pairs | 4 3 2 2 2 2 3 3 3 4 5 8 19 | 1 | 0.1602 (–) | +0.0026 [-0.0003, +0.0058] | -0.0054 [-0.0091, -0.0017] | 0.1596 | -0.0050 [-0.0095, -0.0007] |
| near uniform | 5 4 5 4 5 5 4 5 5 4 5 4 5 | 3 | 0.1610 (0.0020) | +0.0034 [-0.0001, +0.0070] | -0.0046 [-0.0088, -0.0006] | 0.1597 | -0.0048 [-0.0101, +0.0000] |
| optimum, widths ≤ 6 | 2 3 2 3 3 5 6 6 6 6 6 6 6 | 1 | 0.1622 (–) | +0.0046 [+0.0016, +0.0080] | -0.0034 [-0.0071, +0.0004] | 0.1615 | -0.0030 [-0.0077, +0.0012] |
| search best | 1 1 2 2 1 3 2 3 5 9 13 8 10 | 2 | 0.1624 (0.0044) | +0.0048 [-0.0004, +0.0100] | -0.0032 [-0.0087, +0.0022] | 0.1624 | -0.0021 [-0.0084, +0.0043] |
| optimum, widths ≤ 8 | 2 2 2 2 2 2 3 5 8 8 8 8 8 | 3 | 0.1625 (0.0041) | +0.0049 [+0.0005, +0.0097] | -0.0031 [-0.0081, +0.0020] | 0.1615 | -0.0030 [-0.0083, +0.0025] |
| optimum, widths 2/3/8 (B) | 2 2 2 2 3 3 3 3 8 8 8 8 8 | 3 | 0.1636 (0.0029) | +0.0060 [+0.0021, +0.0098] | -0.0020 [-0.0065, +0.0022] | 0.1625 | -0.0020 [-0.0071, +0.0029] |
| oracle optimum (DP) | 1 1 2 1 1 1 2 2 2 2 3 6 36 | 3 | 0.1656 (0.0037) | +0.0080 [+0.0035, +0.0126] | – | 0.1645 | – |
| optimum, widths ≤ 10 (A) | 1 1 2 2 2 2 2 3 5 10 10 10 10 | 1 | 0.1673 (–) | +0.0098 [+0.0066, +0.0131] | +0.0017 [-0.0018, +0.0055] | 0.1651 | +0.0006 [-0.0039, +0.0049] |
| learned (straight-through, from near uniform) | 1 2 1 13 14 8 3 3 2 4 3 4 2 | 3 | 0.1725 (0.0075) | +0.0149 [+0.0068, +0.0216] | +0.0069 [-0.0013, +0.0139] | 0.1713 | +0.0067 [-0.0020, +0.0146] |
| optimum, widths ≤ 15 | 1 1 2 1 2 2 2 2 3 4 10 15 15 | 1 | 0.1734 (–) | +0.0158 [+0.0125, +0.0193] | +0.0077 [+0.0038, +0.0117] | 0.1724 | +0.0079 [+0.0034, +0.0123] |

- The order on the test split follows val_opt.
- The spread between seeds is 0.002–0.004 (sd), with single runs up to 0.006 away from their partition's mean (widths ≤ 8: 0.1596, 0.1607, 0.1672). The single-seed rows (widths ≤ 6, 10, 12, 15, the pair optimum) are therefore no ranking.
- The depth of the error (`results/depth_errors/`): the oracle optimum's extra error over 60 layers is spread over all depths and is largest in layers 12–36. Its long back channel affects the prediction of the whole event, not only of the merged layers.

## Other settings: readout threshold, pions, 0–80 GeV/c pairs (one seed each)

These runs have one seed per partition, so differences below about 0.005 are within the spread between trainings.

**Readout threshold 0.25 MIP (proton pairs, 0–20 GeV/c):**

| partition | widths | val_opt | test |
|---|---|---|---|
| every layer (C = 60) | 60 × 1 | 0.1547 | 0.1521 |
| optimum, widths ≤ 15 | 1 1 2 1 2 2 2 2 3 4 10 15 15 | 0.1563 | 0.1564 |
| optimum, widths ≤ 12 | 1 1 2 2 2 2 2 3 3 6 12 12 12 | 0.1566 | 0.1560 |
| oracle optimum (DP) | 1 1 2 1 1 1 2 2 2 2 3 6 36 | 0.1571 | 0.1572 |
| optimum, widths ≤ 8 | 2 2 2 2 2 2 3 5 8 8 8 8 8 | 0.1634 | 0.1635 |
| near uniform | 5 4 5 4 5 5 4 5 5 4 5 4 5 | 0.1639 | 0.1631 |

**Pion pairs (0–20 GeV/c):**

| partition | widths | val_opt | test |
|---|---|---|---|
| oracle optimum (DP) | 2 2 1 1 1 1 1 2 2 2 3 5 37 | 0.1581 | 0.1591 |
| optimum, widths ≤ 8 | 3 2 2 2 2 2 3 4 8 8 8 8 8 | 0.1663 | 0.1656 |
| optimum, widths ≤ 15 | 2 2 1 1 1 2 2 2 3 4 10 15 15 | 0.1675 | 0.1670 |
| every layer (C = 60) | 60 × 1 | 0.1679 | 0.1656 |
| optimum, widths ≤ 12 | 2 2 2 1 2 2 2 2 3 6 12 12 12 | 0.1723 | 0.1705 |

**0–80 GeV/c proton pairs** (pairs of single showers, 1000 per J class; `scripts/readout_models_pairs.py`):

| partition | widths | val | test |
|---|---|---|---|
| optimum of the combined (0–20 GeV/c) set | 1 1 2 1 1 2 2 2 2 3 3 6 34 | 0.2223 | 0.2214 |
| optimum of the combined set, widths ≤ 12 | 1 1 2 2 2 2 2 3 3 6 12 12 12 | 0.2268 | 0.2264 |
| every layer (C = 60) | 60 × 1 | 0.2285 | 0.2295 |
| near uniform | 5 4 5 4 5 5 4 5 5 4 5 4 5 | 0.2333 | 0.2343 |
| optimum of 0–80 GeV/c pairs, widths ≤ 15 | 4 3 2 2 2 2 3 3 4 5 6 9 15 | 0.2364 | 0.2373 |
| optimum of 0–80 GeV/c pairs | 4 3 2 2 2 2 3 3 3 4 5 8 19 | 0.2490 | 0.2490 |

- **With a 0.25 MIP threshold** on every readout cell, the partitions with a fine front are together:
  - on val_opt, all 60 layers, widths ≤ 15, widths ≤ 12 and the oracle optimum lie within 0.0025 of each other;
  - on the test split the three 13-channel ones lie within 0.0012 of each other, and all 60 layers are 0.004–0.005 lower;
  - widths ≤ 8 (2-layer front) and near uniform (4–5-layer front) are 0.006–0.007 above the oracle optimum on both splits.
- **On the combined pion set,** the oracle optimum is the lowest of the partitions trained so far.
- **On 0–80 GeV/c proton pairs:**
  - the oracle optimum of the combined set is the lowest and below 60 layers;
  - the partitions whose first channels are 4–5 layers wide (the pair oracle's optimum and its widths ≤ 15 version, near uniform) are higher.
  - The 60-layer network catches up during training (training losses: −0.034 at epoch 2, −0.006 at epoch 8 relative to the oracle optimum), so this ranking may depend on the 8-epoch budget.

## Momentum of single showers: all partitions, two seeds, test split

`scripts/readout_energy.py`; the loss is mean((p̂ − p)² / p) over the showers (lower is better). Proton:

| partition | widths | val_opt loss, seed 0 / 1 | test loss, seed 0 / 1 |
|---|---|---|---|
| every layer (C = 60) | 60 × 1 | 1.502 / 1.532 | 1.319 / 1.392 |
| optimum, widths ≤ 8 | 2 2 2 2 2 2 3 5 8 8 8 8 8 | 1.577 / – | 1.422 / – |
| optimum, widths ≤ 12 | 1 1 2 2 2 2 2 3 3 6 12 12 12 | 1.608 / – | 1.435 / – |
| search best | 1 1 2 2 1 3 2 3 5 9 13 8 10 | 1.580 / – | 1.447 / – |
| optimum of 0–80 GeV/c pairs, widths ≤ 15 | 4 3 2 2 2 2 3 3 4 5 6 9 15 | 1.610 / – | 1.452 / – |
| optimum of 0–80 GeV/c pairs | 4 3 2 2 2 2 3 3 3 4 5 8 19 | 1.655 / – | 1.456 / – |
| optimum, widths ≤ 10 (A) | 1 1 2 2 2 2 2 3 5 10 10 10 10 | 1.574 / – | 1.464 / – |
| optimum, widths 2/3/8 (B) | 2 2 2 2 3 3 3 3 8 8 8 8 8 | 1.551 / 1.594 | 1.464 / 1.413 |
| optimum, widths ≤ 15 | 1 1 2 1 2 2 2 2 3 4 10 15 15 | 1.580 / – | 1.470 / – |
| near uniform | 5 4 5 4 5 5 4 5 5 4 5 4 5 | 1.633 / – | 1.480 / – |
| ePIC readout, 7 segments | 5 5 10 10 10 10 10 | 1.637 / – | 1.493 / – |
| learned (straight-through, from near uniform) | 1 2 1 13 14 8 3 3 2 4 3 4 2 | 1.663 / – | 1.495 / – |
| oracle optimum (DP) | 1 1 2 1 1 1 2 2 2 2 3 6 36 | 1.700 / 1.763 | 1.531 / 1.499 |

Pion:

| partition | widths | val_opt loss, seed 0 / 1 | test loss, seed 0 / 1 |
|---|---|---|---|
| every layer (C = 60) | 60 × 1 | 1.987 / 1.961 | 1.977 / 1.962 |
| near uniform | 5 4 5 4 5 5 4 5 5 4 5 4 5 | 2.103 / – | 2.198 / – |
| optimum, widths ≤ 8 | 3 2 2 2 2 2 3 4 8 8 8 8 8 | 2.181 / 2.100 | 2.224 / 2.154 |
| optimum, widths 2/3/8 (B) | 3 2 2 2 2 3 3 3 8 8 8 8 8 | 2.105 / 2.179 | 2.267 / 2.149 |
| optimum of 0–80 GeV/c pairs, widths ≤ 15 | 4 3 2 2 2 3 3 3 4 4 6 9 15 | 2.220 / – | 2.307 / – |
| ePIC readout, 7 segments | 5 5 10 10 10 10 10 | 2.203 / – | 2.321 / – |
| optimum, widths ≤ 15 | 2 2 1 1 1 2 2 2 3 4 10 15 15 | 2.198 / – | 2.355 / – |
| optimum of 0–80 GeV/c pairs | 4 3 2 2 2 3 3 3 3 4 5 8 18 | 2.305 / – | 2.406 / – |
| oracle optimum (DP) | 2 2 1 1 1 1 1 2 2 2 3 5 37 | 2.215 / 2.159 | 2.424 / 2.330 |

- **Protons:** the oracle optimum has the highest loss of the 13-channel partitions in all four columns.
- **Pions:** it is the highest on the test split (both seeds); on val_opt the 0–80 GeV/c pair optimum (seed 0) and B (seed 1) are higher.
- **Spread:** the spread between the two seeds of one partition is 0.03–0.12. The other 13-channel partitions lie within it of each other.

## Limitations

- **Seeds:**
  - the proton specialists without threshold have 1–3 seeds;
  - the threshold, pion and 0–80 GeV/c pair networks have one seed;
  - the momentum networks have one or two.
  - The spread between trainings (sd ≈ 0.004 in the per-layer MAE) is as large as most differences between 13-channel partitions.
- All networks were trained for 8 epochs and were still improving; longer training was not compared.
- **The readout model is simple:** a hard threshold per readout cell in some runs, no noise, no SiPM saturation and no time information.
- **Only same-species pairs** (p + p, π + π) were used; mixed pairs (Norbert's and Robert's phase III) were not.
- **Hardware is not checked:** whether constraint B is feasible with 108 channels per readout (8 towers?) is for Norbert to say.
- **Test once:** the locked test splits were evaluated once at the end, for the partitions listed in the final tables; no choice was made on them.
