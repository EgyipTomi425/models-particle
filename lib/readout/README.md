**English** | [Magyar](README.hu.md)

# Final comparison (2026-12-02): the old networks and the x-y networks on two 13-channel readouts

## What was compared, and how

**The two readouts.**
- **hw#1 = 3 2 2 2 2 3 3 3 8 8 8 8 8.** Built only from 2-, 3- and 8-layer summers (the issue's phase II B). Of all
  90,090 such orderings it has the smallest oracle loss (η 0.224, `hw238/summary.md`); its four 2-layer channels
  follow each other. The issue's swap search with the frozen model ended at 3 2 2 2 3 2 3 3 8 8 8 8 8 (P*_2/3/8, val
  0.17332 against 0.17335); the two are one swap apart, the swap is not significant in either direction (Δ +0.00003
  [−0.00008, +0.00014]), and they are equal within the noise in every comparison.
- **DP ≤ 6 = 3 3 3 3 3 4 5 6 6 6 6 6 6.** The best partition with free widths: the smallest largest regret over all
  models and protocols, on val_opt and on test (section "Which partition is near the best for every model").

**The models compared.**
- **Old model (2026-09):** the lib's original networks, on their own data (combined events, 0–20 GeV/c), the momentum
  and angle networks with the contribution time. Their numbers are another metric on other data and are listed only
  for orientation.
- **Baseline:** the same architectures retrained on the balanced pairs without the contribution time, reading all 60
  layers (segmentation 3 seeds, momentum and angle seed 0).
- **Old architecture, fine-tuned to the readout:** the baseline networks, 1 epoch on 20k train pairs read out with that
  partition (segmentation 3 seeds, momentum and angle seed 0).
- **x-y networks** (`lib/readout/xyclsz.py`), trained directly on the readout, seed 0:
  - the input is the detector's own cells (tower × channel): energy, energy per layer, the channel's depth and width,
    the tower position; no voxel grid and no normalisation computed from the data;
  - every channel is one x-y slice; 3×3 convolutions run on its tower lattice, then the slice is summarised into one
    token, and a transformer along z connects the 13 slices (the longitudinal development);
  - segmentation: two slots split the cells of an event between the two showers; momentum and angle: one number per
    shower from an attention-pooled summary of its slices;
  - **shared filters:** one set of 3×3 filters for every channel, scaled and shifted per channel by a function of the
    channel's depth and width;
  - **per-channel filters:** every channel has its own filters of the same size, computed for all channels in one
    grouped matrix product (`torch.nn.functional.grouped_mm`).

**How the x-y networks were trained** (fixed before any result).
- Shared filters: 8 epochs from scratch, then 4 more epochs at a lower learning rate (1e-4).
- Per-channel filters: the same 8-epoch shared model, converted exactly into per-channel filters
  (`per_channel_from_shared`: each channel starts with the shared filters times its own depth-and-width factors, so
  the output is unchanged), then the same 4 epochs. Both arms see the same data in the same order with the same
  schedule. Trained from scratch the per-channel network learned more slowly (0.1266 after 8 epochs on DP ≤ 6), so
  this is the fair test of the extra freedom.
- For context, the shared-filter network on all 60 layers was trained the same way (8 + 4 epochs).
- Momentum and angle: the same showers and truth as the old models (the A and B showers of the train pairs; on test
  the 30,000 showers of the test pairs, each alone, i.e. with perfect segmentation). Loss: momentum Huber on log p;
  angle Huber on θ in units of 10 mrad, as the old angle model.

**How to read the tables.**
- All numbers are on the locked test pairs (15,000 pairs; 30,000 showers for momentum and angle), evaluated once.
- **Δ vs baseline:** the row's error relative to the retrained baseline reading all 60 layers; negative is better. For
  the x-y rows this is a 13-channel network against the old network with the full 60-layer depth resolution.
- **Δ vs old architecture, same readout:** the x-y network against the fine-tuned old network on the same 13 channels:
  what the new architecture adds on the same input.
- Brackets: paired bootstrap 95 % over the events (both showers of an event together). They hold the event noise only,
  not the spread between training seeds.
- Parameters and predictions per second: network forward only, inputs already on the GPU, one H200, the old pipelines'
  own evaluation batch sizes (64 events, 128 showers) and mixed precision (`lib/scripts/readout13_speed.py`,
  `results/readout13/pp_k0.2/speed.csv`). A readout does not change the old networks' input (the 32³ grid), so the
  fine-tuned ones run at the baseline's speed.

## Results (test)

**Segmentation** (15,000 test pairs). MAE_w60 is the fraction of an event's energy the network gives to the wrong
shower, averaged over the events. The shower energy error is the median |Ê_A/E_A − 1| on the 11,244 events whose
showers share a tower (the others are easy for every network).

| model | readout | MAE_w60 | shower energy error, shared-tower events | parameters | events/s | Δ vs baseline [95 %] | Δ vs old architecture, same readout [95 %] |
|---|---|---|---|---|---|---|---|
| old model (2026-09) ¹ | 60 layers | (0.126) ¹ | – | 5.66 M | – | – | – |
| baseline: old architecture, retrained | 60 layers | 0.1612 | 21.4 % | 5.66 M | 1,045 | – | – |
| old architecture, fine-tuned | hw#1 | 0.1630 | 36.8 % | 5.66 M | 1,045 | +1.1 % [+0.8, +1.4] | – |
| old architecture, fine-tuned | DP ≤ 6 | 0.1634 | 38.1 % | 5.66 M | 1,045 | +1.4 % [+1.0, +1.7] | – |
| x-y, shared filters | hw#1 | 0.1061 | 4.3 % | 1.17 M | 4,105 | −34.2 % [−34.9, −33.4] | −34.9 % [−35.6, −34.1] |
| x-y, shared filters | DP ≤ 6 | 0.1068 | 4.2 % | 1.17 M | 4,105 | −33.7 % [−34.5, −33.0] | −34.6 % [−35.4, −33.9] |
| x-y, per-channel filters | hw#1 | 0.1060 | 4.2 % | 5.08 M | 4,367 | −34.2 % [−34.9, −33.5] | −35.0 % [−35.7, −34.2] |
| x-y, per-channel filters | DP ≤ 6 | 0.1068 | 4.3 % | 5.08 M | 4,367 | −33.8 % [−34.5, −33.0] | −34.7 % [−35.4, −33.9] |
| context: x-y, shared filters | 60 layers | 0.1028 | 4.0 % | 1.17 M | – | −36.2 % [−36.9, −35.5] | – |

¹ The original network on its own validation set (combined 0–20 GeV/c events), energy-weighted hit-level MAE: another
metric on other data, not comparable with the column.

**Momentum** (30,000 test showers, each alone). σ68 = (q84 − q16)/2 of p̂/p − 1.

| model | readout | σ68 | parameters | showers/s | Δ vs baseline [95 %] | Δ vs old architecture, same readout [95 %] |
|---|---|---|---|---|---|---|
| old model (2026-09) ¹ | 60 layers | (MAE 1.18 GeV/c, R² 0.879) ¹ | 5.02 M | – | – | – |
| baseline: old architecture, retrained | 60 layers | 10.22 % | 5.02 M | 6,405 | – | – |
| old architecture, fine-tuned | hw#1 | 11.67 % | 5.02 M | 6,405 | +14.2 % [+12.4, +15.8] | – |
| old architecture, fine-tuned | DP ≤ 6 | 11.46 % | 5.02 M | 6,405 | +12.1 % [+10.5, +13.6] | – |
| x-y, shared filters | hw#1 | 9.10 % | 0.83 M | 16,788 | −11.0 % [−12.6, −9.6] | −22.0 % [−23.5, −20.6] |
| x-y, shared filters | DP ≤ 6 | 8.94 % | 0.83 M | 16,788 | −12.6 % [−14.1, −11.2] | −22.0 % [−23.3, −20.6] |
| x-y, per-channel filters | hw#1 | 9.13 % | 3.76 M | 16,715 | −10.7 % [−12.3, −9.3] | −21.8 % [−23.3, −20.4] |
| x-y, per-channel filters | DP ≤ 6 | 9.15 % | 3.76 M | 16,715 | −10.5 % [−12.1, −9.1] | −20.2 % [−21.5, −18.8] |
| context: x-y, shared filters | 60 layers | 8.59 % | 0.83 M | – | −16.0 % [−17.5, −14.7] | – |

¹ On its own data (0–20 GeV/c), with the contribution time; another metric, not comparable.

**Polar angle θ** (30,000 test showers, each alone). σ68 of θ̂ − θ in mrad.

| model | readout | σ68 (mrad) | parameters | showers/s | Δ vs baseline [95 %] | Δ vs old architecture, same readout [95 %] |
|---|---|---|---|---|---|---|
| old model (2026-09) ¹ | 60 layers | (MAE 1.96) ¹ | 4.72 M | – | – | – |
| baseline: old architecture, retrained | 60 layers | 1.000 | 4.72 M | 980 | – | – |
| old architecture, fine-tuned | hw#1 | 1.142 | 4.72 M | 980 | +14.2 % [+12.8, +15.5] | – |
| old architecture, fine-tuned | DP ≤ 6 | 1.148 | 4.72 M | 980 | +14.7 % [+13.1, +16.1] | – |
| x-y, shared filters | hw#1 | 1.343 | 0.83 M | 16,788 | +34.2 % [+32.0, +36.1] | +17.5 % [+15.6, +19.1] |
| x-y, shared filters | DP ≤ 6 | 1.352 | 0.83 M | 16,788 | +35.2 % [+32.9, +37.1] | +17.8 % [+16.0, +19.6] |
| x-y, per-channel filters | hw#1 | 1.386 | 3.76 M | 16,715 | +38.5 % [+36.6, +40.7] | +21.3 % [+19.6, +23.2] |
| x-y, per-channel filters | DP ≤ 6 | 1.407 | 3.76 M | 16,715 | +40.6 % [+38.4, +42.7] | +22.6 % [+20.7, +24.4] |
| context: x-y, shared filters | 60 layers | 1.161 | 0.83 M | – | +16.0 % [+14.3, +17.5] | – |

¹ On its own data, with the contribution time; MAE, not σ68; not comparable.

All median biases are small: momentum within ±0.4 %, angle within ±0.05 mrad.

**Where the segmentation improved** (test; MAE_w60 / shower energy error, by overlap class of the pair):

| model | overlap 0 % | 10 % | 20 % | 30 % | 40 % |
|---|---|---|---|---|---|
| events | 4,096 | 4,066 | 3,692 | 2,772 | 374 |
| old architecture, 60 layers (baseline, 3 seeds) | 0.003 / 0.0 % | 0.041 / 0.9 % | 0.302 / 32.7 % | 0.350 / 62.5 % | 0.410 / 82.5 % |
| old architecture fine-tuned, hw#1 (3 seeds) | 0.003 / 0.0 % | 0.042 / 0.9 % | 0.305 / 59.0 % | 0.352 / 82.0 % | 0.421 / 92.7 % |
| x-y, shared filters, hw#1 | 0.004 / 0.0 % | 0.036 / 0.9 % | 0.188 / 6.8 % | 0.231 / 9.1 % | 0.247 / 8.3 % |
| x-y, shared filters, 60 layers | 0.004 / 0.0 % | 0.034 / 0.9 % | 0.184 / 6.6 % | 0.224 / 8.7 % | 0.237 / 8.2 % |

## What the new networks change, and how usable they are

**Segmentation: the old network's problem was the overlapping showers, and that is where the x-y network gains.**
- Showers that touch little (overlap classes 0 and 10 %) are separated well by every network.
- For strongly overlapping showers (classes 20–40 %), the old network gives a shower's energy with a median error of
  33–83 % even with all 60 layers, and 59–93 % after fine-tuning to 13 channels, because it then hands the merged cells
  to the larger shower (section "The energy split"). The x-y network on 13 channels: 7–9 %.
- Cell by cell the x-y network still gives a fifth to a quarter of the energy of strongly overlapping showers to the
  wrong shower (MAE_w60 0.19–0.25), but these errors largely cancel in a shower's sum.
- Over all events: the wrong-shower energy falls from 16.1 % (old network, 60 layers) to 10.6 % (x-y network, 13
  channels), and the shower energy error on events with a shared tower from 21 % to 4 %, without a bias.

**Momentum: better than the old network, even with 13 channels against 60 layers.** σ68 8.9–9.2 % with 13 channels,
against 10.2 % for the old network with all 60 layers and 11.5–11.7 % for the old network on the same 13 channels.

**Angle: the old network stays better.** The x-y angle network is 16–18 % behind it on the same input
(1.16 against 1.00 mrad on 60 layers; 1.34–1.35 against 1.14–1.15 mrad on 13 channels). It is a first version: one
design, one seed, 12 epochs, no data augmentation; the old angle network has 5.7 times the parameters and geometric
angle channels at voxel level. Why the gap exists was not studied.

**What the readout costs each architecture** (13 channels against its own 60 layers):

| task | old architecture | x-y network (shared filters) |
|---|---|---|
| segmentation, MAE_w60 | +1.1 … +1.4 % (fine-tuned; energy split strongly biased) | +3.2 … +3.9 % (energy split 4.0 → 4.2–4.3 %) |
| momentum, σ68 | +12 … +14 % | +4 … +6 % |
| angle, σ68 | +14 … +15 % | +16 … +17 % |

**Per-channel filters do not help.** With the same training, they are equal to the shared filters in segmentation
(0.1060 against 0.1061 and 0.1068 against 0.1068), equal or slightly worse in momentum, and worse in the angle (+3–4 %).
The shared filters, modulated by the channel's depth and width, are enough here, with 4.3–4.5 times fewer parameters.

**hw#1 and DP ≤ 6 are equivalent for the x-y networks.** Their differences (segmentation 0.0007, momentum 0.16 %, angle
0.009 mrad, in alternating directions) are of the size of the training noise; each model was trained once.

**Speed.** The x-y networks run 3.9–4.2 times (segmentation), 2.6 times (momentum) and 17 times (angle) more
predictions per second than the old networks, with 4.8–6.0 times fewer parameters (shared filters).

**How usable this is now.**
- Before: with a 13-channel readout the old segmentation either lost accuracy (+7 % MAE_w60 frozen) or, fine-tuned,
  gave the merged energy to the larger shower; even with 60 layers its shower energies were unreliable for
  overlapping showers.
- Now: a 13-channel readout with the x-y network separates two overlapping proton showers better than the old network
  with the full 60-layer depth, and gives their energies to about 4 % (median) where they share towers. The momentum of
  a single shower is also better than before; for the angle the old network remains the choice.

**Limits.**
- One training seed per x-y model. The x-y network trained on mixed readouts spread over 0.109–0.117 MAE_w60 (60
  layers) between three seeds on val_opt; the dedicated networks were not repeated. This is far below the gain over the old network,
  but larger than the hw#1/DP ≤ 6 and the filter-type differences.
- Proton–proton pairs only (mixed species, phase III, not yet), no readout threshold or noise, simulation only.
- Momentum and angle with perfect segmentation: the chain segmentation → momentum is not measured yet.
- The x-y momentum and angle networks are evaluated in bf16, as they were trained. Evaluated in fp32 their medians
  move (momentum −0.5 … −2 %, angle +0.06 … +0.31 mrad) while σ68 changes by at most 0.08 percentage points or
  0.017 mrad: their output depends on the arithmetic precision. The fp32 results are kept in
  `arch_xyreg*_cont4_test_fp32`. The segmentation networks do not show this (MAE_w60 changes by 0.00002).

**Files.**
- Code: `lib/readout/xyclsz.py` (`XYClsZNet`, `XYClsZReg`, the shared trunk `encode`, `ChannelGroups`,
  `per_channel_from_shared`); `lib/scripts/arch_pairs.py` (segmentation), `lib/scripts/arch_single.py` (momentum and
  angle), `lib/scripts/readout13_speed.py`, `lib/scripts/readout13_final_table.py`.
- Results in `lib/readout/results/readout13/pp_k0.2/`: `final_table.md` and `.csv`, `speed.csv`; per model
  `arch_xyclsz*_cont4_final_test/` (segmentation) and `arch_xyreg*_cont4_test/` (momentum, angle).
- Checkpoints: `lib/cache/arch/pp_k0.2/` (`*_cont4.pt`, with the training history in the `.json` next to them).
- All checkpoints of this round (retrained, readout-aware, fine-tuned and x-y networks), the per-event results and
  the pair sets are in the release `v2_2026_12` (`checkpoints_proton_*.zip`, `results_readout13_proton.zip`,
  `pairs_k0.2.zip`). Unpack them into `lib/` and check the weights with `cd lib && sha256sum -c checkpoints_v2.sha256`.

---

# Phase I on the balanced pairs (2026-12-01/02): the readout measured with the retrained old models

This part follows issue #3, phase I as written, on new data and with the retrained old models. The earlier steps
below used my own networks on the old 0–20 GeV/c combined files and single seeds. Their numbers are not comparable
with this part, and this part supersedes them.

## Summary (what the measurements show; the physics conclusions are the team's)

Val_opt unless stated otherwise; the single locked test at the end (2026-12-02) agrees with the measured points below.

1. **Metric.** The issue's channel-level MAE_w is not partition-invariant: it falls when channels are merged even
   without any new information. The main metric here is MAE_w60, with the per-cell truth.
2. **The old model, frozen (the issue's pipeline).**
   - 13 channels cost +0.012 … +0.024 MAE_w60.
   - The issue's control check (section 4, point 6) passes within the tolerance fixed in advance (0.01 MAE_w; near
     uniform +0.0059 [+0.0047, +0.0072]), but the difference is not zero: the loss is there even for showers more
     than 1 m apart.
   - The model has never seen channel plateaus.
3. **The old model, fine-tuned per partition** (1 epoch; the 60 layers the same way).
   - The control check passes, and 13 channels cost +0.0016 … +0.0026 MAE_w60 (1–1.6 %).
   - This gain has a price the MAE_w60 does not show: the fine-tuned network hands merged cells to the larger shower.
     On events with shared towers the smaller shower loses a median 39–47 % of its energy (frozen 0.5–0.7 %, 60 layers
     3–4 %); the readout-aware model 52–55 %; the new architecture has no such bias (test section, "The energy split").
   - The momentum estimator's σ68 grows from 10.5 % to 11.5 … 12.0 % (DP ≤ 6 the best).
   - The angle estimator's σ68 grows from 1.00 to 1.13 … 1.30 mrad (2-layer first channels the best, near uniform the
     worst).
4. **The choice of the partition matters little:** the reasonable 13-channel partitions lie within 0.001–0.0015 of each
   other for every model.
   - The robust choice is **DP ≤ 6 (3 3 3 3 3 4 5 6 6 6 6 6 6)**:
     - largest regret 0.0004 over five model runs and 35 partitions (0.0008 with the fine-tuned old model, on 7);
     - the best in all three frozen seeds;
     - the best 13-channel partition for the momentum estimator.
   - The issue's ±1 refinement (frozen model, 3 seeds, a move only when its paired interval excludes 0) moved DP ≤ 6
     in three steps to **P*_I = 3 4 2 3 3 4 6 5 6 6 5 7 6**: 0.17213 instead of 0.17255, −0.0004.
   - Averaged over three seeds of the new architecture, DP ≤ 6 is also its best 13-channel partition (+0.0003 against
     its 60 layers).
5. **The oracle.**
   - Its own optimum (a 23-layer last channel) is behind in every run.
   - Relaxing the limit on the widest channel lowers η, but no model gets better.
   - The issue's "front coarse" 2/3/8 ordering is the worst hardware ordering for all models but one.
6. **Phase II.**
   - A (≤ 10 layers per channel): its price is **zero** in the issue's sense (section 5.2), because P*_I (widest channel
     7 layers) and DP ≤ 6 already satisfy it. The oracle's own optimum under A, 3 2 2 2 2 2 3 3 4 7 10 10 10, is
     +0.0012 MAE_w60 behind P*_I frozen.
   - B (2/3/8): after the swap refinement, the best ordering is hw best #3 = 3 2 2 2 3 2 3 3 8 8 8 8 8; no swap improves it
     significantly. Against P*_I it costs +0.0012 MAE_w60 frozen.
7. **The new architecture at the detector's resolution** (the issue's option C, step 4).
   - xyclsz3 reaches MAE_w60 0.105–0.109 at 60 layers (old model 0.161) and halves the energy error.
   - It uses the depth, so 13 channels cost it more: about +0.0045 (4.5 %).

## Data

- **Pairs:** the balanced proton pairs `pp_k0.2` (`lib/pairgen`).
  - 100,000 pairs: 70,000 train, 15,000 val_opt, 15,000 test.
  - Every 1-GeV/c momentum cell from 0 to 80 GeV/c has the same number of pairs, and the cell-Jaccard overlap classes 0–40 % share each cell.
  - No shower is in two splits.
- **Shared cells:** a cell hit by both showers is one cell with E_A + E_B, as a readout sees it. The truth is the energy-weighted A share.

## Models (step 2)

- **Which:** the lib's nine old models (segmentation, polar angle θ, momentum; each in absolute, trans and local coordinates), with the old architectures, input transformations and training settings, retrained on these pairs (`lib/scripts/retrain_old_models.py`).
  - Segmentation in absolute coordinates, the model of the readout study, has seeds 0, 1 and 2. Test selection score 0.1885 / 0.1878 / 0.1884.
  - The momentum and angle models in absolute coordinates have seed 0. On the test pairs (30,000 showers, separate
    rows), the momentum MAE is 3.90 GeV/c (R² 0.897, median |error| 1.83 GeV/c) and the θ MAE 1.11 mrad (median 0.63 mrad).
  - The six trans/local models have seed 0.
  - Test results of all nine (`lib/cache/retrained/pp_k0.2/*/test/metrics.json`; segmentation: energy-weighted voxel MAE;
    angle: θ MAE, median in brackets; momentum: MAE and R²):

    | model | absolute | trans | local |
    |---|---|---|---|
    | segmentation | 0.0990 / 0.0975 / 0.0986 (seeds 0/1/2) | 0.1171 | 0.1498 |
    | polar angle θ | 1.11 mrad (0.63) | 20.6 mrad (8.4) | 2.43 mrad (0.99) |
    | momentum | 3.90 GeV/c, R² 0.897 | 3.42 GeV/c, R² 0.914 | 3.33 GeV/c, R² 0.918 |
  - The original models of 2026-09-24 (`lib/README.md`) reported, in absolute coordinates: segmentation 0.126, θ
    1.96 mrad, momentum 1.18 GeV/c with R² 0.879. These cannot be compared one to one:
    - they were measured on the older combined proton events, 0–20 GeV/c, with another overlap mix;
    - the angle and momentum models used the contribution time;
    - the segmentation number is hit-level, not voxel-level;
    - the momentum MAE in GeV/c grows with the momentum range (0–80 GeV/c here); R² is the closer comparison.
    - The original proton checkpoints are not in this folder, so they could not be re-evaluated on these pairs.
- **No contribution time:**
  - the angle model's time channel and the energy model's time hit feature are off (`USE_TIME_CHANNEL`, `USE_TIME_FEATURE`);
  - segmentation never used it.
- **Trans/local segmentation:** these frames place every hit in the frame of the particle that made it, so they use the truth labels as input. They are retrained, but not used for the readout study.

## Readout (the issue's pipeline, `lib/pairgen/readout.py`)

1. Per tower and channel, the linear energies of the channel's layers are summed (A and B kept apart for the truth).
   - A zero-suppression threshold would act on the sum only; none is applied here.
   - There is no per-layer calibration: all 60 layers have the same sampling structure.
2. Uniform Broadcast: every layer of the channel gets E_chan / w_c.
3. Then the model's own transformations run unchanged: standardised coordinates, 32³ voxels, energy scaling.

The frozen segmentation model predicts per voxel. A channel cell's prediction is the mean over its broadcast hits.

## Metrics (issue section 3.1, `lib/scripts/readout13_frozen.py`)

Per event, in the better of the two A/B orientations (the networks label the showers arbitrarily):
- MAE_w = Σ E_chan |f̂_A − f_A| / E_tot;
- the reconstructed shower energy Ê_A = Σ f̂_A E_chan relative to E_A: median |Ê_A / E_A − 1| and the mean bias;
- the decisiveness ⟨|2 f̂_A − 1|⟩.

They are reported by momentum and shower distance D, with paired bootstrap intervals. The control sample is the
events without a tower shared by A and B, where no partition can mix anything.

**MAE_w60, the main metric.** The issue's MAE_w compares the channel prediction with the channel truth. But the
channel truth changes with the partition: a wide channel averages A and B, so a model predicting that average is
counted as right.
- MAE_w therefore rewards coarsening even when no information is added. Averaging the frozen model's 60-layer
  predictions over the channels of the oracle optimum lowers MAE_w from 0.1610 to 0.1566, while MAE_w60 stays at
  0.1610 (`lib/scripts/readout13_metric_check.py`, seed 0, val_opt).
- MAE_w60 gives every original cell (tower × layer) of a channel the channel's prediction and compares it with that
  cell's own truth: Σ E_cell |f̂_chan − f_cell| / E_tot. The truth is the same for every partition, and the mixing a
  channel causes counts as error.
- MAE_w is still reported in the tables.

## Protocols: what "the model with the readout" means

The same partitions are measured in five ways, to separate the information the readout loses from what the model
was trained on:

| protocol | model | what it shows |
|---|---|---|
| frozen | the old 60-layer segmentation model, readout → Uniform Broadcast → its own transforms (the issue's pipeline) | the issue's question as written; includes the model never having seen channel plateaus |
| profile broadcast | as frozen, with the channel energy spread by the train-mean depth profile | whether the broadcast choice changes the ranking |
| fine-tuned (ft) | the old model, 1 epoch on 20k train pairs read out with that one partition, LR 1e-4; the 60 layers fine-tuned the same way as the control | the cost of the partition once the model has seen it |
| readout-aware | the old architecture retrained from scratch on readouts of mixed partitions (60 layers, Dirichlet 13-channel, 2/3/8 orderings, shortlist ± 1 layer) | one model for all partitions; it ranked the 35 start partitions of the search |
| new architecture | step 4 (below), trained on the same mix | whether a stronger model ranks the partitions the same way |

## The old model, frozen (the issue's pipeline): three seeds (`lib/scripts/readout13_seeds.py`)

The retrained `segmentation_absolute` with seeds 0, 1 and 2, val_opt (15,000 pairs), Uniform Broadcast. Δ is
the difference to the 60-layer reference, seed by seed on the same events, averaged over the seeds. The issue's control
is D > 1000 mm (4,750 events). The full table is in `results/readout13/pp_k0.2/frozen_val_seeds/summary.md`.

| partition | widths | MAE_w60, seeds 0 / 1 / 2 | Δ vs 60 layers [95 %] | Δ on the control D > 1000 mm | best in seeds |
|---|---|---|---|---|---|
| 60 layers (reference) | 60 × 1 | 0.1610 / 0.1597 / 0.1612 | – | – | – |
| DP, widest channel ≤ 6 | 3 3 3 3 3 4 5 6 6 6 6 6 6 | 0.1725 / 0.1726 / 0.1726 | +0.0119 [+0.0114, +0.0125] | +0.0037 [+0.0030, +0.0044] | 3/3 |
| DP, widest channel ≤ 8 | 3 3 2 2 2 3 3 4 6 8 8 8 8 | 0.1731 / 0.1731 / 0.1732 | +0.0125 [+0.0119, +0.0130] | +0.0043 [+0.0036, +0.0050] | 0/3 |
| hw best #1 (2/3/8) | 3 2 2 2 2 3 3 3 8 8 8 8 8 | 0.1735 / 0.1735 / 0.1731 | +0.0127 [+0.0121, +0.0133] | +0.0048 [+0.0040, +0.0056] | 0/3 |
| near uniform | 5 4 5 4 5 5 4 5 5 4 5 4 5 | 0.1731 / 0.1735 / 0.1740 | +0.0129 [+0.0123, +0.0135] | +0.0043 [+0.0036, +0.0051] | 0/3 |
| equal energy quantiles | 3 3 1 2 2 2 2 3 3 4 5 9 21 | 0.1731 / 0.1745 / 0.1732 | +0.0129 [+0.0123, +0.0135] | +0.0056 [+0.0048, +0.0064] | 0/3 |
| DP, widest channel ≤ 10 (oracle optimum under A) | 3 2 2 2 2 2 3 3 4 7 10 10 10 | 0.1735 / 0.1740 / 0.1737 | +0.0131 [+0.0125, +0.0137] | +0.0052 [+0.0045, +0.0060] | 0/3 |
| hw front fine (issue) | 2 2 2 2 3 3 3 3 8 8 8 8 8 | 0.1741 / 0.1738 / 0.1736 | +0.0132 [+0.0126, +0.0138] | +0.0053 [+0.0045, +0.0061] | 0/3 |
| DP optimum (oracle) | 3 2 2 2 2 2 2 2 3 4 5 8 23 | 0.1737 / 0.1754 / 0.1741 | +0.0138 [+0.0131, +0.0144] | +0.0069 [+0.0061, +0.0078] | 0/3 |
| hw front coarse (issue) | 8 8 8 8 8 3 3 3 3 2 2 2 2 | 0.1815 / 0.1822 / 0.1812 | +0.0210 [+0.0203, +0.0218] | +0.0098 [+0.0088, +0.0109] | 0/3 |
| DP l_var=0 l_shape=4 | 1 1 1 1 1 2 2 2 2 3 4 7 33 | 0.1839 / 0.1882 / 0.1811 | +0.0237 [+0.0229, +0.0246] | +0.0190 [+0.0177, +0.0202] | 0/3 |

- **The control check of the issue passes only by its tolerance.** With the tolerance fixed in advance (0.01 MAE_w,
  0.02 median |Ê_A/E_A − 1|), near uniform is within it: +0.0059 [+0.0047, +0.0072] on the val_opt events without a
  shared tower (seed 0, `results/readout13/pp_k0.2/checks.json`). But the difference is not zero: on events whose
  showers are more than 1 m apart every partition still loses +0.004 to +0.019 MAE_w60. The frozen model has never
  seen channel plateaus, so a large part of its loss is not the information the partition removes.
- **The ranking is stable over the seeds.** DP ≤ 6 is the best 13-channel partition in all three seeds.
- **The broadcast does not matter.** With the channel energy spread by the train-mean depth profile instead of
  uniformly (seed 0, 9 partitions), the per-event MAE_w60 moves by 0.001 on average. The means change by at most 0.0001
  (0.001 for the 33-layer back channel), and the order is the same (Spearman 0.98).

**Why the partitions differ so little for this model.** Averaging the frozen model's own 60-layer predictions over the
channels of a partition, with no new run, changes MAE_w60 by at most 0.00004 for all 26 shortlisted 13-channel
partitions, and by 0.0009 even for one channel of all 60 layers. Over the same averaging, MAE_w falls by 0.0044–0.0095
(`metric_check.md`, seed 0). The model's predictions hardly change with the depth
inside a tower, so it uses little longitudinal information. The truth does depend on the depth: the oracle mixed share
is 0.026 with 60 layers and 0.072 with one channel.

## The old model, fine-tuned per partition: three seeds

Each partition got the same short fine-tuning: 1 epoch on 20,000 train pairs read out with it, LR 1e-4, the checkpoint
chosen on 3,000 other train pairs. The 60 layers were fine-tuned the same way as the control. Table:
`results/readout13/pp_k0.2/ft_val_seeds/summary.md`.

| partition | MAE_w60, seeds 0 / 1 / 2 | Δ vs 60 layers (fine-tuned) [95 %] | Δ on the control D > 1000 mm |
|---|---|---|---|
| 60 layers (reference, fine-tuned) | 0.1608 / 0.1593 / 0.1610 | – | – |
| equal energy quantiles | 0.1621 / 0.1610 / 0.1627 | +0.0016 [+0.0010, +0.0021] | −0.0000 [−0.0004, +0.0003] |
| DP, widest channel ≤ 10 | 0.1618 / 0.1613 / 0.1628 | +0.0016 [+0.0011, +0.0022] | −0.0002 [−0.0006, +0.0002] |
| hw best #1 (2/3/8) | 0.1626 / 0.1612 / 0.1630 | +0.0019 [+0.0014, +0.0025] | +0.0001 [−0.0002, +0.0005] |
| hw front fine (issue) | 0.1627 / 0.1628 / 0.1624 | +0.0023 [+0.0017, +0.0029] | +0.0000 [−0.0004, +0.0004] |
| DP, widest channel ≤ 6 | 0.1628 / 0.1624 / 0.1628 | +0.0023 [+0.0018, +0.0029] | +0.0001 [−0.0003, +0.0005] |
| near uniform | 0.1626 / 0.1622 / 0.1632 | +0.0023 [+0.0017, +0.0030] | −0.0003 [−0.0006, +0.0001] |
| DP optimum (oracle) | 0.1642 / 0.1623 / 0.1623 | +0.0026 [+0.0020, +0.0032] | +0.0001 [−0.0003, +0.0005] |

- **The issue's control check passes.** On the control sample every Δ is zero within its interval: after the
  fine-tuning, the loss comes from the events where the partition really mixes A and B.
- **Cost of 13 channels for this model:** +0.0016 to +0.0026 MAE_w60 (1–1.6 % of the 60-layer value).
- **No partition wins in all seeds.** The best per seed is quantiles, DP ≤ 10 and the DP optimum in turn. The
  differences inside this group (≤ 0.001) are of the size of the seed spread.

## The widest channel (always 13 channels): `lib/scripts/readout13_width_table.py`

The oracle optimum with every channel at most W layers wide, for W = 5 … 20 and without a limit. W = 10 is the
limit of the issue's phase II A. Val_opt, seed 0, Δ to the W ≤ 6 partition of the same model:

| widest channel ≤ W | widths, front to back | η (oracle) | frozen old model | Δ | xyclsz2 | Δ | xyclsz3 | Δ |
|---|---|---|---|---|---|---|---|---|
| 5 | 5 3 3 4 5 5 5 5 5 5 5 5 5 | 0.279 | 0.1732 | +0.0006 | 0.1401 | +0.0006 | 0.1107 | +0.0010 |
| 6 | 3 3 3 3 3 4 5 6 6 6 6 6 6 | 0.245 | 0.1725 | – | 0.1395 | – | 0.1097 | – |
| 7 | 3 3 2 2 3 3 4 5 7 7 7 7 7 | 0.229 | 0.1734 | +0.0009 | 0.1401 | +0.0006 | 0.1099 | +0.0001 |
| 8 | 3 3 2 2 2 3 3 4 6 8 8 8 8 | 0.219 | 0.1731 | +0.0005 | 0.1402 | +0.0007 | 0.1098 | +0.0001 |
| 9 | 3 2 2 2 2 3 3 4 5 7 9 9 9 | 0.213 | 0.1730 | +0.0005 | 0.1404 | +0.0009 | 0.1095 | −0.0003 |
| 10 (the limit of phase II A) | 3 2 2 2 2 2 3 3 4 7 10 10 10 | 0.208 | 0.1735 | +0.0010 | 0.1408 | +0.0013 | 0.1098 | +0.0001 |
| 12 | 3 2 2 2 2 2 3 3 4 5 8 12 12 | 0.202 | 0.1732 | +0.0006 | 0.1409 | +0.0014 | 0.1097 | −0.0000 |
| 15 | 3 2 2 2 2 2 2 3 3 4 7 13 15 | 0.197 | 0.1737 | +0.0012 | 0.1409 | +0.0015 | 0.1098 | +0.0001 |
| 20 | 3 2 2 2 2 2 2 3 3 4 6 9 20 | 0.193 | 0.1732 | +0.0006 | 0.1409 | +0.0014 | 0.1098 | +0.0001 |
| no limit (DP optimum) | 3 2 2 2 2 2 2 2 3 4 5 8 23 | 0.192 | 0.1737 | +0.0012 | 0.1413 | +0.0018 | 0.1100 | +0.0003 |

- The oracle's η falls monotonically as the limit is relaxed, but no model gets better without a limit.
- For the frozen old model and xyclsz2 the no-limit optimum is significantly worse than W ≤ 6. For xyclsz3 every limit
  from 6 to 20 gives the same result within ±0.0003; only W ≤ 5, which forces a 5-layer first channel, is worse.
- Intervals (paired bootstrap 95 %): `results/readout13/pp_k0.2/width_table.md`.

## The issue's control sample and the loss split by the mixing (issue section 3.3)

**The control sample.**
- The issue takes D > 1000 mm as the ΔO = 0 sample and asks to check that these events have O1 = 0, i.e. that A and B
  share no tower.
- They do not all: 4,748 of the 20,632 train events with D > 1000 mm (23 %) share a tower (val 1,037 of 4,750, test
  1,092 of 4,799).
- The exact ΔO = 0 sample for every partition is the events with no shared tower (O1 = 0): 22.9 % of train, 25 % of
  val_opt and test. Both samples are reported; the tables call the latter "control".

**The oracle on the overlapping events.**
- Conditioned on O1 > 0 (77.1 % of the train pairs): O60 = 0.0337 and O1 = 0.0934 instead of 0.0260 and 0.0720.
- Every O is multiplied by the same factor 1.297, so η does not change.

**The loss split by the mixing** (`lib/scripts/readout13_decompose.py`, MAE_w60, seeds 0–2, val_opt).
- 28 % of the events have ΔO = 0 for a typical shortlisted partition.
- **Frozen model:** the loss is already there at ΔO = 0 (+0.006 … +0.022), and its correlation with ΔO is negative
  (−0.09 … −0.16).
- **Fine-tuned model:** the loss at ΔO = 0 is zero within ±0.0005, and the correlation with ΔO is positive
  (+0.04 … +0.07).
- **Not monotone in ΔO, unlike the issue's expectation.** For DP ≤ 6 fine-tuned, by ΔO bin [0, 1e-12) / (0, 0.002) /
  [0.002, 0.005) / [0.005, 0.01) / [0.01, 0.02) / ≥ 0.02 the loss is
  −0.0002 / −0.0003 / +0.009 / +0.014 / +0.002 / +0.003.
  It peaks at small mixing and is low where the mixing is largest. There the showers overlap so much that the
  60-layer model's own error is already 0.35–0.41 (overlap classes 30–40).

**By momentum and distance** (`lib/scripts/readout13_bins.py`; fine-tuned old model, 3 seeds; tables in
`ft_val_seeds/bins.md` and `frozen_val_seeds/bins.md`).

| events | DP ≤ 6 | DP ≤ 10 | hw best #1 | near uniform | DP optimum |
|---|---|---|---|---|---|
| larger momentum 0–20 GeV/c (974) | −0.0010 | −0.0007 | −0.0006 | −0.0012 | −0.0005 |
| larger momentum 20–40 GeV/c (2,807) | −0.0012 | −0.0011 | −0.0008 | −0.0010 | −0.0004 |
| larger momentum 40–80 GeV/c (11,219) | +0.0035 | +0.0025 | +0.0028 | +0.0035 | +0.0036 |
| D < 100 mm (4,075) | −0.0030 | −0.0031 | −0.0031 | −0.0030 | −0.0031 |
| D 100–300 mm (3,225) | +0.0116 | +0.0090 | +0.0099 | +0.0120 | +0.0118 |
| D 300–1000 mm (2,950) | +0.0031 | +0.0030 | +0.0031 | +0.0034 | +0.0045 |
| D > 1000 mm (4,750) | +0.0001 | −0.0002 | +0.0001 | −0.0003 | +0.0001 |

- The table gives the MAE_w60 difference to the fine-tuned 60 layers.
- The cost sits in the pairs with a shower above 40 GeV/c and at shower distances of 100–300 mm.
- For nearly coincident showers (D < 100 mm), MAE_w60 is slightly lower after the readout. Their energy split gets worse
  at the same time: the median abs(Ê_A/E_A − 1) goes from 0.53 to 0.71–0.76.

## Which partition is near the best for every model (`lib/scripts/readout13_consensus.py`)

For each run (model and protocol), the regret of a partition is its MAE_w60 minus that of the run's best partition,
paired over the val_opt events. The runs:
- the frozen old model (3 seeds);
- the readout-aware old model;
- xyclsz v1;
- xyclsz2 and xyclsz3 (the caches of their evolutionary searches, which hold every start partition).

35 partitions were evaluated by all of them; they are matched by their widths. The table is sorted by the largest
regret over the runs (minimax), first rows:

| partition | widths | frozen (3 seeds) | aware | v1 | v2 | v3 | largest regret | runs where it ties the best |
|---|---|---|---|---|---|---|---|---|
| DP, widest channel ≤ 6 | 3 3 3 3 3 4 5 6 6 6 6 6 6 | 0 | +0.0004 | 0 | 0 | +0.0003 | **+0.0004** | 4/5 |
| DP, widest channel ≤ 8 | 3 3 2 2 2 3 3 4 6 8 8 8 8 | +0.0006 | +0.0003 | +0.0006 | +0.0007 | +0.0004 | +0.0007 | 0/5 |
| DP, widest channel ≤ 7 | 3 3 2 2 3 3 4 5 7 7 7 7 7 | +0.0009 | +0.0003 | +0.0002 | +0.0006 | +0.0005 | +0.0009 | 1/5 |
| DP, widest channel ≤ 9 | 3 2 2 2 2 3 3 4 5 7 9 9 9 | +0.0004 | +0.0006 | +0.0006 | +0.0009 | +0.0001 | +0.0009 | 2/5 |
| best 2/3/8 orderings (hw #1 … #10, Pareto, front fine) | e.g. 3 2 2 2 2 3 3 3 8 8 8 8 8 | +0.0008 … +0.0015 | +0.0003 … +0.0006 | +0.0001 … +0.0010 | +0.0009 … +0.0013 | +0.0001 … +0.0007 | +0.0012 … +0.0015 | 0–2/5 |
| DP, widest channel ≤ 10 (oracle optimum under A) | 3 2 2 2 2 2 3 3 4 7 10 10 10 | +0.0012 | +0.0003 | +0.0007 | +0.0013 | +0.0004 | +0.0013 | 0/5 |

Full table: `results/readout13/pp_k0.2/consensus_frozen3_aware_v1_v2_v3_bywidths.md`. On the 7 partitions that were
also fine-tuned, adding the fine-tuned old model (3 seeds) as a sixth run: DP ≤ 6 has the largest regret 0.0008 (from
the fine-tuned run), DP ≤ 10 and the best 2/3/8 ordering 0.0013, the oracle optimum 0.0019
(`consensus_frozen3_ft3_v1_v2_v3.md`).

- **The differences between reasonable partitions are small for every model:** ≤ 0.001–0.0015 MAE_w60, against
  0.0016–0.0026 for the whole 60 → 13 cost of the fine-tuned old model.
- **The 2/3/8 constraint costs about 0.001 MAE_w60** against the best free partition.
- **The robust losers are the same for all but one model:**
  - the issue's "front coarse" ordering (8 8 8 8 8 3 3 3 3 2 2 2 2): +0.008 … +0.010; the readout-aware old model is
    the exception;
  - partitions with a very long back channel (28–33 layers): +0.002 … +0.012;
  - for xyclsz3, a coarse front: near uniform +0.002, W ≤ 5 +0.001.
- **The readout-aware old model is nearly indifferent:** all 35 partitions lie within 0.001.

## The momentum and angle models under the readout (the Teams critique)

The retrained `energy_absolute` and `angle_absolute`, seed 0, see each shower's own readout: its channel sums, Uniform
Broadcast, then their own transformations. This assumes a perfect segmentation and isolates what the readout does to the
estimators.

| partition | momentum σ68 (relative), frozen | median, frozen | momentum σ68, fine-tuned | median, fine-tuned |
|---|---|---|---|---|
| 60 layers (reference) | 0.104 | +0.002 | 0.105 | +0.006 |
| DP, widest channel ≤ 6 | 0.803 | +0.509 | **0.115** | +0.004 |
| near uniform | 0.803 | +0.495 | 0.115 | −0.000 |
| DP, widest channel ≤ 10 | 1.086 | +0.631 | 0.117 | +0.004 |
| hw best #1 (2/3/8) | 0.959 | +0.576 | 0.117 | +0.005 |
| DP optimum (oracle) | 1.273 | +0.686 | 0.120 | −0.003 |
| hw front fine (issue) | 0.938 | +0.570 | 0.116 | −0.002 |

- **Frozen, the momentum model breaks down on a readout:** the median is +50 … +81 % (front coarse +64 %, DP with a
  33-layer back channel +81 %). It never saw broadcast hits; this
  is the out-of-distribution effect of the segmentation model, much stronger.
- **After the same short fine-tuning as the segmentation model** (1 epoch, 20,000 train pairs, the 60 layers as the
  control), the bias is gone and σ68 grows from 10.5 % to 11.5 … 12.0 %.
- **DP ≤ 6 is again the best 13-channel partition, and the oracle optimum the worst.** The oracle optimum's last channel
  is 23 layers.
- **The polar-angle model** (θ error, mrad):

| partition | σ68, frozen | median, frozen | σ68, fine-tuned | median, fine-tuned |
|---|---|---|---|---|
| 60 layers (reference) | 1.006 | +0.011 | 1.003 | +0.010 |
| DP, widest channel ≤ 6 | 1.353 | +0.567 | 1.154 | +0.048 |
| hw front fine (issue) | – | – | 1.128 | +0.049 |
| DP optimum (oracle) | – | – | 1.129 | +0.037 |
| DP, widest channel ≤ 10 | – | – | 1.131 | +0.041 |
| hw best #1 (2/3/8) | – | – | 1.143 | +0.032 |
| near uniform | – | – | 1.296 | +0.047 |

  - Frozen, the angle gets a bias of +0.57 mrad.
  - Fine-tuned, σ68 grows from 1.00 to 1.13 … 1.30 mrad.
  - Here the partitions whose first channels are 2 layers wide do best, and near uniform (5-layer front channels) is
    clearly the worst. For the angle, the first layers matter; for the momentum, DP ≤ 6 is the best.
  - The frozen angle model was evaluated only for these two partitions: the lib's 8× test-time augmentation made each
    evaluation take 23 minutes, and it has since been switched off in the evaluator.

## Oracle and shortlist (train pairs, `lib/scripts/readout13_oracle.py`)

- O60 = 0.0260 and O1 = 0.0720 (the mixed energy share with 60 layers and with one channel).
- 22.9 % of the train events have no tower shared by A and B. These are the control sample.
- The issue's two further additive costs are computed per interval (definitions in the script):
  - W_var-f: the energy-weighted spread of the A share inside a channel;
  - W_shape: how far the uniform broadcast is from the true depth profile.
- The optima of O + l_var W_var-f + l_shape W_shape (DP over a grid of weights) are all on the Pareto front: 9 partitions. With the three analytic baselines of the issue they form the shortlist:

| partition | widths, front to back | η | W_var-f | W_shape |
|---|---|---|---|---|
| DP l_var=0 l_shape=0 | 3 2 2 2 2 2 2 2 3 4 5 8 23 | 0.192 | 0.00634 | 0.00435 |
| DP l_var=0 l_shape=0.1 | 2 2 2 2 2 2 2 2 3 4 5 8 24 | 0.193 | 0.00635 | 0.00400 |
| DP l_var=0 l_shape=0.5 | 1 2 2 2 2 2 2 2 3 3 5 8 26 | 0.198 | 0.00655 | 0.00380 |
| DP l_var=0.25 l_shape=1 | 1 1 2 2 2 2 2 2 3 3 5 8 27 | 0.205 | 0.00675 | 0.00362 |
| DP l_var=0 l_shape=1 | 1 1 1 2 2 2 2 2 3 3 5 8 28 | 0.212 | 0.00699 | 0.00350 |
| DP l_var=0 l_shape=2 | 1 1 1 1 2 2 2 2 3 3 5 8 29 | 0.220 | 0.00723 | 0.00341 |
| DP l_var=0.5 l_shape=4 | 1 1 1 1 1 2 2 2 3 3 5 8 30 | 0.228 | 0.00750 | 0.00335 |
| DP l_var=0.1 l_shape=4 | 1 1 1 1 1 2 2 2 3 3 4 7 32 | 0.229 | 0.00754 | 0.00335 |
| DP l_var=0 l_shape=4 | 1 1 1 1 1 2 2 2 2 3 4 7 33 | 0.233 | 0.00765 | 0.00333 |
| near uniform | 5 4 5 4 5 5 4 5 5 4 5 4 5 | 0.305 | 0.01000 | 0.00677 |
| front-dense geometric (ratio 1.25) | 1 1 1 2 2 3 3 4 5 7 8 10 13 | 0.234 | 0.00770 | 0.00392 |
| equal energy quantiles | 3 3 1 2 2 2 2 3 3 4 5 9 21 | 0.198 | 0.00655 | 0.00455 |

**The optimum depends on the event mix** (`lib/scripts/readout13_oracle_groups.py`). Per overlap class and per larger
momentum of the pair, each group with its own O60 and O1:

| group | events | optimum, widths | η of the optimum | η of the overall optimum | no shared tower |
|---|---|---|---|---|---|
| all | 70000 | 3 2 2 2 2 2 2 2 3 4 5 8 23 | 0.192 | 0.192 | 0.229 |
| class 0 % | 17544 | 5 2 4 3 3 4 2 4 5 6 8 6 8 | 0.019 | 0.046 | 0.914 |
| class 10 % | 17563 | 3 4 3 3 3 3 3 4 4 5 5 7 13 | 0.110 | 0.136 | 0.000 |
| class 20 % | 17086 | 2 3 2 2 2 2 3 3 3 4 5 8 21 | 0.187 | 0.190 | 0.000 |
| class 30 % | 13648 | 3 2 2 2 2 2 2 2 3 3 4 7 26 | 0.192 | 0.194 | 0.000 |
| class 40 % | 4159 | 2 2 2 1 1 1 2 2 2 2 3 5 35 | 0.187 | 0.203 | 0.000 |
| larger p 0-20 GeV/c | 4544 | 1 1 1 1 1 1 1 2 2 2 3 5 39 | 0.132 | 0.188 | 0.279 |
| larger p 20-40 GeV/c | 13169 | 2 2 2 2 2 2 2 2 2 3 4 7 28 | 0.170 | 0.175 | 0.250 |
| larger p 40-80.01 GeV/c | 52287 | 3 2 2 2 2 2 2 3 3 4 5 8 22 | 0.196 | 0.197 | 0.220 |

- Low momenta (showers are short) want a fine front and a long back channel (39 layers); high momenta want a shorter back channel (22).
- Two thirds of the balanced pairs have the larger momentum above 40 GeV/c, so the overall optimum follows that group.

## Step 4: a new architecture at the detector's own resolution (`lib/readout/xyclsz.py`, `lib/scripts/arch_pairs.py`)

The user's idea: x–y convolutions per layer (slice), one CLS token per slice, then a model along z. No data-derived
normalisation or standardisation:
- the inputs are in physical units: cell energy and energy per layer in MeV, the channel's mean depth and width in
  layers / 60, the tower position in m;
- the network sees the readout directly: one token per occupied tower × channel cell, at the detector's resolution
  (no voxel grid, no broadcast).

**Training and data:**
- GPU-resident showers and pairs (`lib/readout/showers.PairStore`, no DataLoader), the same balanced train pairs as
  the old models;
- an energy-weighted binary cross-entropy that does not depend on which shower is called A;
- 8 epochs, one-cycle LR 3e-4;
- every batch is read out with a partition drawn from the same mix as the readout-aware old model.

**Evaluation:** the same val_opt events and metrics as the old models (MAE_w60, MAE_w, Ê_A). The event information is
derived from the shower store and checked against the old model's evaluation: the same pairs, overlap classes and
control flags, with D within 1e-6 mm.

**Versions:**
1. **xyclsz (v1):**
   - three 3×3 x–y convolution blocks on the tower lattice among the cells of the same channel, with weights
     modulated by the channel's depth and width;
   - attention pooling of every slice into one CLS token, plus the slice's energy, energy-weighted centre and spread;
   - a 4-layer transformer over the CLS tokens of an event (along z);
   - the slice context back to its cells, depth attention per tower, one more x–y step, and a per-cell head.
   - 1.06 M parameters.
   - The cells had no absolute position, so a cell could not tell which of two separate showers it belongs to.
2. **xyclsz2:** v1 plus the tower position (x, y in m) as input, and at the return step each cell's offset from the
   energy centre of its slice and of the whole event.
3. **xyclsz3:** v2 with the per-cell head replaced by two slots per event (slot attention): two learned starting slots
   compete for the cells over three rounds (weights log(1 + E/MeV)), and a cell's A share is its final attention to
   slot A against slot B. The aim is to assign a whole shower together.

**Results (val_opt, seed 0, 8 epochs each, ~1–1.5 h on the shared GPU).** MAE_w60 at 60 layers and on readouts,
next to the retrained old model:

| model | parameters | MAE_w60, 60 layers | MAE_w60, 13-channel readouts | median abs(Ê_A/E_A − 1), 60 layers |
|---|---|---|---|---|
| old FractionResUNet3D (frozen, seed 0) | 5.66 M | 0.1610 | 0.1725 … 0.1839 | 0.0456 |
| xyclsz v1 | 1.06 M | 0.1612 | 0.1555 … 0.1595 | 0.0702 |
| xyclsz2 | 1.06 M | 0.1427 | 0.1395 … 0.1428 (front coarse 0.1452) | 0.0452 |
| xyclsz3 | 1.17 M | **0.1092** | 0.1094 … 0.1116 (front coarse 0.1184) | **0.0228** |

By overlap class, at 60 layers (old model / xyclsz3):

| class | events | MAE_w60 | median abs(Ê_A/E_A − 1) |
|---|---|---|---|
| 0 % | 4,074 | 0.0025 / 0.0051 | 0.0001 / 0.0006 |
| 10 % | 4,076 | 0.0419 / 0.0394 | 0.0091 / 0.0108 |
| 20 % | 3,676 | 0.3017 / 0.1916 | 0.3133 / 0.0755 |
| 30 % | 2,783 | 0.3472 / 0.2362 | 0.6054 / 0.0951 |
| 40 % | 391 | 0.4076 / 0.2440 | 0.8252 / 0.0770 |

- **v1:** at 60 layers it was no better than the old model (0.1612), and its 60-layer value was above its readout
  values, so it did not use the full input.
- **v2:** the cell positions helped (0.1427), but it was still behind the old model on pairs that share no or few cells
  (classes 0/10: 0.019/0.079).
- **v3:** the two slots fixed classes 0/10 and improved every overlapping class.
- **The readout's cost with v3:** for v3, 60 layers is the best input. A 13-channel readout costs it +0.0002 … +0.002,
  except the issue's front-coarse ordering (+0.009).

**Energy split in overlapping pairs** (classes 20/30/40, 60 layers), median Ê_A/E_A − 1 when A is the larger / the
smaller shower:
- the old model: +0.10/−0.34, +0.30/−0.69, +0.51/−0.86 (the larger shower takes energy from the smaller);
- xyclsz3: −0.03/+0.06, −0.03/+0.05, −0.05/+0.10.

The decisiveness ⟨|2f̂ − 1|⟩ against the truth (0.95/0.88/0.78):
- the old model: 0.71/0.80/0.88;
- xyclsz3: 0.71/0.59/0.45. Where the showers overlap strongly, xyclsz3 splits cells more evenly than the truth.

**The readout's cost for a dedicated model.** xyclsz3 trained on one partition only, 8 epochs each, val_opt, seed 0:

| trained on | evaluated on | MAE_w60 | median abs(Ê_A/E_A − 1) |
|---|---|---|---|
| 60 layers only | 60 layers | **0.1052** | 0.0201 |
| DP ≤ 6 only | DP ≤ 6 | 0.1101 | 0.0212 |
| mixed partitions | DP ≤ 6 | 0.1097 | 0.0211 |
| hw best #1 only | hw best #1 | 0.1096 | 0.0213 |
| DP ≤ 6 only, per-channel x–y filters (xyclsz4) | DP ≤ 6 | 0.1259 | 0.0308 |

- For this model, 13 channels cost about +0.0045 … +0.005 MAE_w60 (4–5 %) against the dedicated 60-layer model. The old
  model, fine-tuned, pays +0.0023 (1.4 %); it uses less of the depth to begin with.
- A model trained on mixed partitions is as good on DP ≤ 6 as one trained on DP ≤ 6 alone (0.1097 vs 0.1101). On
  60 layers the dedicated model is better (0.1052 vs 0.1092).
- With a dedicated model, the 2/3/8 ordering hw best #1 is as good as DP ≤ 6: 0.1096 vs 0.1101, one training seed
  each.
- Own x–y filters for every channel (xyclsz4, 5.1 M parameters, the user's variant) did worse than the shared filters
  modulated by the channel's depth and width: 0.1259 vs 0.1101, with the same 8 epochs. Its training loss also stayed
  higher. With this budget the sharing helps.

**How much the models use depth** (diagnostic only, not candidates). Reading out fewer channels, xyclsz v1:
- MAE_w60: 0.244 with 1 channel, 0.219 with 2, 0.198 with 3, 0.171 with 6, 0.157 with 13;
- the floor (a perfect channel prediction): 0.068, 0.062, 0.054, 0.040, 0.026.

For the old frozen model, averaging its own 60-layer predictions over one channel of all 60 layers changes MAE_w60 by
only 0.0009 (see above). The new architecture uses the longitudinal information; the old one hardly does.

## The locked test (`lib/scripts/readout13_test.sh`, run once on 2026-12-02)

The final list was fixed before the test, from val_opt alone:
- P*_I, the issue's ±1 result;
- DP ≤ 6, the cross-model choice;
- DP ≤ 10, the oracle's optimum under phase II A (P*_I itself satisfies A);
- hw best #3 (phase II B) and hw best #1;
- the issue's baselines: near uniform, front fine, front coarse;
- the oracle optimum, equal energy quantiles and front-dense geometric.

Each was evaluated once on the 15,000 test pairs, with every model of the study; the new architectures in fp32.

**The old model, frozen, 3 seeds** (`frozen_test_final_seeds/summary.md`):

| partition | MAE_w60, seeds 0 / 1 / 2 | Δ vs 60 layers [95 %] | Δ on the control D > 1000 mm |
|---|---|---|---|
| 60 layers (reference) | 0.1614 / 0.1600 / 0.1622 | – | – |
| **P*_I = 3 4 2 3 3 4 6 5 6 6 5 7 6** | 0.1726 / 0.1723 / 0.1726 | +0.0113 [+0.0107, +0.0118] | +0.0035 |
| DP ≤ 6 | 0.1727 / 0.1725 / 0.1731 | +0.0115 [+0.0110, +0.0121] | +0.0034 |
| equal energy quantiles | 0.1726 / 0.1736 / 0.1732 | +0.0119 | +0.0046 |
| hw best #3 (P*_2/3/8) | 0.1738 / 0.1731 / 0.1733 | +0.0121 | +0.0041 |
| hw best #1 | 0.1738 / 0.1733 / 0.1734 | +0.0123 | +0.0044 |
| DP ≤ 10 (oracle optimum under A) | 0.1736 / 0.1735 / 0.1739 | +0.0124 | +0.0046 |
| near uniform | 0.1735 / 0.1735 / 0.1745 | +0.0126 | +0.0037 |
| hw front fine (issue) | 0.1740 / 0.1736 / 0.1739 | +0.0126 | +0.0047 |
| DP optimum (oracle) | 0.1733 / 0.1748 / 0.1738 | +0.0127 | +0.0058 |
| front-dense geometric | 0.1752 / 0.1756 / 0.1754 | +0.0142 | +0.0054 |
| hw front coarse (issue) | 0.1807 / 0.1822 / 0.1815 | +0.0203 | +0.0088 |

**The old model, fine-tuned, 3 seeds** (`ft_test_final_seeds/summary.md`):
- Δ vs the fine-tuned 60 layers (0.1606): DP ≤ 10 +0.0018, quantiles +0.0019, hw best #1 +0.0023, front fine +0.0026,
  near uniform +0.0026, DP ≤ 6 +0.0028, the oracle optimum +0.0031.
- On the control every Δ is 0 within ±0.0005.

**The energy split** (checked 2026-12-02; test, the 11,244 events with shared towers; median signed Ê/E − 1 of the shower
with the smaller and the larger momentum; the statistic per seed, then the mean over the seeds; for the old frozen and
fine-tuned models val agrees within 0.01):

| model | partition | smaller shower | larger shower | decisiveness | median abs rel E_A |
|---|---|---|---|---|---|
| old, frozen (3 seeds) | 60 layers / hw best #1 / DP ≤ 6 | −0.040 / −0.005 / −0.006 | +0.013 / +0.002 / +0.003 | 0.84 / 0.78 / 0.78 | 0.214 / 0.196 / 0.200 |
| old, fine-tuned (3 seeds) | 60 layers / hw best #1 / DP ≤ 6 | −0.034 / −0.392 / −0.465 | +0.011 / +0.065 / +0.073 | 0.84 / 0.92 / 0.92 | 0.208 / 0.368 / 0.381 |
| old, readout-aware (seed 0) | 60 layers / hw best #1 / DP ≤ 6 | −0.087 / −0.517 / −0.552 | +0.027 / +0.089 / +0.094 | 0.85 / 0.92 / 0.92 | 0.280 / 0.408 / 0.411 |
| xyclsz3, mixed readouts (3 seeds)¹ | 60 layers / hw best #1 / DP ≤ 6 | +0.010 / +0.013 / +0.013 | −0.004 / −0.006 / −0.006 | 0.75 | 0.050 / 0.049 / 0.049 |
| xyclsz3, dedicated (seed 0)¹ | 60 layers / hw best #1 / DP ≤ 6 | +0.007 / +0.008 / +0.010 | −0.003 / −0.003 / −0.004 | 0.77 / 0.76 / 0.76 | 0.042 / 0.045 / 0.045 |

¹ From E_A alone, on the events where A is the smaller (larger) shower; A and B are labelled at random.

- Trained on 13-channel input, the old network hands the merged cells to the larger shower: its MAE_w60 falls, but the
  smaller shower loses a large part of its energy. The fine-tuned MAE_w60 costs above do not show this.
- The old network frozen on 13 channels, and the new architecture on any readout, have no such bias.
- A probable cause, not tested: the old loss consists mostly of energy- and overlap-weighted absolute errors. For voxels
  that the merged input cannot tell apart, an absolute error is smallest at the median share, i.e. all to one shower.
  The new network's energy-weighted cross-entropy is smallest at the mean share.

**The hardware price** (issue section 5.4; frozen, 3 seeds, test; `frozen_test_final_s0/hwprice.md`):

| level | widths | η | MAE_w | MAE_w60 | price MAE_w60 vs P*_I [95 %] | median abs rel E_A | price [95 %] |
|---|---|---|---|---|---|---|---|
| 60 layers | 60 × 1 | 0 | 0.1612 | 0.1612 | −0.0113 [−0.0118, −0.0107] | 0.0457 | −0.0128 |
| P*_I | 3 4 2 3 3 4 6 5 6 6 5 7 6 | 0.251 | 0.1666 | 0.1725 | – | 0.0585 | – |
| oracle optimum under A (P*_≤10 = P*_I, price 0) | 3 2 2 2 2 2 3 3 4 7 10 10 10 | 0.208 | 0.1684 | 0.1737 | +0.0012 [+0.0009, +0.0015] | 0.0633 | +0.0048 [+0.0021, +0.0078] |
| P*_2/3/8 (B) | 3 2 2 2 3 2 3 3 8 8 8 8 8 | 0.225 | 0.1677 | 0.1734 | +0.0009 [+0.0006, +0.0011] | 0.0610 | +0.0025 [−0.0004, +0.0055] |
| uniform 13 | 5 4 5 4 5 5 4 5 5 4 5 4 5 | 0.305 | 0.1670 | 0.1738 | +0.0013 [+0.0011, +0.0016] | 0.0625 | +0.0040 [+0.0011, +0.0070] |

**Across all models on test** (`consensus_frozen3_aware_v2_v3s0_v3s1_v3s2_test.md`; 11 partitions; frozen old 3 seeds,
readout-aware, xyclsz2, xyclsz3 × 3 seeds): **DP ≤ 6 has the smallest largest regret, 0.0003, and ties the best in 5 of
the 6 runs.**
- P*_I 0.0006; the best 2/3/8 orderings 0.0012; DP ≤ 10 0.0013; front fine 0.0013; quantiles 0.0014;
  the oracle optimum 0.0017; near uniform 0.0022; front-dense 0.0029; front coarse 0.0090.
- With the fine-tuned old model as a seventh run (7 partitions): DP ≤ 6 0.0009, tied in 6 of 7.

**The new architecture on test** (fp32):
- xyclsz3 on mixed readouts, 3 seeds: 60 layers 0.1139; DP ≤ 6 0.1139; front-dense 0.1139; P*_I 0.1142; hw best #3/#1
  0.1146; near uniform 0.1154; front coarse 0.1218.
- Dedicated models: 60 layers only 0.1053; DP ≤ 6 only 0.1100; hw best #1 only 0.1093; xyclsz4 (per-channel filters) 0.1266.
- xyclsz2: 0.1423. The old frozen model at 60 layers: 0.1612.

**The momentum and angle models on test** (fine-tuned, seed 0):
- Momentum σ68: 60 layers 0.104; DP ≤ 6 0.115; front fine 0.115; near uniform 0.116; hw best #1 0.117; DP ≤ 10 0.117;
  the oracle optimum 0.120.
- Angle σ68: 60 layers 1.00 mrad; front fine 1.12; the oracle optimum 1.13; DP ≤ 10 1.14; hw best #1 1.14; DP ≤ 6 1.15;
  near uniform 1.28.
- Frozen, on test the momentum median is again +50 % (P*_I +0.515, DP ≤ 6 +0.511), and the angle median +0.4 … +0.95 mrad.

The test agrees with val_opt:
- the same partitions lead and the same ones lose;
- the differences overlap within their intervals. For example DP ≤ 6 frozen is +0.0119 [+0.0114, +0.0125] on val
  and +0.0115 [+0.0110, +0.0121] on test; the 2/3/8 price is +0.0012 [+0.0009, +0.0014] and
  +0.0009 [+0.0006, +0.0011].

## Limitations

- **Data:** proton–proton pairs only, from the 20 % shower store (about 5,000 showers per 1-GeV/c bin), overlap classes
  0–40 %. Mixed species (e–p, π–p) are the issue's phase 3 (their pair sets are generated: `lib/pairgen`).
- **Seeds:** the old segmentation model has 3 seeds. The momentum and angle models have one seed each. xyclsz3 on
  mixed readouts has 3 seeds (60 layers 0.1095–0.1177 on test, a large spread). The dedicated xyclsz3/xyclsz4 models
  have one seed each.
- **The ±1 refinement:** the DP ≤ 8 start was stopped after two accepted steps (0.17259, behind P*_I 0.17213) to fix the
  list before the test; DP ≤ 9 was not run.
- **The fine-tuning protocol:** 1 epoch at LR 1e-4. A different budget could order the top group differently; its spread
  over seeds is of the same size as the differences inside the group.
- **No physics conclusion is drawn here.** The tables give what each model measured on the stated data.

## Files (all run from the repository root)

| what | script | results under `lib/readout/results/readout13/pp_k0.2/` |
|---|---|---|
| frozen / profile / fine-tuned evaluation | `lib/scripts/readout13_frozen.py`, `readout13_finetune.py` (`--task segmentation/energy/angle`) | `frozen_val*`, `frozen_test_final*` |
| seeds, pairwise, consensus, width table | `readout13_seeds.py`, `readout13_pairwise.py`, `readout13_consensus.py`, `readout13_width_table.py` | `*_seeds/summary.md`, `consensus_*.md`, `width_table.md` |
| issue ±1 / swap refinement | `readout13_search.py` | `search_issue_pm1*/`, `search_issue_swap/` (`path.csv`) |
| evolutionary search | `readout13_evolve.py` | `evolve_*/final.csv`, `lineage.csv` |
| ΔO decomposition, momentum / distance bins | `readout13_decompose.py`, `readout13_bins.py` | `*_seeds/decomposition_mae_w60.md`, `bins.md` |
| hardware price | `readout13_hwprice.py` | `frozen_val_pstar_val/hwprice.md`, `frozen_test_final_s0/hwprice.md` |
| new architecture | `lib/readout/xyclsz.py`, `lib/scripts/arch_pairs.py`, `arch_compare.py` | `arch_*_val/`, `arch_*_final_test/` |
| retraining of the old models | `retrain_old_models.py` (`--readout-aug`, `--test-only`) | `lib/cache/retrained/` (not versioned) |
| locked test | `readout13_test.sh` | `*test_final*`, `*final_test*` |
| pair capacity count | `lib/pairgen/balanced_pairs.cu --count-only` | `lib/cache/pairgen_out/pp_k0.2_count/` |

The per-event files (`per_event.npz`) and the checkpoints stay local; the summaries (`.md`, `.csv`) are versioned.

---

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
