#!/bin/sh
# v3 (2026-12): every step of the readout comparison on the 2M datasets, in order, from the repository root.
# The steps were run as separate chains on a shared GPU; this file records the order and the options.
# Inputs: the 2M single-particle CSVs (proton, pion, electron; 0-80 GeV/c) named in lib/scripts/pack_showers.py.
set -e
PY=${PY:-python}

# 1. Parquet shower tables (ZSTD 9, float32 / energy float64; pack_showers.py) and the 2M pair sets of issue #5
#    (random split per bin): stores, plan_pairs (C++/CUDA), pairs2m_tables.py with its checks
PY=$PY sh lib/pairgen/run_pairs2m.sh

# 2. Training caches of the x-y networks and the random split of the showers (identical to plan_pairs)
for sp in proton pion electron; do $PY lib/scripts/xy2m_data.py --species $sp; done
$PY lib/scripts/xy2m_split.py

# 3. Oracle eta of the four readouts (train pairs)
$PY lib/scripts/v3_oracle.py

# 4. The 36 networks (momentum, angle, then segmentation), 5 epochs each, scored on val at the end
TASKS="energy angle" PY=$PY sh lib/scripts/v3_queue.sh
TASKS=seg PY=$PY sh lib/scripts/v3_queue.sh

# 5. Final scoring on the locked test split (and val), fp32 with deterministic GPU algorithms
for split in test val; do
    for sp in proton pion electron; do
        for task in seg energy angle; do
            for ro in 60 hw1 epic7 f7; do
                $PY lib/scripts/v3_train.py --task $task --species $sp --readout $ro --eval-only --split $split
            done
        done
    done
done

# 6. Shap-CAM layer profiles (regression: 100 k test showers, 32 orders for 60 layers; segmentation: all test pairs)
for sp in proton pion electron; do
    for task in energy angle; do
        for ro in 60 hw1 epic7 f7; do
            $PY lib/scripts/v3_shapcam.py --species $sp --task $task --readout $ro --events 100000 --orders 32 --batch 64
        done
    done
    for ro in 60 hw1 epic7 f7; do $PY lib/scripts/v3_shapcam.py --species $sp --task seg --readout $ro --batch 64; done
done

# 7. Calorimetric references (visible-energy calibration, gradient-boosted trees on the longitudinal profile)
$PY lib/scripts/v3_classic.py --threads 64

# 8. Back of the detector: occupancy, occlusion, merge emulation (validity check), ablation readouts and seed 1
$PY lib/scripts/v3_back.py occupancy
$PY lib/scripts/v3_back.py occlusion --species proton pion --split val
$PY lib/scripts/v3_back.py merge --species proton pion electron --split val
$PY lib/scripts/v3_back.py check_empty
OPTS="--task energy --species proton --epochs 5 --batch 256 --lr 4e-4"
for ro in f20hw hwf40 f40; do
    $PY lib/scripts/v3_back.py train $OPTS --readout $ro
    for split in test val; do $PY lib/scripts/v3_back.py train $OPTS --readout $ro --eval-only --split $split; done
done
$PY lib/scripts/v3_train.py $OPTS --readout 60 --seed 1 --suffix _seed1
for split in test val; do $PY lib/scripts/v3_train.py $OPTS --readout 60 --seed 1 --suffix _seed1 --eval-only --split $split; done

# 9. Speed, tables and figures
$PY lib/scripts/v3_speed.py
for split in test val; do
    $PY lib/scripts/v3_bins.py --split $split
    $PY lib/scripts/v3_reliability.py --split $split
    $PY lib/scripts/v3_back.py ablation --split $split
    $PY lib/scripts/v3_summary.py --split $split
done
$PY lib/scripts/v3_summary.py --split test --lang hu
$PY lib/scripts/v3_seg_classes.py --split test
$PY lib/scripts/v3_seg_usability.py --split test
for sp in proton pion electron; do $PY lib/scripts/v3_seg_examples.py --species $sp; done
$PY lib/scripts/v3_slots.py --species proton --stats 512
$PY lib/scripts/v3_shapcam_3d.py --species proton
$PY lib/scripts/v3_figures.py
$PY lib/scripts/v3_precision.py          # bf16 against fp32 inference of the momentum and angle networks
$PY lib/scripts/v3_precision.py --determinism --species proton --readout hw1   # the final scoring reproduced bit for bit

# 10. Independent checks of every output (and checksums of the checkpoints)
# --orig: the six momentum Shap-CAM profiles from before their rerun with momentum bins (lib/cache/v3/shapcam_orig on the
# server); six of the 193 checks compare the rerun with them, and without --orig these six are left out
$PY lib/scripts/v3_verify.py --splits val test --orig lib/cache/v3/shapcam_orig

# 11. Dashboard tables (particle issue #4, schema version 2 without the contribution times) of the test pairs, readouts
#     60, hw#1 (exact Shap-CAM) and ePIC 7: lib/cache/dashboard_v3/v3_<species>_<readout>/, each checked independently
$PY lib/scripts/v3_dashboard.py sampling --species proton --readout hw1 --limit 1000      # sampled against exact Shap-CAM
for sp in proton pion electron; do
    for ro in epic7 60 hw1; do
        $PY lib/scripts/v3_dashboard.py export --species $sp --readout $ro $([ $ro = hw1 ] && echo --exact)
        $PY lib/scripts/v3_dashboard.py verify --species $sp --readout $ro
        $PY lib/scripts/v3_dashboard.py spotcheck --species $sp --readout $ro --limit 32   # 32 pairs rebuilt from the raw showers
    done
done

# 12. Symbolic distillation of the hw#1 momentum and angle networks (PySR): the comparison values (linear, additive,
#     boosted trees), the reported search and a second one, the summary table; then the protons' other variants and
#     their comparison on val (symbolic_variants_hw1.md)
$PY lib/scripts/v3_symbolic.py --mode baselines --species proton pion electron
OPTS="--loss L1 --maxsize 25 --niterations 200 --populations 30 --samples 20000"
for sp in proton pion electron; do
    $PY lib/scripts/v3_symbolic.py --species $sp $OPTS
    $PY lib/scripts/v3_symbolic.py --species $sp $OPTS --seed 7 --tag _seed7
done
$PY lib/scripts/v3_symbolic.py --mode summary
$PY lib/scripts/v3_symbolic.py --species proton --tag _iterA                                    # squared loss, at most 20 nodes
$PY lib/scripts/v3_symbolic.py --species proton --loss L1 --tag _iterB                          # absolute loss, at most 20 nodes
$PY lib/scripts/v3_symbolic.py --species proton --loss L1 --feature-set plus --tag _iterD       # more features
$PY lib/scripts/v3_symbolic.py --species proton --loss L1 --feature-set front --tasks angle --tag _iterF
$PY lib/scripts/v3_symbolic.py --mode sparse --species proton                                   # sparse library, squared loss
$PY lib/scripts/v3_symbolic.py --mode sparse --species proton --tasks energy --robust --tag _iterE   # ... Huber loss
$PY lib/scripts/v3_symbolic.py --mode variants

# 13. v4 (particle issue #6): the networks on the calibrated energy sum of Robi's calibration-v3 notebook (read only),
#     trees that also know the shower's position, and where the 60-layer networks look in the shower frame
$PY lib/scripts/v3_classic.py --with-position
$PY lib/scripts/v3_calib_overlay.py
for sp in pion proton electron; do $PY lib/scripts/v3_cam_60.py --species $sp; done
$PY lib/scripts/v3_methods_fig.py
$PY lib/scripts/v3_oracle_dp.py --species pion --split test --workers 8      # the exact 13-channel oracle optimum (slide "13 channels out of 60 layers")

# 14. v4: inference speed (issue #6 side question): v3 code vs the inference changes vs torch.compile, the GPU time
#     per step, and the C++ (AOTInductor) and TensorRT versions of the pion momentum network (60 layers)
for sp in pion proton electron; do $PY lib/scripts/v3_speed_opt.py --species $sp; done
$PY lib/scripts/v3_stage_time.py --species pion
$PY lib/scripts/v3_profile.py --species pion           # kernel types, share of the BF16 peak, batch memory
$PY lib/scripts/v3_speed_precision.py --species pion   # per shower: v3 code against compiled, BF16 / FP32 / TF32
for sp in pion proton electron; do $PY lib/scripts/v3_seg_time.py --species $sp; done   # why the segmentation is slower
$PY lib/scripts/v3_profile.py --species pion --task seg   # kernel types of the segmentation network
$PY lib/scripts/v3_profile.py --species pion --task seg --padded   # the same with the depth attention padded (v3 code)
for sp in pion proton electron; do $PY lib/scripts/v3_depth_check.py --species $sp; done   # depth attention: occupied channels vs padded
$PY lib/scripts/v3_speed_fig.py                        # figure: the three ways for all 36 networks
$PY lib/scripts/v3_export_aoti.py --species pion --task energy --readout 60 --max-autotune --test-showers 16384
PY=$PY lib/cpp/v3_infer/build.sh
for bs in 2048 4096 8192; do lib/cpp/v3_infer/v3_infer lib/cache/v3/aoti/pion_energy_60.pt2 lib/cache/v3/aoti/test_pion_60 $bs; done
# TensorRT 10 for Python and the headers of the matching NVIDIA/TensorRT release are needed (see v3_export_trt.py);
# build.sh needs TRT_LIBS (the directory of libnvinfer.so.10) and TRT_INCLUDE (the directory of NvInfer.h)
for prec in fp32 bf16; do $PY lib/scripts/v3_export_trt.py --species pion --readout 60 --precision $prec --dump; done
lib/cpp/v3_trt/build.sh
for prec in fp32 bf16; do lib/cpp/v3_trt/v3_trt lib/cache/v3/trt/pion_energy_60_$prec.engine lib/cache/v3/trt/cpp_pion_energy_60_$prec; done
