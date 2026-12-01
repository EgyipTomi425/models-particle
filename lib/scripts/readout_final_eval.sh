#!/bin/sh
# Particle issue #3: the final evaluations, run once after all trainings (from the repository root).
# val_opt summaries of all specialist checkpoints, then the locked test splits, each evaluated exactly once.
set -x
PY=/home/user/.venv/bin/python
X1="learned ST from uniform=1,2,1,13,14,8,3,3,2,4,3,4,2"
X2="search best=1,1,2,2,1,3,2,3,5,9,13,8,10"
X3="pairs optimum 0-80=4,3,2,2,2,2,3,3,3,4,5,8,19"
for split in val test; do
    $PY lib/scripts/readout_compare.py --split $split --extra "$X1" "$X2" "$X3"
    $PY lib/scripts/readout_compare.py --split $split --threshold-mip 0.25
    $PY lib/scripts/readout_compare.py --split $split --dataset combined_20k_v3_coords_pion
done
# momentum of single showers on the test showers (checkpoints only, nothing is trained)
for s in 0 1; do
    $PY lib/scripts/readout_energy.py --particle proton --partitions every dp B uniform epic7 --max-widths 8 10 12 15 --pairs-optima \
        --extra "$X1" "$X2" --seed $s --eval-split test
    $PY lib/scripts/readout_energy.py --particle pion --partitions every dp B uniform epic7 --max-widths 8 15 --pairs-optima --seed $s \
        --eval-split test
done
# 0-80 GeV/c pairs on the test pairs
$PY lib/scripts/readout_models_pairs.py --test --seeds 2 --partitions every dp34 pairs_opt w15 uniform \
    --extra "combined-set optimum widths <= 12=1,1,2,2,2,2,2,3,3,6,12,12,12" "combined-set optimum widths <= 8=2,2,2,2,2,2,3,5,8,8,8,8,8"
$PY lib/scripts/readout_summary.py
$PY lib/scripts/readout_report_tables.py > /dev/null
echo "final evaluation done"
