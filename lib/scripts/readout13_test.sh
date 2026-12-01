#!/bin/sh
# Particle issue #3: the single locked evaluation of the final partitions on the test split (run from the repository
# root, once, after every selection on val_opt is finished).
#
# Usage: sh lib/scripts/readout13_test.sh FINAL_SPEC_FILE [FT_LIST_FILE]
#   FINAL_SPEC_FILE: one line "LABEL=w1,...,w13;LABEL=...;..." of 13-channel partitions (the 60-layer reference is added
#                    by the evaluators themselves);
#   FT_LIST_FILE:    lines "LABEL|w1,...,w13" of the partitions that have fine-tuned checkpoints (cache/retrained/
#                    pp_k0.2_ft_<tag>), evaluated with their own checkpoints; "60 layers (reference)|identity" first.
# Every evaluation writes its own folder lib/readout/results/readout13/pp_k0.2/*_test*; the summaries are made by
# readout13_seeds.py, arch_compare.py and readout13_consensus.py on those folders.
set -u
cd "$(dirname "$0")/../.."
PY=/home/user/.venv/bin/python
SPEC=$(cat "$1")
LOG=lib/cache/readout13_test
mkdir -p "$LOG"
for f in lib/readout/results/readout13/pp_k0.2/*test_final* lib/readout/results/readout13/pp_k0.2/*final_test*; do
    [ -e "$f" ] && { echo "test results already exist ($f): the test split is evaluated once"; exit 1; }
done
echo "$(date +%H:%M:%S) old model, frozen, seeds 0 1 2"
$PY lib/scripts/readout13_frozen.py --split test --seeds 0 1 2 --partitions "$SPEC" --tag _final > "$LOG/frozen.log" 2>&1 || echo "FAILED frozen"
echo "$(date +%H:%M:%S) readout-aware old model"
$PY lib/scripts/readout13_frozen.py --split test --seeds 0 --ckpt-set pp_k0.2_aware --partitions "$SPEC" --tag _final_aware > "$LOG/aware.log" 2>&1 || echo "FAILED aware"
if [ $# -ge 2 ]; then
    W60=$(printf '1,%.0s' $(seq 60) | sed 's/,$//')
    while IFS='|' read -r label widths; do
        [ -z "$label" ] && continue
        tag=$(echo "$label" | sed 's/[^A-Za-z0-9]\{1,\}/_/g; s/^_//; s/_$//' | tr 'A-Z' 'a-z')
        if [ "$widths" = "identity" ]; then spec="$label=$W60"; else spec="$label=$widths"; fi
        echo "$(date +%H:%M:%S) fine-tuned old model: $label"
        $PY lib/scripts/readout13_frozen.py --split test --seeds 0 1 2 --no-reference --ckpt-set "pp_k0.2_ft_$tag" --partitions "$spec" \
            --tag "_final_ft_$tag" > "$LOG/ft_$tag.log" 2>&1 || echo "FAILED ft $label"
    done < "$2"
fi
for name in xyclsz2_seed0 xyclsz3_seed0; do
    arch=${name%%_*}
    [ -f "lib/cache/arch/pp_k0.2/$name.pt" ] || continue
    echo "$(date +%H:%M:%S) new architecture $name (fp32)"
    $PY lib/scripts/arch_pairs.py --arch "$arch" --eval-only --split test --fp32-eval --name "$name" --out-suffix _final \
        --partitions "60 layers (reference)=$(printf '1,%.0s' $(seq 60) | sed 's/,$//');$SPEC" > "$LOG/$name.log" 2>&1 || echo "FAILED $name"
done
W60=$(printf '1,%.0s' $(seq 60) | sed 's/,$//')
for spec in "xyclsz2_only_60layers_seed0|60 layers (reference)=$W60" \
            "xyclsz2_only_dp_w6_seed0|DP widths <= 6=3,3,3,3,3,4,5,6,6,6,6,6,6" \
            "xyclsz2_only_hw_best_1_seed0|hw best #1=3,2,2,2,2,3,3,3,8,8,8,8,8"; do
    name=${spec%%|*}; ev=${spec#*|}
    [ -f "lib/cache/arch/pp_k0.2/$name.pt" ] || continue
    echo "$(date +%H:%M:%S) new architecture trained on one partition: $name (fp32)"
    $PY lib/scripts/arch_pairs.py --arch xyclsz2 --eval-only --split test --fp32-eval --name "$name" --out-suffix _final \
        --partitions "$ev" > "$LOG/$name.log" 2>&1 || echo "FAILED $name"
done
echo "$(date +%H:%M:%S) angle and momentum models (separate readout per shower)"
$PY lib/scripts/readout13_frozen.py --split test --seeds 0 --models angle_absolute energy_absolute --partitions "$SPEC" \
    --tag _final_angle_energy > "$LOG/angle_energy.log" 2>&1 || echo "FAILED angle/energy"
echo "$(date +%H:%M:%S) done"
