#!/bin/sh
# Particle issue #3: the single locked evaluation of the final partitions on the test split (run from the repository
# root, once, after every selection on val_opt is finished). Independent evaluations run in parallel, in two waves, so
# that the GPU memory stays below the limit.
#
# Usage: sh lib/scripts/readout13_test.sh FINAL_SPEC_FILE FT_LIST_FILE
#   FINAL_SPEC_FILE: one line "LABEL=w1,...,w13;LABEL=...;..." of 13-channel partitions (the 60-layer reference is added
#                    by the evaluators themselves);
#   FT_LIST_FILE:    lines "LABEL|w1,...,w13" of the partitions with fine-tuned checkpoints (cache/retrained/
#                    pp_k0.2_ft_<tag>), "60 layers (reference)|identity" first.
# Outputs: lib/readout/results/readout13/pp_k0.2/frozen_test_final_* and arch_*_final_test; logs in
# lib/cache/readout13_test/. The summaries are made by readout13_seeds.py, arch_compare.py and readout13_consensus.py.
set -u
cd "$(dirname "$0")/../.."
PY=/home/user/.venv/bin/python
SPEC=$(cat "$1")
FT=$2
LOG=lib/cache/readout13_test
mkdir -p "$LOG"
for f in lib/readout/results/readout13/pp_k0.2/*test_final* lib/readout/results/readout13/pp_k0.2/*final_test*; do
    [ -e "$f" ] && { echo "test results already exist ($f): the test split is evaluated once"; exit 1; }
done
W60=$(printf '1,%.0s' $(seq 60) | sed 's/,$//')
tag_of() { echo "$1" | sed 's/[^A-Za-z0-9]\{1,\}/_/g; s/^_//; s/_$//' | tr 'A-Z' 'a-z'; }

# wave 1: the frozen old model, one process per seed; the new architectures (fp32), one after the other
for s in 0 1 2; do
    $PY lib/scripts/readout13_frozen.py --split test --seeds $s --partitions "$SPEC" --tag _final_s$s > "$LOG/frozen_s$s.log" 2>&1 &
done
(
  for name in xyclsz2_seed0 xyclsz3_seed0 xyclsz3_seed1 xyclsz3_seed2; do
      arch=${name%%_*}
      [ -f "lib/cache/arch/pp_k0.2/$name.pt" ] || continue
      $PY lib/scripts/arch_pairs.py --arch "$arch" --eval-only --split test --fp32-eval --name "$name" --out-suffix _final \
          --partitions "60 layers (reference)=$W60;$SPEC" > "$LOG/$name.log" 2>&1 || echo "FAILED $name"
  done
  # models trained on one partition only: name | arch | widths | label=widths
  for spec in "xyclsz3_only_60layers_seed0|xyclsz3|identity|60 layers (reference)=$W60" \
              "xyclsz3_only_dp_w6_seed0|xyclsz3|3,3,3,3,3,4,5,6,6,6,6,6,6|DP widths <= 6=3,3,3,3,3,4,5,6,6,6,6,6,6" \
              "xyclsz3_only_hw_best_1_seed0|xyclsz3|3,2,2,2,2,3,3,3,8,8,8,8,8|hw best #1=3,2,2,2,2,3,3,3,8,8,8,8,8" \
              "xyclsz4_only_dp_w6_seed0|xyclsz4|3,3,3,3,3,4,5,6,6,6,6,6,6|DP widths <= 6=3,3,3,3,3,4,5,6,6,6,6,6,6"; do
      name=$(echo "$spec" | cut -d'|' -f1); arch=$(echo "$spec" | cut -d'|' -f2); w=$(echo "$spec" | cut -d'|' -f3)
      ev=$(echo "$spec" | cut -d'|' -f4)
      [ -f "lib/cache/arch/pp_k0.2/$name.pt" ] || continue
      $PY lib/scripts/arch_pairs.py --arch "$arch" --eval-only --split test --fp32-eval --name "$name" --out-suffix _final \
          --fixed "$w" --partitions "$ev" > "$LOG/$name.log" 2>&1 || echo "FAILED $name"
  done
) &
wait
echo "$(date +%H:%M:%S) wave 1 done"

# wave 2: the readout-aware old model; the fine-tuned old segmentation models (3 seeds); the fine-tuned momentum and
# angle models (seed 0); the frozen momentum and angle models on a few partitions
$PY lib/scripts/readout13_frozen.py --split test --seeds 0 --ckpt-set pp_k0.2_aware --partitions "$SPEC" --tag _final_aware \
    > "$LOG/aware.log" 2>&1 &
(
  while IFS='|' read -r label widths; do
      [ -z "$label" ] && continue
      tag=$(tag_of "$label")
      if [ "$widths" = "identity" ]; then spec="$label=$W60"; else spec="$label=$widths"; fi
      $PY lib/scripts/readout13_frozen.py --split test --seeds 0 1 2 --no-reference --ckpt-set "pp_k0.2_ft_$tag" \
          --partitions "$spec" --tag "_final_ft_$tag" > "$LOG/ft_$tag.log" 2>&1 || echo "FAILED ft $label"
  done < "$FT"
) &
(
  while IFS='|' read -r label widths; do
      [ -z "$label" ] && continue
      tag=$(tag_of "$label")
      if [ "$widths" = "identity" ]; then spec="$label=$W60"; else spec="$label=$widths"; fi
      for task in energy angle; do
          [ -f "lib/cache/retrained/pp_k0.2_ft_$tag/${task}_absolute_seed0/${task}_absolute.pth" ] || continue
          $PY lib/scripts/readout13_frozen.py --split test --seeds 0 --no-reference --models ${task}_absolute --ckpt-set "pp_k0.2_ft_$tag" \
              --partitions "$spec" --tag "_final_${task}ft_$tag" > "$LOG/${task}ft_$tag.log" 2>&1 || echo "FAILED $task ft $label"
      done
  done < "$FT"
  $PY lib/scripts/readout13_frozen.py --split test --seeds 0 --models energy_absolute angle_absolute \
      --partitions "$(echo "$SPEC" | tr ';' '\n' | grep -E '^(P\*_I|DP widths <= 6|hw best #3|near uniform)' | paste -sd';')" \
      --tag _final_angle_energy > "$LOG/angle_energy.log" 2>&1 || echo "FAILED angle/energy frozen"
) &
wait
echo "$(date +%H:%M:%S) wave 2 done"
