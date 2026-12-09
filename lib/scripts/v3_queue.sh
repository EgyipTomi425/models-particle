#!/bin/sh
# The v3 training queue (from the repository root): 3 species x 3 tasks x 4 readouts, one after the other (two jobs at
# once fill the GPU's memory and halve both). Every job trains 5 epochs and scores the full val split; a failed job is
# logged and the queue goes on. Logs: lib/cache/v3/logs/<species>_<task>_<readout>.log
cd "$(dirname "$0")/../.."
mkdir -p lib/cache/v3/logs
PY=${PY:-python}
# TASKS: the order of the tasks (default: the single-shower tasks first, segmentation needs the new pair tables)
for task in ${TASKS:-energy angle seg}; do
    for sp in proton pion electron; do
        for ro in 60 hw1 epic7 f7; do
            if [ "$task" = seg ]; then opts="--batch 256 --lr 3e-4"; else opts="--batch 256 --lr 4e-4"; fi
            ck=lib/cache/v3/$sp/${task}_$ro.pt
            if [ -f $ck ]; then echo "$(date +%H:%M) skip $sp $task $ro (done)"; continue; fi
            echo "$(date +%H:%M) start $sp $task $ro"
            $PY lib/scripts/v3_train.py --task $task --species $sp --readout $ro --epochs 5 $opts > lib/cache/v3/logs/${sp}_${task}_$ro.log 2>&1 \
                || echo "$(date +%H:%M) FAILED $sp $task $ro"
            echo "$(date +%H:%M) end $sp $task $ro: $(grep -E '^\[.*\] val:' lib/cache/v3/logs/${sp}_${task}_$ro.log | tail -1 | cut -c13-)"
        done
    done
done
echo "$(date +%H:%M) queue done"
