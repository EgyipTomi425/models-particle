#!/bin/sh
# A small GPU job queue for the night runs of particle issue #3 (run from the repository root).
# Each line of the queue file is "logname|command". A command starts when the GPU has room (memory below LIMIT MiB) and
# fewer than MAXJOBS Python processes whose command line contains PATTERN (default lib/scripts/readout_) run (wrapper shells are not counted); after a start it
# waits, so that the new job's memory shows up before the next decision. The runner's PID is written to <queue>.pid.
# Usage: nohup sh lib/scripts/readout_queue.sh lib/cache/readout_queue.txt > lib/cache/readout_queue.log 2>&1 &
QUEUE=$1
LIMIT=${LIMIT:-124000}
MAXJOBS=${MAXJOBS:-9}
PATTERN=${PATTERN:-lib/scripts/readout_}   # which Python jobs count towards MAXJOBS
echo $$ > "$QUEUE.pid"
n=$(wc -l < "$QUEUE")
i=0
while [ $i -lt "$n" ]; do
    i=$((i + 1))
    line=$(sed -n "${i}p" "$QUEUE")
    [ -z "$line" ] && continue
    name=${line%%|*}
    cmd=${line#*|}
    while :; do
        mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
        jobs=$(ps -eo comm=,args= | awk -v p="$PATTERN" '$1 ~ /^python/ && index($0, p)' | wc -l)
        if [ "$mem" -lt "$LIMIT" ] && [ "$jobs" -lt "$MAXJOBS" ]; then
            break
        fi
        sleep 60
    done
    echo "$(date +%H:%M:%S) start $name (memory $mem MiB, $jobs jobs): $cmd"
    nohup sh -c "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $cmd > lib/cache/$name.log 2>&1; echo \"exit \$?\" >> lib/cache/$name.log" > /dev/null 2>&1 &
    sleep 240
done
echo "$(date +%H:%M:%S) queue done"
