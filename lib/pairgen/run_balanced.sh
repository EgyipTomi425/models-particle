#!/bin/sh
# Balanced pair sets of particle issue #3 (from the repository root): export the shower stores, generate the pair sets
# of every species combination, write the reports. KEEP is the share of the balanced files kept by
# readout_single_cells.py; SETS lists the combinations (store names joined by ':').
set -e
KEEP=${KEEP:-0.2}
SETS=${SETS:-"proton:proton proton:pion proton:electron pion:pion pion:electron electron:electron"}
PY=/home/user/.venv/bin/python
BIN=lib/cache/pairgen_build/balanced_pairs
short() { case $1 in proton) echo p;; pion) echo pi;; electron) echo e;; *) echo $1;; esac; }
cmake --build lib/cache/pairgen_build
for s in $SETS; do
    for p in ${s%%:*} ${s##*:}; do
        [ -f lib/cache/pairgen_store/${p}_k$KEEP/key.npy ] || $PY lib/scripts/pairs_export_store.py --particle $p --keep $KEEP
    done
done
for s in $SETS; do
    a=${s%%:*}; b=${s##*:}
    name=$(short $a)$(short $b)_k$KEEP
    out=lib/cache/pairgen_out/$name
    $BIN --store-a lib/cache/pairgen_store/${a}_k$KEEP --store-b lib/cache/pairgen_store/${b}_k$KEEP --out $out --pairs 100000 \
        > lib/cache/pairgen_$name.log
    cp lib/cache/pairgen_$name.log $out/generator.log
    $PY lib/scripts/pairs_report.py --out $out > /dev/null
done
echo "balanced pairs done"
