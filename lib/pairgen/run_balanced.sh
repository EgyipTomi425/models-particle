#!/bin/sh
# Balanced pair sets of particle issue #3 (from the repository root): export the shower stores, generate the p-p and
# p-pi pairs, write the reports. KEEP is the share of the balanced files kept by readout_single_cells.py.
set -e
KEEP=${KEEP:-0.2}
PY=/home/user/.venv/bin/python
BIN=lib/cache/pairgen_build/balanced_pairs
cmake --build lib/cache/pairgen_build
for p in proton pion; do
    [ -f lib/cache/pairgen_store/${p}_k$KEEP/key.npy ] || $PY lib/scripts/pairs_export_store.py --particle $p --keep $KEEP
done
P=lib/cache/pairgen_store/proton_k$KEEP
PI=lib/cache/pairgen_store/pion_k$KEEP
$BIN --store-a $P --store-b $P --out lib/cache/pairgen_out/pp_k$KEEP --pairs 100000 > lib/cache/pairgen_out_pp_k$KEEP.log
$BIN --store-a $P --store-b $PI --out lib/cache/pairgen_out/ppi_k$KEEP --pairs 100000 > lib/cache/pairgen_out_ppi_k$KEEP.log
for s in pp ppi; do
    $PY lib/scripts/pairs_report.py --out lib/cache/pairgen_out/${s}_k$KEEP > /dev/null
    cp lib/cache/pairgen_out_${s}_k$KEEP.log lib/cache/pairgen_out/${s}_k$KEEP/generator.log
done
echo "balanced pairs done"
