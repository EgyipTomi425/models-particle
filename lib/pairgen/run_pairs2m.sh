#!/bin/sh
# The 2M A+B pair sets of particle issue #5 for all six species combinations (from the repository root).
#   1. pack_showers.py: the 2M single-particle CSVs as Parquet shower tables (lib/cache/pairs2m/<species>_showers_2m);
#   2. pairs2m_store.py: the generator's inputs from those tables (cells keyed by position; temporary _store_*);
#   3. plan_pairs: the pairs by the issue's rules (temporary _gen);
#   4. pairs2m_tables.py: pair and event tables as Parquet, with the issue's checks;
#   5. after checking checks.json: rm -r lib/cache/pairs2m/_store_* lib/cache/pairs2m/_towers.npy $GEN $GEN.log
# SUB (default 1) uses a share of the showers, e.g. SUB=0.2 PAIRS=400000 for a quick test into OUT=..._test.
set -e
OUT=${OUT:-lib/cache/pairs2m}
SUB=${SUB:-1}
PAIRS=${PAIRS:-2000000}
GEN=${GEN:-$OUT/_gen}
PY=${PY:-python}
[ -d lib/cache/pairgen_build ] || cmake -S lib/pairgen -B lib/cache/pairgen_build -DCMAKE_BUILD_TYPE=Release
cmake --build lib/cache/pairgen_build
for p in proton pion electron; do
    [ -d $OUT/${p}_showers_2m ] || $PY lib/scripts/pack_showers.py --particle $p --out $OUT
done
for p in proton pion electron; do
    [ -f lib/cache/pairs2m/_store_$p/cx.npy ] || $PY lib/scripts/pairs2m_store.py --out lib/cache/pairs2m --species $p
done
S=lib/cache/pairs2m
lib/cache/pairgen_build/plan_pairs --store proton=$S/_store_proton --store pion=$S/_store_pion --store electron=$S/_store_electron \
    --datasets proton:proton,pion:pion,electron:electron,proton:pion,proton:electron,pion:electron \
    --pairs $PAIRS --subsample $SUB --out $GEN > $GEN.log 2>&1
$PY lib/scripts/pairs2m_tables.py --gen $GEN --out $OUT --showers lib/cache/pairs2m
cp $GEN.log $OUT/generator.log
echo "pairs written to $OUT"
