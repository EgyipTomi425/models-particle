# Combined dataset builder

This C++20 modules project is intended to rebuild, from a single-particle hit CSV and using libcudf for data-frame
operations, the combined v3 CSV of the original Python data-preparation notebook ("the notebook" below; not included
in this repository).

The executable reads the source hit table with cuDF, deduplicates event/cell
memberships, computes the Jaccard overlap for positive event pairs, samples
zero-overlap pairs, and assembles the two hit streams with the notebook's
coordinate-keyed full outer merge. The CSV operations run through libcudf.
Progress messages include hit/event/pair counts, per-bin selection, elapsed
time, and GPU memory use.

The input must contain `event_number`, `cellID`, the global/local/translated
coordinates, `energy`, `earliest_contribution_time`, and the four incoming
particle fields (`incoming_momentum`, `incoming_momentum_bin`,
`incoming_theta`, `incoming_phi`). Other input columns are ignored. Output
contains 26 columns: the notebook's 24 v3 columns plus `source_event_A` and `source_event_B`.

## Build

Use a C++20 modules-capable compiler and an installed RAPIDS libcudf package:

```sh
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=c++
cmake --build build -j
```

Ninja is required by the current CMake C++ module build.

## Run

```sh
./build/combined_dataset_builder --input /path/to/single-particle-hits.csv
```

When `--output` is omitted, the v3 file is written to the current working
directory as `proton_standalone_N20000_M0_20GeV_reg_2combined_s1_v3.csv`.
The output is first written to a temporary sibling file and renamed after a
successful write.

Options:

- `--output PATH`: output CSV path.
- `--seed N`: random seed (default `42`).
- `--sample-per-bin N`: maximum positive-pair sample from each 10%, 20%, and
  30% overlap bin (default `5000`).
- `--zero-samples N`: target number of sampled 0% pairs (default `5000`; at
  most ten candidate attempts per requested pair, as in the notebook).
- `--max-combined-events N`: optional total cap after the regular bin
  selection. If the selected set is larger, each non-empty overlap bin is
  sampled proportionally (default: unlimited).

All positive pairs in bins 40% through 100% are included. Overlap is the
Jaccard score of unique `cellID` sets, rounded up to the next 10% bin using
integer arithmetic. Zero-overlap candidates are normalized to the same
event-ID order as positive pairs before rejection. A/B hits are joined on the
new event ID, source event IDs, cell ID, and all nine coordinate columns; equal cell IDs with
different coordinates remain separate output rows.
