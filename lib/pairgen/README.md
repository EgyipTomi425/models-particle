# Balanced A+B pairs on the GPU (`balanced_pairs`)

C++/CUDA generator of the A+B shower pairs for the segmentation networks (particle issue #3). It builds the pairs
from the balanced 0–80 GeV/c single-particle files: 2M events per particle, 25k per 1-GeV/c bin. It extends the
earlier pairing (Robi's `robi/preprocess/create-combined-dataset.ipynb` and its libcudf port in `lib/cpp`) with a
uniform momentum grid. The earlier pairing enumerated every pair of a 100k-event file and ignored the momenta.

## Definitions

- **Showers:**
  - single showers of the balanced files;
  - a deterministic share is kept by `lib/scripts/readout_single_cells.py --keep 0.2` (20 %, about 5,000 per 1-GeV/c bin);
  - `lib/scripts/pairs_export_store.py` exports them as `.npy` arrays (event number, momentum, cell keys).
- **Split:**
  - train / val / test = 70 / 15 / 15 % of the showers, by a splitmix64 hash of the event number (the same split as `lib/scripts/readout_energy.py`);
  - pairs are formed only inside a split, so a shower never appears in two splits;
  - a proton gets the same split in the p–p and the p–π sets.
- **Momentum cells:**
  - 1-GeV/c bins [0,1), [1,2), …, [79,80] of the incoming momentum (`--pmin 1` drops the first bin);
  - p–p: 3,240 unordered cells (bin A ≤ bin B);
  - p–π: 6,400 ordered cells (proton bin × pion bin).
- **Overlap:**
  - J = |cells A ∩ cells B| / |cells A ∪ cells B| over the hit cells (tower × layer, any energy), as in the earlier pairing;
  - class = 0 for J = 0, otherwise ceil(10 J) · 10 % (integer arithmetic);
  - the classes 0, 10, 20, 30 and 40 % are targeted (`--max-class 40`).

## Algorithm

1. **Pass 1 (GPU), exact counts.**
   - For every split, every pair of showers is classified by (bin A, bin B, class); none is sampled.
   - One CUDA block per row shower accumulates the shared-cell counts with a chunk of the column showers in shared memory.
   - The chunk's showers are found through an inverted index: cell → the chunk's showers that hit it.
   - Check: the total equals n(n − 1)/2 (p–p) or n_A · n_B (p–π).
2. **Pass 2 (GPU), candidates.** For every (momentum cell, class), a reproducible random subset of about `--k-store` (256) pairs is kept.
3. **Allocation (host).**
   - Every momentum cell gets the same number of pairs: N_split / number of cells, the remainder spread at random.
   - Inside a cell, the pairs are shared over the classes with class weights. The weights are fitted iteratively so that the class totals of the split become equal.
   - A class that cannot reach an equal share (too few candidates in its cells) gets all of its candidates that fit, and the other classes share the rest equally.
   - Integer numbers: systematic sampling, so the expectation of each number equals the fitted fraction.
4. **Drawing (host).**
   - Scarce (cell, class) groups go first.
   - Each shower is used at most `--reuse` (2) times; the limit is raised by up to 3 if a group cannot be filled otherwise.
   - A momentum cell that is still short is filled from its other classes, from the class furthest below its target. Momentum uniformity comes first.
   - The A/B order of same-species pairs is random.
5. **Checks.**
   - The shared counts of 20k stored candidates are recounted on the CPU (set intersection).
   - `tests/check_counts.py` recomputes, on a subsample, all pairs with a sparse matrix product and compares the whole (bin, bin, class) table and every selected pair.

The run takes seconds on the H200; pass 1 over 2.46 · 10⁹ train pairs (5 % store) takes about 0.1 s.

## Build and run

```sh
cmake -S lib/pairgen -B lib/cache/pairgen_build -G Ninja -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc \
      -DCMAKE_CXX_COMPILER=/opt/gcc-15.2/bin/g++ -DCMAKE_CUDA_HOST_COMPILER=/opt/gcc-15.2/bin/g++
cmake --build lib/cache/pairgen_build
python lib/scripts/pairs_export_store.py --particle proton --keep 0.2
S=lib/cache/pairgen_store/proton_k0.2
lib/cache/pairgen_build/balanced_pairs --store-a $S --store-b $S --out lib/cache/pairgen_out/pp_k0.2 --pairs 100000
python lib/scripts/pairs_report.py --out lib/cache/pairgen_out/pp_k0.2
python lib/pairgen/tests/check_counts.py --store-a lib/cache/pairgen_store/proton_k0.05 --out <out of a --subsample 0.05 run> --subsample 0.05
```

Options:

| option | default | meaning |
|---|---|---|
| `--pairs` | 100000 | pairs in total, 70 / 15 / 15 % to train / val / test |
| `--pmin` | 0 | lowest momentum (GeV/c) |
| `--max-class` | 40 | highest targeted overlap class (%) |
| `--k-store` | 256 | stored candidates per (momentum cell, class) |
| `--reuse` | 2 | uses per shower before the limit is relaxed |
| `--class-weight-max` | 10⁹ | bound of the class-weight ratio (1 = equal shares inside every cell, no flattening of the class totals) |
| `--seed` | 20261201 | seed of all random choices |
| `--subsample` | 1 | share of the showers used (tests) |

## Outputs (`--out`)

- `pairs.csv`:
  - columns: split, pair, store indices and event numbers of A and B, momenta, bins, cell counts, shared cells, J, class;
  - the cells themselves stay in the shower store. The networks assemble each pair on the GPU, with shared cells summed as in the detector.
- `availability.csv`: the exact number of pairs per (split, bin A, bin B, class), all classes 0–100 %.
- `allocation.csv`: per (split, cell, class) the availability, stored candidates, fitted number and selected number.
- `summary.json`: parameters, per-split totals, class targets and weights, reuse histogram.
- `lib/scripts/pairs_report.py` writes `report.md` and figures next to them.
