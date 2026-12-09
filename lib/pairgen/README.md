# The 2M pair sets of particle issue #5 (`plan_pairs`, 2026-12-06)

The six pair sets used from v3 on (p–p, π–π, e–e, p–π, p–e, π–e; 2,000,000 pairs each, 0–80 GeV/c) come from
[`plan_pairs.cu`](plan_pairs.cu), which implements the issue's rules; its header lists them with our own choices.
- An event-level split per 1-GeV/c bin, 70 / 15 / 15 %, at random (a fixed hash order); pairs only inside a set.
- The classes in the order 40+, 30, 20, 10, 0: q pairs per momentum combination for 0 / 10 / 20 %, round robin for 30
  and 40+ %, the least-used pairs first, the exact total from class 0.
- The overlap is the cell Jaccard index with cells matched by position (tower, layer), not by cellID: two simulation
  runs encode the same cell with different cellIDs.

Run: `sh lib/pairgen/run_pairs2m.sh`. It packs the CSVs (`lib/scripts/pack_showers.py`) if needed, writes the
generator's inputs, runs `plan_pairs` and writes the Parquet tables with the issue's checks (`lib/scripts/pairs2m_tables.py`):
`lib/cache/pairs2m/pairs_<dataset>/`, `events_<species>/` (the set of every shower), `checks.json` (every check zero),
`generator.log`. Released as `pairs2m_tables.zip` in `v3_2026_12`.

Pairs per overlap class, train / val / test (recounted from the Parquet tables):

| dataset | 0 % | 10 % | 20 % | 30 % | 40+ % |
|---|---|---|---|---|---|
| p–p | 274,944 / 60,768 / 60,768 | 278,640 / 61,560 / 61,560 | 278,640 / 61,560 / 61,560 | 280,000 / 60,000 / 60,000 | 360,015 / 18,783 / 21,202 |
| π–π | 286,745 / 63,759 / 63,759 | 291,600 / 64,800 / 64,800 | 291,600 / 64,800 / 64,800 | 293,221 / 62,833 / 62,833 | 297,071 / 14,063 / 13,316 |
| e–e | 274,944 / 60,768 / 60,768 | 278,640 / 61,560 / 61,560 | 278,640 / 61,560 / 61,560 | 280,000 / 60,000 / 60,000 | 280,000 / 60,000 / 60,000 |
| p–π | 281,280 / 56,160 / 56,160 | 288,000 / 57,600 / 57,600 | 288,000 / 57,600 / 57,600 | 280,000 / 60,000 / 60,000 | 337,627 / 30,640 / 31,733 |
| p–e | 300,163 / 67,520 / 67,520 | 313,600 / 70,400 / 70,400 | 313,600 / 70,400 / 70,400 | 313,600 / 67,200 / 67,200 | 190,821 / 8,183 / 8,993 |
| π–e | 281,280 / 56,160 / 56,160 | 288,000 / 57,600 / 57,600 | 288,000 / 57,600 / 57,600 | 280,000 / 60,000 / 60,000 | 280,000 / 60,000 / 60,000 |

The 40+ class crowds onto few showers; with the random split a 40+ pair is in val or test only when both showers are,
so val and test hold fewer of them, and train takes the rest of the class target.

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
   - Default (`--class-weight-max 1`): inside every cell, the classes that occur there get equal shares. A class with fewer candidates than its share gets all of them, and the other classes share the rest equally. So every class covers every momentum pairing where it exists.
   - Optional (`--class-weight-max` > 1): class weights are fitted iteratively towards equal class totals of the split, with the weight ratio bounded by the value. High classes then crowd out the low classes in the cells where both exist.
   - Integer numbers: systematic sampling, so the expectation of each number equals the fitted fraction.
4. **Drawing (host).**
   - Scarce (cell, class) groups go first.
   - Each shower is used at most `--reuse` (2) times; the limit is raised by up to 3 if a group cannot be filled otherwise.
   - Coverage: a (cell, class) group that would stay empty takes one pair with the limit raised by 8.
   - A momentum cell that is still short is filled from its other classes, from the class furthest below its target. Momentum uniformity comes first.
   - The A/B order of same-species pairs is random.
5. **Checks.**
   - The shared counts of 20k stored candidates are recounted on the CPU (set intersection).
   - `tests/check_counts.py` recomputes, on a subsample, all pairs with a sparse matrix product and compares the whole (bin, bin, class) table and every selected pair.

The run takes seconds on the H200; pass 1 over the 3.9 · 10¹⁰ train pairs of p–p (20 % store) takes about 1 s.

## Build and run

```sh
cmake -S lib/pairgen -B lib/cache/pairgen_build -G Ninja -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc \
      -DCMAKE_CXX_COMPILER=/opt/gcc-15.2/bin/g++ -DCMAKE_CUDA_HOST_COMPILER=/opt/gcc-15.2/bin/g++
cmake --build lib/cache/pairgen_build
python lib/scripts/pairs_export_store.py --particle proton --keep 0.2
S=lib/cache/pairgen_store/proton_k0.2
lib/cache/pairgen_build/balanced_pairs --store-a $S --store-b $S --out lib/cache/pairgen_out/pp_k0.2 --pairs 100000
python lib/scripts/pairs_report.py --out lib/cache/pairgen_out/pp_k0.2
python lib/pairgen/tests/check_counts.py --store-a $S --out <out of a --subsample 0.0125 run> --subsample 0.0125
```

Options:

| option | default | meaning |
|---|---|---|
| `--pairs` | 100000 | pairs in total, 70 / 15 / 15 % to train / val / test |
| `--pmin` | 0 | lowest momentum (GeV/c) |
| `--max-class` | 40 | highest targeted overlap class (%) |
| `--k-store` | 256 | stored candidates per (momentum cell, class) |
| `--reuse` | 2 | uses per shower before the limit is relaxed |
| `--class-weight-max` | 1 | bound of the class-weight ratio: 1 = equal shares inside every cell; a large value = equal class totals |
| `--seed` | 20261201 | seed of all random choices |
| `--subsample` | 1 | share of the showers used (tests) |
| `--count-only` | off | pass 1 only: `availability.csv` plus the distinct showers with a partner per (bin, partner bin, class) in `participation.csv` and per (bin, class) in `participation_any.csv`; no candidates, no pairs |

## Outputs (`--out`)

- `pairs.csv`:
  - columns: split, pair, store indices and event numbers of A and B, momenta, bins, cell counts, shared cells, J, class;
  - the cells themselves stay in the shower store. The networks assemble each pair on the GPU, with shared cells summed as in the detector.
- `availability.csv`: the exact number of pairs per (split, bin A, bin B, class), all classes 0–100 %.
- `allocation.csv`: per (split, cell, class) the availability, stored candidates, fitted number and selected number.
- `summary.json`: parameters, per-split totals, class targets and weights, reuse histogram.
- With `--count-only`: `participation.csv` (split, side, bin, partner bin, class, number of showers of the bin with at least one partner of that class in the partner bin) and `participation_any.csv` (the same over all partner bins). They bound how many pairs of distinct showers a design can have, e.g. one overlap class spread evenly over the momentum cells.
- `lib/scripts/pairs_report.py` writes `report.md` and figures next to them.

## Results (2026-12-01, 20 % of each balanced file; default allocation)

- **Shower stores:**
  - 400,134 protons, 399,884 pions and 400,533 electrons; 4,811–5,165 showers per 1-GeV/c bin.
  - Electrons use the proton tower lattice; every electron hit maps onto it.
- **The parallel reader** of `lib/scripts/readout_single_cells.py`:
  - takes about 7 minutes per file instead of 40, with 64 byte ranges;
  - huge-page advice of numpy is switched off: with it, the sorting step stalled in kernel memory compaction;
  - its 5 % store was bit-identical to the one of the earlier streaming reader, and the 5 % subset of every 20 % store equalled the 5 % store. The 5 % stores were then deleted.
- **Six sets of 100,000 pairs each** (70,000 / 15,000 / 15,000). Every momentum cell is filled:
  - same species: 3,240 cells, 21–22 train pairs each;
  - two species: 6,400 cells, 10–11 each.
- **Coverage:** the classes 0, 10 and 20 % have pairs in every momentum cell where they exist, in all six sets. The 30 and 40 % coverage is in the last column of the table.

Train pairs per overlap class (`results/summary_k0.2.csv`, all splits; val and test have the same shape):

| set | train pairs enumerated | 0 % | 10 % | 20 % | 30 % | 40 % | cells with pairs / cells where the class exists: 30 %; 40 % |
|---|---|---|---|---|---|---|---|
| p–p | 39,133,807,966 | 17,544 | 17,563 | 17,086 | 13,648 | 4,159 | 2892 / 2892; 1442 / 1445 |
| p–π | 78,295,312,568 | 16,803 | 16,758 | 16,758 | 14,321 | 5,360 | 5948 / 5950; 3025 / 3025 |
| p–e | 78,344,551,032 | 17,098 | 17,098 | 17,097 | 15,582 | 3,125 | 6045 / 6050; 2338 / 2551 |
| π–π | 39,161,229,591 | 16,916 | 16,948 | 16,916 | 14,796 | 4,424 | 3122 / 3122; 1732 / 1733 |
| π–e | 78,371,994,756 | 14,760 | 14,760 | 14,759 | 14,759 | 10,962 | 6362 / 6365; 5491 / 5502 |
| e–e | 39,210,500,703 | 14,196 | 14,196 | 14,195 | 13,911 | 13,502 | 3237 / 3238; 3174 / 3175 |

**Where the high classes come from (p–p, train; figures in `results/pp_k0.2/`):**
- The 30 % class occurs mostly when both momenta are above about 10 GeV/c, and the 40 % class mostly when both are above about 45 GeV/c.
- Low and high momentum cannot reach a high J: J ≤ n_small / n_large, and a 1-GeV/c proton has a median of 53 cells against 2,758 at 79 GeV/c.
- In the whole train split, 16,399 pairs of the 40 % class exist, but they share showers. The 4,159 selected ones use 4,759 distinct showers.
- The showers of the 30 and 40 % classes sit at larger polar angles: θ median 0.58–0.59 rad, against 0.45 rad for all showers.
- The old and new productions mixed in the balanced proton file agree at equal momentum (cells, visible energy, overlap rates at 14–20 GeV/c), so the momentum dependence is not a production step.

**The other allocation (`--class-weight-max 10⁹`, equal class totals), p–p train:**
- classes 15,601 / 15,600 / 15,600 / 15,600 / 7,599;
- but the 0 and 10 % classes were missing in 36 of the 3,240 cells, because the 40 % class took almost all pairs of the high-momentum cells.

**For comparison, the old combined proton set** (20,325 events; the training data of the old baselines) mixes overlap and momentum:
- class 0: the smaller momentum has a median of 5.8 GeV/c;
- classes 20/30: 70–80 % of the events have both momenta above 10 GeV/c;
- classes ≥ 40 (597 events) consist mostly of sub-GeV showers of a few cells (median 0.8 GeV/c).
