# Balanced pairs: pe_k0.2

Stores: A = `lib/cache/pairgen_store/proton_k0.2`, B = `lib/cache/pairgen_store/electron_k0.2`; two species; 100000 pairs requested; momentum from 0 GeV/c; classes 0-40 %; each shower at most 2 times where possible; seed 20261201.

| split | showers (A / B) | pairs enumerated | selected | class 0 % | class 10 % | class 20 % | class 30 % | class 40 % |
|---|---|---|---|---|---|---|---|---|
| train | 279764 / 280038 | 78,344,551,032 | 70000 (target 70000) | 17098 (15609) | 17098 (15609) | 17097 (15609) | 15582 (15609) | 3125 (7566) |
| val | 60284 / 60361 | 3,638,802,524 | 15000 (target 15000) | 4140 (3678) | 4130 (3678) | 3997 (3678) | 2625 (3678) | 108 (287) |
| test | 60086 / 60134 | 3,613,211,524 | 15000 (target 15000) | 4116 (3677) | 4156 (3677) | 3902 (3677) | 2703 (3677) | 123 (291) |

In brackets: the target of the class, i.e. equal shares, except for a class that cannot reach its share (then all its candidates that fit).

- train: 6400 of 6400 momentum cells have pairs; pairs per cell min 10, max 11; shower reuse histogram (0, 1, 2, ... times) [446953, 90059, 20410, 1495, 367, 322, 64, 33, 16, 15, 68].
- val: 6400 of 6400 momentum cells have pairs; pairs per cell min 2, max 3; shower reuse histogram (0, 1, 2, ... times) [95368, 20733, 4450, 59, 20, 5, 2, 1, 2, 0, 5].
- test: 6400 of 6400 momentum cells have pairs; pairs per cell min 2, max 3; shower reuse histogram (0, 1, 2, ... times) [94869, 20862, 4394, 65, 13, 7, 7, 0, 2, 0, 1].

Exact numbers of train pairs per class over all momentum cells (availability, before selection):

| class | pairs | cells with at least 1 | cells with at least 22 |
|---|---|---|---|
| 0 % | 74,749,076,948 | 6400 | 6400 |
| 10 % | 3,544,898,308 | 6400 | 6400 |
| 20 % | 49,274,152 | 6400 | 6133 |
| 30 % | 1,293,689 | 6050 | 4402 |
| 40 % | 7,804 | 2551 | 1 |
| 50 % | 88 | 64 | 0 |
| 60 % | 17 | 15 | 0 |
| 70 % | 12 | 12 | 0 |
| 100 % | 14 | 10 | 0 |
