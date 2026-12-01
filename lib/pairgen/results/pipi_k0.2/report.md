# Balanced pairs: pipi_k0.2

Stores: A = `lib/cache/pairgen_store/pion_k0.2`, B = `lib/cache/pairgen_store/pion_k0.2`; same species; 100000 pairs requested; momentum from 0 GeV/c; classes 0-40 %; each shower at most 2 times where possible; seed 20261201.

| split | showers (A / B) | pairs enumerated | selected | class 0 % | class 10 % | class 20 % | class 30 % | class 40 % |
|---|---|---|---|---|---|---|---|---|
| train | 279862 / 279862 | 39,161,229,591 | 70000 (target 70000) | 16916 (14979) | 16948 (14979) | 16916 (14979) | 14796 (14979) | 4424 (10084) |
| val | 60226 / 60226 | 1,813,555,425 | 15000 (target 15000) | 3961 (3617) | 4001 (3617) | 3782 (3617) | 2906 (3617) | 350 (532) |
| test | 59796 / 59796 | 1,787,750,910 | 15000 (target 15000) | 3986 (3611) | 3946 (3611) | 3802 (3611) | 2912 (3611) | 354 (557) |

In brackets: the target of the class, i.e. equal shares, except for a class that cannot reach its share (then all its candidates that fit).

- train: 3240 of 3240 momentum cells have pairs; pairs per cell min 21, max 22; shower reuse histogram (0, 1, 2, ... times) [172960, 76060, 29286, 1087, 271, 179, 13, 3, 0, 1, 2].
- val: 3240 of 3240 momentum cells have pairs; pairs per cell min 4, max 5; shower reuse histogram (0, 1, 2, ... times) [36818, 16987, 6313, 77, 18, 3, 4, 4, 1, 1].
- test: 3240 of 3240 momentum cells have pairs; pairs per cell min 4, max 5; shower reuse histogram (0, 1, 2, ... times) [36348, 17069, 6260, 83, 25, 6, 3, 2].

Exact numbers of train pairs per class over all momentum cells (availability, before selection):

| class | pairs | cells with at least 1 | cells with at least 22 |
|---|---|---|---|
| 0 % | 35,311,272,946 | 3240 | 3240 |
| 10 % | 3,761,231,428 | 3240 | 3240 |
| 20 % | 84,965,829 | 3240 | 3169 |
| 30 % | 3,747,134 | 3122 | 2500 |
| 40 % | 11,245 | 1733 | 131 |
| 50 % | 489 | 448 | 0 |
| 60 % | 176 | 168 | 0 |
| 70 % | 140 | 131 | 0 |
| 80 % | 72 | 71 | 0 |
| 90 % | 28 | 28 | 0 |
| 100 % | 104 | 97 | 0 |
