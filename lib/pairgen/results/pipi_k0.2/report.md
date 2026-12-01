# Balanced pairs: pipi_k0.2

Stores: A = `lib/cache/pairgen_store/pion_k0.2`, B = `lib/cache/pairgen_store/pion_k0.2`; same species; 100000 pairs requested; momentum from 0 GeV/c; classes 0-40 %; each shower at most 2 times where possible; seed 20261201.

| split | showers (A / B) | pairs enumerated | selected | class 0 % | class 10 % | class 20 % | class 30 % | class 40 % |
|---|---|---|---|---|---|---|---|---|
| train | 279862 / 279862 | 39,161,229,591 | 70000 (target 70000) | 15863 (14979) | 15863 (14979) | 15862 (14979) | 15862 (14979) | 6550 (10084) |
| val | 60226 / 60226 | 1,813,555,425 | 15000 (target 15000) | 3621 (3617) | 3650 (3617) | 3620 (3617) | 3619 (3617) | 490 (532) |
| test | 59796 / 59796 | 1,787,750,910 | 15000 (target 15000) | 3640 (3611) | 3616 (3611) | 3616 (3611) | 3615 (3611) | 513 (557) |

In brackets: the target of the class, i.e. equal shares, except for a class that cannot reach its share (then all its candidates that fit).

- train: 3240 of 3240 momentum cells have pairs; pairs per cell min 21, max 22; shower reuse histogram (0, 1, 2, ... times) [176327, 73412, 26527, 1961, 524, 1111].
- val: 3240 of 3240 momentum cells have pairs; pairs per cell min 4, max 5; shower reuse histogram (0, 1, 2, ... times) [37145, 16540, 6311, 132, 48, 50].
- test: 3240 of 3240 momentum cells have pairs; pairs per cell min 4, max 5; shower reuse histogram (0, 1, 2, ... times) [36783, 16434, 6334, 142, 43, 60].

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
