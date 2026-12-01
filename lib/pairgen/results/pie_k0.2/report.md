# Balanced pairs: pie_k0.2

Stores: A = `lib/cache/pairgen_store/pion_k0.2`, B = `lib/cache/pairgen_store/electron_k0.2`; two species; 100000 pairs requested; momentum from 0 GeV/c; classes 0-40 %; each shower at most 2 times where possible; seed 20261201.

| split | showers (A / B) | pairs enumerated | selected | class 0 % | class 10 % | class 20 % | class 30 % | class 40 % |
|---|---|---|---|---|---|---|---|---|
| train | 279862 / 280038 | 78,371,994,756 | 70000 (target 70000) | 14760 (14000) | 14760 (14000) | 14759 (14000) | 14759 (14000) | 10962 (14000) |
| val | 60226 / 60361 | 3,635,301,586 | 15000 (target 15000) | 3653 (3000) | 3623 (3000) | 3548 (3000) | 3013 (3000) | 1163 (3000) |
| test | 59796 / 60134 | 3,595,772,664 | 15000 (target 15000) | 3644 (3000) | 3640 (3000) | 3585 (3000) | 2964 (3000) | 1167 (3000) |

In brackets: the target of the class, i.e. equal shares, except for a class that cannot reach its share (then all its candidates that fit).

- train: 6400 of 6400 momentum cells have pairs; pairs per cell min 10, max 11; shower reuse histogram (0, 1, 2, ... times) [448094, 89395, 19186, 1692, 732, 674, 65, 42, 11, 3, 6].
- val: 6400 of 6400 momentum cells have pairs; pairs per cell min 2, max 3; shower reuse histogram (0, 1, 2, ... times) [95623, 20676, 3977, 131, 70, 52, 24, 9, 9, 2, 14].
- test: 6400 of 6400 momentum cells have pairs; pairs per cell min 2, max 3; shower reuse histogram (0, 1, 2, ... times) [95067, 20413, 4142, 135, 70, 57, 18, 13, 7, 2, 6].

Exact numbers of train pairs per class over all momentum cells (availability, before selection):

| class | pairs | cells with at least 1 | cells with at least 22 |
|---|---|---|---|
| 0 % | 75,174,875,297 | 6400 | 6400 |
| 10 % | 3,142,729,358 | 6400 | 6400 |
| 20 % | 51,874,857 | 6400 | 6327 |
| 30 % | 2,414,250 | 6365 | 5544 |
| 40 % | 98,289 | 5502 | 2081 |
| 50 % | 2,638 | 1594 | 0 |
| 60 % | 32 | 30 | 0 |
| 70 % | 13 | 13 | 0 |
| 80 % | 7 | 7 | 0 |
| 100 % | 15 | 15 | 0 |
