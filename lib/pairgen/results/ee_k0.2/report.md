# Balanced pairs: ee_k0.2

Stores: A = `lib/cache/pairgen_store/electron_k0.2`, B = `lib/cache/pairgen_store/electron_k0.2`; same species; 100000 pairs requested; momentum from 0 GeV/c; classes 0-40 %; each shower at most 2 times where possible; seed 20261201.

| split | showers (A / B) | pairs enumerated | selected | class 0 % | class 10 % | class 20 % | class 30 % | class 40 % |
|---|---|---|---|---|---|---|---|---|
| train | 280038 / 280038 | 39,210,500,703 | 70000 (target 70000) | 14196 (14000) | 14196 (14000) | 14195 (14000) | 13911 (14000) | 13502 (14000) |
| val | 60361 / 60361 | 1,821,694,980 | 15000 (target 15000) | 3095 (3000) | 3105 (3000) | 3088 (3000) | 2964 (3000) | 2748 (3000) |
| test | 60134 / 60134 | 1,808,018,911 | 15000 (target 15000) | 3086 (3000) | 3104 (3000) | 3088 (3000) | 2949 (3000) | 2773 (3000) |

In brackets: the target of the class, i.e. equal shares, except for a class that cannot reach its share (then all its candidates that fit).

- train: 3240 of 3240 momentum cells have pairs; pairs per cell min 21, max 22; shower reuse histogram (0, 1, 2, ... times) [168316, 83861, 27579, 205, 39, 31, 2, 2, 0, 1, 2].
- val: 3240 of 3240 momentum cells have pairs; pairs per cell min 4, max 5; shower reuse histogram (0, 1, 2, ... times) [36295, 18194, 5833, 27, 7, 3, 1, 0, 0, 0, 1].
- test: 3240 of 3240 momentum cells have pairs; pairs per cell min 4, max 5; shower reuse histogram (0, 1, 2, ... times) [36103, 18118, 5881, 17, 8, 6, 0, 1].

Exact numbers of train pairs per class over all momentum cells (availability, before selection):

| class | pairs | cells with at least 1 | cells with at least 22 |
|---|---|---|---|
| 0 % | 38,482,309,119 | 3240 | 3240 |
| 10 % | 630,512,841 | 3240 | 3240 |
| 20 % | 59,179,985 | 3240 | 3240 |
| 30 % | 27,210,458 | 3238 | 3155 |
| 40 % | 10,491,455 | 3175 | 2970 |
| 50 % | 792,092 | 2964 | 2301 |
| 60 % | 4,747 | 1496 | 0 |
| 70 % | 5 | 5 | 0 |
| 80 % | 1 | 1 | 0 |
