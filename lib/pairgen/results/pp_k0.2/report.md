# Balanced pairs: pp_k0.2

Stores: A = `lib/cache/pairgen_store/proton_k0.2`, B = `lib/cache/pairgen_store/proton_k0.2`; same species; 100000 pairs requested; momentum from 0 GeV/c; classes 0-40 %; each shower at most 2 times where possible; seed 20261201.

| split | showers (A / B) | pairs enumerated | selected | class 0 % | class 10 % | class 20 % | class 30 % | class 40 % |
|---|---|---|---|---|---|---|---|---|
| train | 279764 / 279764 | 39,133,807,966 | 70000 (target 70000) | 17544 (14536) | 17563 (14536) | 17086 (14536) | 13648 (14536) | 4159 (11855) |
| val | 60284 / 60284 | 1,817,050,186 | 15000 (target 15000) | 4074 (3566) | 4076 (3566) | 3676 (3566) | 2783 (3566) | 391 (736) |
| test | 60086 / 60086 | 1,805,133,655 | 15000 (target 15000) | 4096 (3570) | 4066 (3570) | 3692 (3570) | 2772 (3570) | 374 (721) |

In brackets: the target of the class, i.e. equal shares, except for a class that cannot reach its share (then all its candidates that fit).

- train: 3240 of 3240 momentum cells have pairs; pairs per cell min 21, max 22; shower reuse histogram (0, 1, 2, ... times) [173004, 76395, 28479, 1270, 318, 256, 24, 12, 1, 1, 4].
- val: 3240 of 3240 momentum cells have pairs; pairs per cell min 4, max 5; shower reuse histogram (0, 1, 2, ... times) [36904, 16970, 6286, 79, 25, 9, 8, 0, 1, 0, 2].
- test: 3240 of 3240 momentum cells have pairs; pairs per cell min 4, max 5; shower reuse histogram (0, 1, 2, ... times) [36656, 17048, 6245, 114, 14, 2, 2, 2, 1, 0, 2].

Exact numbers of train pairs per class over all momentum cells (availability, before selection):

| class | pairs | cells with at least 1 | cells with at least 22 |
|---|---|---|---|
| 0 % | 34,681,274,098 | 3240 | 3240 |
| 10 % | 4,339,223,075 | 3240 | 3240 |
| 20 % | 107,830,382 | 3237 | 3087 |
| 30 % | 5,463,559 | 2892 | 2430 |
| 40 % | 16,399 | 1445 | 261 |
| 50 % | 213 | 141 | 1 |
| 60 % | 57 | 46 | 0 |
| 70 % | 70 | 50 | 0 |
| 80 % | 32 | 25 | 0 |
| 90 % | 17 | 17 | 0 |
| 100 % | 64 | 28 | 1 |
