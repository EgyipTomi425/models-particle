# Balanced pairs: ppi_k0.2

Stores: A = `lib/cache/pairgen_store/proton_k0.2`, B = `lib/cache/pairgen_store/pion_k0.2`; two species; 100000 pairs requested; momentum from 0 GeV/c; classes 0-40 %; each shower at most 2 times where possible; seed 20261201.

| split | showers (A / B) | pairs enumerated | selected | class 0 % | class 10 % | class 20 % | class 30 % | class 40 % |
|---|---|---|---|---|---|---|---|---|
| train | 279764 / 279862 | 78,295,312,568 | 70000 (target 70000) | 16803 (14000) | 16758 (14000) | 16758 (14000) | 14321 (14000) | 5360 (14000) |
| val | 60284 / 60226 | 3,630,664,184 | 15000 (target 15000) | 4010 (3469) | 3977 (3469) | 3800 (3469) | 2840 (3469) | 373 (1124) |
| test | 60086 / 59796 | 3,592,902,456 | 15000 (target 15000) | 3999 (3471) | 4065 (3471) | 3728 (3471) | 2852 (3471) | 356 (1115) |

In brackets: the target of the class, i.e. equal shares, except for a class that cannot reach its share (then all its candidates that fit).

- train: 6400 of 6400 momentum cells have pairs; pairs per cell min 10, max 11; shower reuse histogram (0, 1, 2, ... times) [442136, 96456, 20099, 616, 179, 107, 13, 7, 4, 2, 7].
- val: 6400 of 6400 momentum cells have pairs; pairs per cell min 2, max 3; shower reuse histogram (0, 1, 2, ... times) [94546, 22006, 3906, 40, 5, 3, 2, 1, 1].
- test: 6400 of 6400 momentum cells have pairs; pairs per cell min 2, max 3; shower reuse histogram (0, 1, 2, ... times) [93937, 21967, 3921, 44, 8, 4, 0, 1].

Exact numbers of train pairs per class over all momentum cells (availability, before selection):

| class | pairs | cells with at least 1 | cells with at least 22 |
|---|---|---|---|
| 0 % | 70,007,056,543 | 6400 | 6400 |
| 10 % | 8,089,040,148 | 6400 | 6400 |
| 20 % | 190,264,590 | 6398 | 6145 |
| 30 % | 8,924,310 | 5950 | 4831 |
| 40 % | 25,881 | 3025 | 363 |
| 50 % | 532 | 465 | 1 |
| 60 % | 181 | 173 | 0 |
| 70 % | 168 | 161 | 0 |
| 80 % | 81 | 77 | 0 |
| 90 % | 29 | 29 | 0 |
| 100 % | 105 | 90 | 0 |
