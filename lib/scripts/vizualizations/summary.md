# Modellek összefoglalója

## Szegmentáció (A/B energiafrakció voxelenként)

| modell | koordináta | paraméter | E-súlyozott MAE | átfedés-mag MAE | voxel MAE | TTA E-súlyozott MAE | szurrogát R² | szurrogát MAE |
|---|---|---|---|---|---|---|---|---|
| segmentation_absolute | absolute | 5,661,932 | 0.1263 | 0.2476 | 0.1979 | 0.1273 | 0.161 | 0.2246 |
| segmentation_trans | trans | 5,900,429 | 0.2135 | 0.2326 | 0.3053 | 0.2120 | 0.078 | 0.2661 |
| segmentation_local | local | 5,900,429 | 0.2277 | 0.2328 | 0.3290 | 0.2288 | 0.092 | 0.2468 |

## Beesési szög (θ) regresszió részecskénként

| modell | koordináta | paraméter | MAE (mrad) | RMSE (mrad) | bias (mrad) | TTA MAE (mrad) | szurrogát R² | szurrogát MAE |
|---|---|---|---|---|---|---|---|---|
| angle_absolute | absolute | 4,722,922 | 1.96 | 6.79 | -0.12 | 1.93 | 0.991 | 0.009961 |
| angle_trans | trans | 4,722,922 | 63.55 | 92.53 | +11.89 | 62.69 | 0.303 | 0.07471 |
| angle_local | local | 4,722,922 | 16.67 | 34.10 | +0.60 | 16.27 | 0.133 | 0.1032 |

## Impulzus regresszió részecskénként

| modell | koordináta | paraméter | MAE (GeV) | RMSE (GeV) | R² | TTA MAE (GeV) | szurrogát R² | szurrogát MAE |
|---|---|---|---|---|---|---|---|---|
| energy_absolute | absolute | 5,022,743 | 1.177 | 2.020 | 0.879 | 1.145 | 0.902 | 1.266 |
| energy_trans | trans | 5,022,743 | 1.130 | 2.111 | 0.867 | 1.113 | 0.832 | 1.69 |
| energy_local | local | 5,022,743 | 1.074 | 1.893 | 0.893 | 1.065 | 0.814 | 1.777 |
