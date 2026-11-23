# Modellek összefoglalója

## Szegmentáció (A/B energiafrakció voxelenként)

| modell | koordináta | paraméter | E-súlyozott MAE | átfedés-mag MAE | voxel MAE | TTA E-súlyozott MAE | szurrogát R² | szurrogát MAE |
|---|---|---|---|---|---|---|---|---|
| segmentation_absolute | absolute | 5,661,932 | 0.1397 | 0.2322 | 0.2268 | 0.1422 | 0.173 | 0.2315 |
| segmentation_trans | trans | 5,900,429 | 0.1970 | 0.2311 | 0.2987 | 0.1984 | 0.070 | 0.2599 |
| segmentation_local | local | 5,900,429 | 0.2266 | 0.2274 | 0.3391 | 0.2265 | 0.079 | 0.2524 |

## Beesési szög (θ) regresszió részecskénként

| modell | koordináta | paraméter | MAE (mrad) | RMSE (mrad) | bias (mrad) | TTA MAE (mrad) | szurrogát R² | szurrogát MAE |
|---|---|---|---|---|---|---|---|---|
| angle_absolute | absolute | 4,722,922 | 1.89 | 8.68 | -0.16 | 1.88 | 0.993 | 0.009682 |
| angle_trans | trans | 4,722,922 | 53.00 | 82.51 | +12.20 | 52.21 | 0.384 | 0.07973 |
| angle_local | local | 4,722,922 | 14.08 | 30.60 | +1.78 | 13.61 | 0.134 | 0.1104 |

## Impulzus regresszió részecskénként

| modell | koordináta | paraméter | MAE (GeV) | RMSE (GeV) | R² | TTA MAE (GeV) | szurrogát R² | szurrogát MAE |
|---|---|---|---|---|---|---|---|---|
| energy_absolute | absolute | 5,022,743 | 1.382 | 2.343 | 0.826 | 1.358 | 0.871 | 1.37 |
| energy_trans | trans | 5,022,743 | 1.358 | 2.360 | 0.824 | 1.333 | 0.786 | 1.872 |
| energy_local | local | 5,022,743 | 1.299 | 2.317 | 0.830 | 1.294 | 0.779 | 1.91 |
