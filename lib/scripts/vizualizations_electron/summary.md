# Modellek összefoglalója

## Szegmentáció (A/B energiafrakció voxelenként)

| modell | koordináta | paraméter | E-súlyozott MAE | átfedés-mag MAE | voxel MAE | TTA E-súlyozott MAE | szurrogát R² | szurrogát MAE |
|---|---|---|---|---|---|---|---|---|
| segmentation_absolute | absolute | 5,661,932 | 0.1026 | 0.0875 | 0.3050 | 0.1025 | 0.478 | 0.1369 |
| segmentation_trans | trans | 5,900,429 | 0.0855 | 0.1567 | 0.1596 | 0.0873 | 0.371 | 0.1905 |
| segmentation_local | local | 5,900,429 | 0.0893 | 0.0989 | 0.1985 | 0.0882 | 0.369 | 0.1961 |

## Beesési szög (θ) regresszió részecskénként

| modell | koordináta | paraméter | MAE (mrad) | RMSE (mrad) | bias (mrad) | TTA MAE (mrad) | szurrogát R² | szurrogát MAE |
|---|---|---|---|---|---|---|---|---|
| angle_absolute | absolute | 4,722,922 | 0.42 | 0.60 | +0.00 | 0.42 | 0.996 | 0.008051 |
| angle_trans | trans | 4,722,922 | 21.62 | 29.96 | +1.16 | 21.22 | 0.766 | 0.0519 |
| angle_local | local | 4,722,922 | 0.89 | 5.09 | +0.10 | 0.86 | 0.372 | 0.09197 |

## Impulzus regresszió részecskénként

| modell | koordináta | paraméter | MAE (GeV) | RMSE (GeV) | R² | TTA MAE (GeV) | szurrogát R² | szurrogát MAE |
|---|---|---|---|---|---|---|---|---|
| energy_absolute | absolute | 5,022,743 | 0.754 | 1.114 | 0.935 | 0.745 | 0.925 | 0.7864 |
| energy_trans | trans | 5,022,743 | 0.671 | 1.054 | 0.942 | 0.664 | 0.916 | 0.8579 |
| energy_local | local | 5,022,743 | 0.680 | 1.025 | 0.945 | 0.676 | 0.918 | 0.8651 |
