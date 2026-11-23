# Modellek összefoglalója

## Szegmentáció (A/B energiafrakció voxelenként)

| modell | koordináta | paraméter | E-súlyozott MAE | átfedés-mag MAE | voxel MAE | TTA E-súlyozott MAE | szurrogát R² | szurrogát MAE |
|---|---|---|---|---|---|---|---|---|
| segmentation_absolute | absolute | 5,661,932 | 0.1086 | 0.0657 | 0.1429 | 0.1086 | 0.632 | 0.1357 |
| segmentation_trans | trans | 5,900,429 | 0.1212 | 0.1023 | 0.1736 | 0.1208 | 0.472 | 0.2139 |
| segmentation_local | local | 5,900,429 | 0.1047 | 0.0622 | 0.1230 | 0.1047 | 0.664 | 0.1338 |

## Beesési szög (θ) regresszió részecskénként

| modell | koordináta | paraméter | MAE (mrad) | RMSE (mrad) | bias (mrad) | TTA MAE (mrad) | szurrogát R² | szurrogát MAE |
|---|---|---|---|---|---|---|---|---|
| angle_absolute | absolute | 4,722,922 | 0.46 | 0.74 | -0.01 | 0.46 | 0.995 | 0.008639 |
| angle_trans | trans | 4,722,922 | 9.67 | 18.70 | +0.13 | 9.57 | 0.972 | 0.01792 |
| angle_local | local | 4,722,922 | 1.85 | 10.15 | +0.37 | 1.78 | 0.707 | 0.05546 |

## Impulzus regresszió részecskénként

| modell | koordináta | paraméter | MAE (GeV) | RMSE (GeV) | R² | TTA MAE (GeV) | szurrogát R² | szurrogát MAE |
|---|---|---|---|---|---|---|---|---|
| energy_absolute | absolute | 5,022,743 | 4.621 | 5.356 | 0.018 | 4.616 | 0.729 | 0.4316 |
| energy_trans | trans | 5,022,743 | 4.599 | 5.329 | 0.028 | 4.596 | 0.624 | 0.62 |
| energy_local | local | 5,022,743 | 3.511 | 4.394 | 0.339 | 3.504 | 0.218 | 2.531 |
