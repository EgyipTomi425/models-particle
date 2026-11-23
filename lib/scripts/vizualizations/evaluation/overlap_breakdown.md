# Validáció átfedési binenként

## Szegmentáció (A/B energiafrakció voxelenként) — E-súlyozott MAE

| modell | összes | 0% | 10% | 20% | 30% | 40–100% |
|---|---|---|---|---|---|---|
| segmentation_absolute | 0.1269 | 0.0142 | 0.1010 | 0.2849 | 0.2130 | 0.1633 |
| segmentation_trans | 0.2140 | 0.1542 | 0.2215 | 0.2746 | 0.2516 | 0.2065 |
| segmentation_local | 0.2286 | 0.1969 | 0.2269 | 0.2778 | 0.2380 | 0.1829 |

validációs események: 0%: 1297, 10%: 1384, 20%: 1002, 30%: 204, 40–100%: 167

## Beesési szög (θ) regresszió részecskénként — MAE (mrad)

| modell | összes | 0% | 10% | 20% | 30% | 40–100% |
|---|---|---|---|---|---|---|
| angle_absolute | 1.934 | 2.284 | 1.979 | 1.353 | 1.909 | 2.398 |
| angle_trans | 63.167 | 63.690 | 65.062 | 50.878 | 64.648 | 118.868 |
| angle_local | 15.993 | 18.513 | 13.194 | 8.099 | 29.887 | 52.595 |

validációs események: 0%: 1297, 10%: 1384, 20%: 1002, 30%: 204, 40–100%: 167

## Impulzus regresszió részecskénként — MAE (GeV)

| modell | összes | 0% | 10% | 20% | 30% | 40–100% |
|---|---|---|---|---|---|---|
| energy_absolute | 1.181 | 1.209 | 1.030 | 1.184 | 1.605 | 1.740 |
| energy_trans | 1.135 | 1.119 | 0.944 | 1.080 | 1.871 | 2.369 |
| energy_local | 1.080 | 1.094 | 0.932 | 1.052 | 1.633 | 1.735 |

validációs események: 0%: 1297, 10%: 1384, 20%: 1002, 30%: 204, 40–100%: 167
