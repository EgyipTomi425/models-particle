# Validáció átfedési binenként

## Szegmentáció (A/B energiafrakció voxelenként) — E-súlyozott MAE

| modell | összes | 0% | 10% | 20% | 30% | 40–100% |
|---|---|---|---|---|---|---|
| segmentation_absolute | 0.1088 | 0.2374 | 0.1756 | 0.1216 | 0.1155 | 0.1048 |
| segmentation_trans | 0.1215 | 0.1003 | 0.1433 | 0.1385 | 0.1255 | 0.1211 |
| segmentation_local | 0.1050 | 0.1616 | 0.1276 | 0.1104 | 0.0857 | 0.1038 |

validációs események: 0%: 69, 10%: 68, 20%: 71, 30%: 76, 40–100%: 3714

## Beesési szög (θ) regresszió részecskénként — MAE (mrad)

| modell | összes | 0% | 10% | 20% | 30% | 40–100% |
|---|---|---|---|---|---|---|
| angle_absolute | 0.456 | 0.626 | 0.825 | 0.526 | 0.506 | 0.444 |
| angle_trans | 9.675 | 15.579 | 22.028 | 14.899 | 9.832 | 9.235 |
| angle_local | 1.848 | 2.448 | 3.193 | 1.556 | 1.478 | 1.825 |

validációs események: 0%: 69, 10%: 68, 20%: 71, 30%: 76, 40–100%: 3714

## Impulzus regresszió részecskénként — MAE (GeV)

| modell | összes | 0% | 10% | 20% | 30% | 40–100% |
|---|---|---|---|---|---|---|
| energy_absolute | 4.619 | 4.656 | 4.943 | 4.926 | 4.723 | 4.605 |
| energy_trans | 4.597 | 4.553 | 4.831 | 4.797 | 4.769 | 4.586 |
| energy_local | 3.508 | 3.324 | 3.181 | 2.620 | 3.592 | 3.532 |

validációs események: 0%: 69, 10%: 68, 20%: 71, 30%: 76, 40–100%: 3714
