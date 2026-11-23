# Validáció átfedési binenként

## Szegmentáció (A/B energiafrakció voxelenként) — E-súlyozott MAE

| modell | összes | 0% | 10% | 20% | 30% | 40–100% |
|---|---|---|---|---|---|---|
| segmentation_absolute | 0.1024 | 0.2203 | 0.1323 | 0.1126 | 0.1036 | 0.1002 |
| segmentation_trans | 0.0856 | 0.0928 | 0.1231 | 0.0857 | 0.0505 | 0.0854 |
| segmentation_local | 0.0895 | 0.1903 | 0.1202 | 0.0840 | 0.0822 | 0.0878 |

validációs események: 0%: 54, 10%: 55, 20%: 51, 30%: 50, 40–100%: 3789

## Beesési szög (θ) regresszió részecskénként — MAE (mrad)

| modell | összes | 0% | 10% | 20% | 30% | 40–100% |
|---|---|---|---|---|---|---|
| angle_absolute | 0.420 | 0.609 | 0.765 | 0.480 | 0.497 | 0.410 |
| angle_trans | 21.624 | 29.994 | 41.277 | 28.079 | 25.715 | 21.079 |
| angle_local | 0.889 | 1.446 | 9.495 | 0.957 | 0.879 | 0.756 |

validációs események: 0%: 54, 10%: 55, 20%: 51, 30%: 50, 40–100%: 3789

## Impulzus regresszió részecskénként — MAE (GeV)

| modell | összes | 0% | 10% | 20% | 30% | 40–100% |
|---|---|---|---|---|---|---|
| energy_absolute | 0.750 | 0.745 | 0.829 | 0.670 | 0.639 | 0.751 |
| energy_trans | 0.668 | 0.706 | 1.045 | 0.590 | 0.596 | 0.664 |
| energy_local | 0.684 | 0.657 | 0.885 | 0.550 | 0.618 | 0.684 |

validációs események: 0%: 54, 10%: 55, 20%: 51, 30%: 50, 40–100%: 3789
