# Validáció átfedési binenként

## Szegmentáció (A/B energiafrakció voxelenként) — E-súlyozott MAE

| modell | összes | 0% | 10% | 20% | 30% | 40–100% |
|---|---|---|---|---|---|---|
| segmentation_absolute | 0.1402 | 0.0220 | 0.1322 | 0.2756 | 0.2096 | 0.1640 |
| segmentation_trans | 0.1974 | 0.1343 | 0.1909 | 0.2525 | 0.2715 | 0.2582 |
| segmentation_local | 0.2271 | 0.1861 | 0.2189 | 0.2718 | 0.2711 | 0.2518 |

validációs események: 0%: 1268, 10%: 1270, 20%: 974, 30%: 361, 40–100%: 127

## Beesési szög (θ) regresszió részecskénként — MAE (mrad)

| modell | összes | 0% | 10% | 20% | 30% | 40–100% |
|---|---|---|---|---|---|---|
| angle_absolute | 1.887 | 2.487 | 1.668 | 1.208 | 2.045 | 2.872 |
| angle_trans | 53.048 | 55.373 | 56.837 | 49.179 | 43.994 | 47.107 |
| angle_local | 14.008 | 15.970 | 12.556 | 8.627 | 20.723 | 31.713 |

validációs események: 0%: 1268, 10%: 1270, 20%: 974, 30%: 361, 40–100%: 127

## Impulzus regresszió részecskénként — MAE (GeV)

| modell | összes | 0% | 10% | 20% | 30% | 40–100% |
|---|---|---|---|---|---|---|
| energy_absolute | 1.376 | 1.291 | 0.984 | 1.101 | 2.621 | 4.816 |
| energy_trans | 1.352 | 1.297 | 0.942 | 1.048 | 2.624 | 4.838 |
| energy_local | 1.293 | 1.227 | 0.895 | 0.997 | 2.511 | 4.882 |

validációs események: 0%: 1268, 10%: 1270, 20%: 974, 30%: 361, 40–100%: 127
