Folders: frozen_test_final_ft_60_layers_reference, frozen_test_final_ft_dp_l_var_0_l_shape_0, frozen_test_final_ft_dp_widths_10, frozen_test_final_ft_dp_widths_6, frozen_test_final_ft_equal_energy_quantiles, frozen_test_final_ft_hw_best_1, frozen_test_final_ft_hw_front_fine_issue, frozen_test_final_ft_near_uniform; seeds [0, 1, 2]; 15,000 events, 4,799 with D > 1000 mm (the issue's control).
Δ: MAE_w60 minus the 60-layer reference, seed by seed on the same events, averaged over the seeds [bootstrap 95 % over the events].

| partition | seed 0 | seed 1 | seed 2 | mean | Δ vs 60 layers | Δ, control D > 1000 mm | median abs rel E_A | best in seeds |
|---|---|---|---|---|---|---|---|---|
| 60 layers (reference) | 0.1613 | 0.1593 | 0.1614 | 0.1606 | – | – | 0.0562 | – |
| DP widths <= 10 | 0.1618 | 0.1620 | 0.1636 | 0.1625 | +0.0018 [+0.0013, +0.0024] | -0.0002 [-0.0006, +0.0001] | 0.0813 | 1/3 |
| equal energy quantiles | 0.1623 | 0.1618 | 0.1636 | 0.1626 | +0.0019 [+0.0015, +0.0025] | +0.0001 [-0.0003, +0.0005] | 0.0799 | 1/3 |
| hw best #1 | 0.1630 | 0.1619 | 0.1641 | 0.1630 | +0.0023 [+0.0018, +0.0029] | +0.0001 [-0.0003, +0.0005] | 0.0827 | 0/3 |
| hw front fine (issue) | 0.1627 | 0.1636 | 0.1633 | 0.1632 | +0.0026 [+0.0020, +0.0032] | -0.0000 [-0.0004, +0.0003] | 0.0834 | 0/3 |
| near uniform | 0.1628 | 0.1627 | 0.1644 | 0.1633 | +0.0026 [+0.0021, +0.0032] | -0.0001 [-0.0005, +0.0002] | 0.0879 | 0/3 |
| DP widths <= 6 | 0.1636 | 0.1633 | 0.1634 | 0.1634 | +0.0028 [+0.0022, +0.0033] | +0.0001 [-0.0003, +0.0005] | 0.0843 | 0/3 |
| DP l_var=0 l_shape=0 | 0.1651 | 0.1630 | 0.1632 | 0.1637 | +0.0031 [+0.0026, +0.0037] | +0.0002 [-0.0002, +0.0006] | 0.0842 | 1/3 |
