Folders: frozen_val_ft_60_layers_reference, frozen_val_ft_60_layers_reference_s1, frozen_val_ft_60_layers_reference_s2, frozen_val_ft_dp_l_var_0_l_shape_0, frozen_val_ft_dp_l_var_0_l_shape_0_s1, frozen_val_ft_dp_l_var_0_l_shape_0_s2, frozen_val_ft_dp_l_var_0_l_shape_4, frozen_val_ft_dp_widths_10, frozen_val_ft_dp_widths_10_s1, frozen_val_ft_dp_widths_10_s2, frozen_val_ft_dp_widths_6, frozen_val_ft_dp_widths_6_s1, frozen_val_ft_dp_widths_6_s2, frozen_val_ft_equal_energy_quantiles, frozen_val_ft_equal_energy_quantiles_s1, frozen_val_ft_equal_energy_quantiles_s2, frozen_val_ft_hw_best_1, frozen_val_ft_hw_best_1_s1, frozen_val_ft_hw_best_1_s2, frozen_val_ft_hw_front_fine_issue, frozen_val_ft_hw_front_fine_issue_s1, frozen_val_ft_hw_front_fine_issue_s2, frozen_val_ft_near_uniform, frozen_val_ft_near_uniform_s1, frozen_val_ft_near_uniform_s2; seeds [0, 1, 2]; 15,000 events, 4,750 with D > 1000 mm (the issue's control).
Δ: MAE_w60 minus the 60-layer reference, seed by seed on the same events, averaged over the seeds [bootstrap 95 % over the events].

| partition | seed 0 | seed 1 | seed 2 | mean | Δ vs 60 layers | Δ, control D > 1000 mm | median abs rel E_A | best in seeds |
|---|---|---|---|---|---|---|---|---|
| 60 layers (reference) | 0.1608 | 0.1593 | 0.1610 | 0.1604 | – | – | 0.0533 | – |
| equal energy quantiles | 0.1621 | 0.1610 | 0.1627 | 0.1619 | +0.0016 [+0.0010, +0.0021] | -0.0000 [-0.0004, +0.0003] | 0.0768 | 1/3 |
| DP widths <= 10 | 0.1618 | 0.1613 | 0.1628 | 0.1620 | +0.0016 [+0.0011, +0.0022] | -0.0002 [-0.0006, +0.0002] | 0.0781 | 1/3 |
| hw best #1 | 0.1626 | 0.1612 | 0.1630 | 0.1623 | +0.0019 [+0.0014, +0.0025] | +0.0001 [-0.0002, +0.0005] | 0.0788 | 0/3 |
| hw front fine (issue) | 0.1627 | 0.1628 | 0.1624 | 0.1626 | +0.0023 [+0.0017, +0.0029] | +0.0000 [-0.0004, +0.0004] | 0.0818 | 0/3 |
| DP widths <= 6 | 0.1628 | 0.1624 | 0.1628 | 0.1627 | +0.0023 [+0.0018, +0.0029] | +0.0001 [-0.0003, +0.0005] | 0.0804 | 0/3 |
| near uniform | 0.1626 | 0.1622 | 0.1632 | 0.1627 | +0.0023 [+0.0017, +0.0030] | -0.0003 [-0.0006, +0.0001] | 0.0839 | 0/3 |
| DP l_var=0 l_shape=0 | 0.1642 | 0.1623 | 0.1623 | 0.1630 | +0.0026 [+0.0020, +0.0032] | +0.0001 [-0.0003, +0.0005] | 0.0825 | 1/3 |
