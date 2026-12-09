**Reproducibility of the final scoring: proton, hw1, test split (265,090 pairs, 300,000 showers)**

| check | result |
|---|---|
| segmentation: two fp32 runs with deterministic GPU algorithms against the stored results, bit for bit (mae_layer, mae_channel, ea_rel, floor_layer, decisiveness, swapped, lost, shared_tower) | yes / yes |
| momentum: two fp32 runs with deterministic GPU algorithms against the stored outputs, bit for bit | yes / yes |
| warnings about operations without a deterministic implementation | none |
| segmentation: two bf16 runs with the default GPU algorithms, pairs whose MAE_w60 differs by more than 1e-4 | 119,463 of 265,090 (45.1 %); largest difference 0.475 |
| the same two bf16 runs: mean MAE_w60 | 0.128900 / 0.128885 (fp32: 0.128792) |
