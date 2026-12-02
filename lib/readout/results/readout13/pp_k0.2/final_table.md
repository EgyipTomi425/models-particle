**Segmentation (15,000 test pairs)**

| model | readout | MAE_w60 | median abs rel E_A, shared-tower events | parameters | predictions/s | Δ vs baseline [95 %] | Δ vs old architecture, same readout [95 %] |
|---|---|---|---|---|---|---|---|
| baseline: old architecture, retrained | 60 layers | 0.1612 | 21.4 % | 5.66 M | 1,045 | – | – |
| old architecture, fine-tuned | hw#1 | 0.1630 | 36.8 % | 5.66 M | 1,045 | +1.1 % [+0.8, +1.4] | – |
| old architecture, fine-tuned | DP ≤ 6 | 0.1634 | 38.1 % | 5.66 M | 1,045 | +1.4 % [+1.0, +1.7] | – |
| x-y, shared filters | hw#1 | 0.1061 | 4.3 % | 1.17 M | 4,105 | -34.2 % [-34.9, -33.4] | -34.9 % [-35.6, -34.1] |
| x-y, shared filters | DP ≤ 6 | 0.1068 | 4.2 % | 1.17 M | 4,105 | -33.7 % [-34.5, -33.0] | -34.6 % [-35.4, -33.9] |
| x-y, per-channel filters | hw#1 | 0.1060 | 4.2 % | 5.08 M | 4,367 | -34.2 % [-34.9, -33.5] | -35.0 % [-35.7, -34.2] |
| x-y, per-channel filters | DP ≤ 6 | 0.1068 | 4.3 % | 5.08 M | 4,367 | -33.8 % [-34.5, -33.0] | -34.7 % [-35.4, -33.9] |
| context: x-y, shared filters | 60 layers | 0.1028 | 4.0 % | 1.17 M | – | -36.2 % [-36.9, -35.5] | – |

**Momentum (30,000 test showers)**

| model | readout | σ68 of p̂/p − 1 | parameters | predictions/s | Δ vs baseline [95 %] | Δ vs old architecture, same readout [95 %] |
|---|---|---|---|---|---|---|
| baseline: old architecture, retrained | 60 layers | 10.22 % | 5.02 M | 6,405 | – | – |
| old architecture, fine-tuned | hw#1 | 11.67 % | 5.02 M | 6,405 | +14.2 % [+12.4, +15.8] | – |
| old architecture, fine-tuned | DP ≤ 6 | 11.46 % | 5.02 M | 6,405 | +12.1 % [+10.5, +13.6] | – |
| x-y, shared filters | hw#1 | 9.10 % | 0.83 M | 16,788 | -11.0 % [-12.6, -9.6] | -22.0 % [-23.5, -20.6] |
| x-y, shared filters | DP ≤ 6 | 8.94 % | 0.83 M | 16,788 | -12.6 % [-14.1, -11.2] | -22.0 % [-23.3, -20.6] |
| x-y, per-channel filters | hw#1 | 9.13 % | 3.76 M | 16,715 | -10.7 % [-12.3, -9.3] | -21.8 % [-23.3, -20.4] |
| x-y, per-channel filters | DP ≤ 6 | 9.15 % | 3.76 M | 16,715 | -10.5 % [-12.1, -9.1] | -20.2 % [-21.5, -18.8] |
| context: x-y, shared filters | 60 layers | 8.59 % | 0.83 M | – | -16.0 % [-17.5, -14.7] | – |

**Polar angle θ (30,000 test showers)**

| model | readout | σ68 of θ̂ − θ (mrad) | parameters | predictions/s | Δ vs baseline [95 %] | Δ vs old architecture, same readout [95 %] |
|---|---|---|---|---|---|---|
| baseline: old architecture, retrained | 60 layers | 1.000 | 4.72 M | 980 | – | – |
| old architecture, fine-tuned | hw#1 | 1.142 | 4.72 M | 980 | +14.2 % [+12.8, +15.5] | – |
| old architecture, fine-tuned | DP ≤ 6 | 1.148 | 4.72 M | 980 | +14.7 % [+13.1, +16.1] | – |
| x-y, shared filters | hw#1 | 1.343 | 0.83 M | 16,788 | +34.2 % [+32.0, +36.1] | +17.5 % [+15.6, +19.1] |
| x-y, shared filters | DP ≤ 6 | 1.352 | 0.83 M | 16,788 | +35.2 % [+32.9, +37.1] | +17.8 % [+16.0, +19.6] |
| x-y, per-channel filters | hw#1 | 1.386 | 3.76 M | 16,715 | +38.5 % [+36.6, +40.7] | +21.3 % [+19.6, +23.2] |
| x-y, per-channel filters | DP ≤ 6 | 1.407 | 3.76 M | 16,715 | +40.6 % [+38.4, +42.7] | +22.6 % [+20.7, +24.4] |
| context: x-y, shared filters | 60 layers | 1.161 | 0.83 M | – | +16.0 % [+14.3, +17.5] | – |

