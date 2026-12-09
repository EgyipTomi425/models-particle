
**bf16 against fp32 inference of the momentum and angle networks (test showers; the final scoring is fp32)**

The per-shower difference of the two predictions: σ68 over all showers, RMS over the showers above 5 GeV/c. Below 2 GeV/c a few showers differ by much more (the RMS over all showers is in precision_test.csv).

| species | task | readout | σ68 bf16 | σ68 fp32 | bf16 / fp32 − 1 | loss vs 60, bf16 | loss vs 60, fp32 | bf16 − fp32 per shower: σ68 | RMS above 5 GeV/c |
|---|---|---|---|---|---|---|---|---|---|
| proton | momentum | 60 | 7.71 % | 7.68 % | +0.39 % | – | – | 0.29 % | 0.64 % |
| proton | momentum | hw1 | 8.45 % | 8.36 % | +1.08 % | +9.6 % | +8.8 % | 1.21 % | 1.90 % |
| proton | momentum | epic7 | 8.71 % | 8.61 % | +1.17 % | +13.0 % | +12.1 % | 1.62 % | 2.65 % |
| proton | momentum | f7 | 8.77 % | 8.66 % | +1.22 % | +13.6 % | +12.7 % | 1.56 % | 2.45 % |
| proton | polar angle | 60 | 1.028 mrad | 1.021 mrad | +0.70 % | – | – | 0.200 mrad | 0.257 mrad |
| proton | polar angle | hw1 | 1.175 mrad | 1.197 mrad | -1.82 % | +14.3 % | +17.2 % | 0.338 mrad | 0.515 mrad |
| proton | polar angle | epic7 | 1.338 mrad | 1.338 mrad | +0.00 % | +30.2 % | +31.1 % | 0.253 mrad | 0.370 mrad |
| proton | polar angle | f7 | 1.318 mrad | 1.335 mrad | -1.27 % | +28.3 % | +30.8 % | 0.301 mrad | 0.468 mrad |
| pion | momentum | 60 | 8.12 % | 8.10 % | +0.29 % | – | – | 0.27 % | 0.61 % |
| pion | momentum | hw1 | 8.80 % | 8.71 % | +1.13 % | +8.4 % | +7.5 % | 1.13 % | 1.81 % |
| pion | momentum | epic7 | 9.08 % | 8.92 % | +1.75 % | +11.8 % | +10.2 % | 1.57 % | 2.61 % |
| pion | momentum | f7 | 9.16 % | 9.07 % | +1.01 % | +12.8 % | +12.0 % | 1.87 % | 2.84 % |
| pion | polar angle | 60 | 0.875 mrad | 0.861 mrad | +1.60 % | – | – | 0.174 mrad | 0.218 mrad |
| pion | polar angle | hw1 | 1.008 mrad | 1.025 mrad | -1.67 % | +15.1 % | +19.0 % | 0.296 mrad | 0.439 mrad |
| pion | polar angle | epic7 | 1.165 mrad | 1.163 mrad | +0.12 % | +33.1 % | +35.0 % | 0.241 mrad | 0.360 mrad |
| pion | polar angle | f7 | 1.138 mrad | 1.145 mrad | -0.56 % | +30.1 % | +32.9 % | 0.260 mrad | 0.382 mrad |
| electron | momentum | 60 | 4.43 % | 4.41 % | +0.25 % | – | – | 0.31 % | 0.35 % |
| electron | momentum | hw1 | 4.87 % | 4.84 % | +0.63 % | +10.0 % | +9.6 % | 0.41 % | 0.63 % |
| electron | momentum | epic7 | 5.41 % | 5.36 % | +0.96 % | +22.3 % | +21.4 % | 0.78 % | 1.04 % |
| electron | momentum | f7 | 5.33 % | 5.31 % | +0.39 % | +20.4 % | +20.3 % | 0.53 % | 0.58 % |
| electron | polar angle | 60 | 0.306 mrad | 0.306 mrad | -0.00 % | – | – | 0.006 mrad | 0.013 mrad |
| electron | polar angle | hw1 | 0.331 mrad | 0.331 mrad | +0.05 % | +8.2 % | +8.1 % | 0.007 mrad | 0.012 mrad |
| electron | polar angle | epic7 | 0.398 mrad | 0.398 mrad | +0.01 % | +30.2 % | +30.2 % | 0.011 mrad | 0.014 mrad |
| electron | polar angle | f7 | 0.390 mrad | 0.390 mrad | -0.03 % | +27.6 % | +27.7 % | 0.007 mrad | 0.011 mrad |
