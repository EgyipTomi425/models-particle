**What the hw1 networks add to a simple reference, as a formula (test showers)**

| species | task | size | R² vs network: all / without the 1 % largest deviations | σ68: reference / formula / network | share of the network's gain kept: formula [95 %] / second seed / boosted trees |
|---|---|---|---|---|---|
| proton | momentum | 21 | 0.57 / 0.69 | 19.39 % / 13.15 % / 8.36 % | 57 % [56, 57] / 48 % / 78 % |
| proton | polar angle (mrad) | 21 | 0.69 / 0.83 | 4.024 / 2.299 / 1.197 | 61 % [61, 61] / 62 % / 66 % |
| pion | momentum | 17 | 0.48 / 0.58 | 19.05 % / 14.37 % / 8.71 % | 45 % [44, 46] / 40 % / 79 % |
| pion | polar angle (mrad) | 23 | 0.23 / 0.82 | 3.448 / 2.053 / 1.025 | 58 % [57, 58] / 55 % / 66 % |
| electron | momentum | 18 | 0.39 / 0.79 | 7.90 % / 7.00 % / 4.84 % | 29 % [29, 30] / 31 % / 38 % |
| electron | polar angle (mrad) | 19 | 0.58 / 0.71 | 0.557 / 0.481 / 0.331 | 33 % [32, 34] / 28 % / 45 % |

The formulas (size = number of nodes; the features as listed above):

- proton, momentum (size 21): ln p̂ − ln g(E_vis) = `0.250085*f_tail + 0.580999*(1.35616/d_edge**0.5 + 0.00124844*r_rms - 0.766621)/(0.153794*d_edge*exp(1.9285*lgE) + 0.156482)`
- proton, polar angle (size 21): θ̂ − θ_geo (mrad) = `0.98214*depth*(0.00501386*slope - 0.00637481*theta_geo + 0.225711)*(0.303414*lgE - 0.157331*exp(1.9285*lgE) + 0.076812*log(t10) - 0.162374)`
- pion, momentum (size 17): ln p̂ − ln g(E_vis) = `-1.03379/(exp(1.91921*lgE + 0.0203439*r_rms + 8.02776/d_edge) + 0.206753) + 1.82562/d_edge**2`
- pion, polar angle (size 23): θ̂ − θ_geo (mrad) = `8.88737*(0.00642556*slope - 0.00756675*theta_geo)*(1.03874e-5*depth*r_rms*(0.105531*t10 + 0.00756675*theta_geo*(1.91921*lgE - 1.81395)) - 0.109946)`
- electron, momentum (size 18): ln p̂ − ln g(E_vis) = `-0.374188/(0.0845225*r_rms + 0.281789)**2 + 0.269339/(d_edge*depth*(0.151866*d_edge - 0.0739547))`
- electron, polar angle (size 19): θ̂ − θ_geo (mrad) = `1.8776*((d_edge**2*(0.0038044*d_edge + 1.051e-6*slope**2 - 0.03295) + 6.9803*lgE**2 + 1.0108)/d_edge**2)**0.5`
