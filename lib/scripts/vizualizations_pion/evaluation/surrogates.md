# Lepárlás: szurrogát döntési fák (mélység 4) és PySR-képletek

A hűség a háló saját predikcióihoz mért R² a validációs eseményeken. A „fa az igazságra” ugyanez a fa közvetlenül az igazságra illesztve, ez a fa kapacitásának korlátja. A PySR-képletek a jellemzők saját egységeiben vannak: energia GeV-ben, hossz mm-ben (a szegmentációnál standardizált voxelegységben), szög radiánban.

| modell | fa R² | fa MAE (a hálóhoz) | háló MAE | fa az igazságra, MAE | legfontosabb jellemzők | PySR-képlet | PySR R² |
|---|---|---|---|---|---|---|---|
| segmentation_absolute | 0.173 | 0.2315 | 0.2498 | 0.05981 | r_to_centroid, event_n_voxels, neighbour_E_frac | `exp(-1.9418086/(0.891027593291811*depth_from_first + 0.0119333118753371*event_n_voxels + 6.1700257203938*r_to_centroid**2))` | 0.126 |
| segmentation_trans | 0.070 | 0.2599 | 0.3483 | 0.01006 | neighbour_E_frac, spread, r_to_centroid | `((0.7209*exp(17.099720281027*neighbour_E_frac) - 0.3786)*exp(-17.099720281027*neighbour_E_frac - 3.16142937182494*sqrt(spread)))**0.5` | 0.059 |
| segmentation_local | 0.079 | 0.2524 | 0.4062 | 0.01997 | z, E_voxel_frac, r_to_centroid | `0.541*(147.7*E_voxel_frac + 1.616*dist_to_centroid/exp(1.34423473993897*r_to_centroid)**0.5)**0.25` | 0.044 |
| angle_absolute | 0.993 | 0.009682 | 0.001888 | 0.0102 | centroid_theta | `1.006*centroid_theta` | 0.997 |
| angle_trans | 0.384 | 0.07973 | 0.053 | 0.0965 | rms_z, centroid_theta, rms_r | `0.25*log(5.3424177579842*centroid_theta + 3.17453663405661*early_frac + 2.5293722)` | 0.235 |
| angle_local | 0.134 | 0.1104 | 0.01408 | 0.1125 | rms_z, z_first, centroid_x | `0.6033 - 0.0009209*rms_z` | -0.024 |
| energy_absolute | 0.871 | 1.37 | 1.382 | 1.915 | E_sum, centroid_r, n_hits | `25.2*E_sum + 6.713e-7*centroid_r**2 + 1.947` | 0.770 |
| energy_trans | 0.786 | 1.872 | 1.358 | 2.418 | E_sum, n_hits, rms_r | `23.66*E_sum**0.5` | 0.693 |
| energy_local | 0.779 | 1.91 | 1.299 | 2.361 | E_sum, rms_z, centroid_x | `23.99*E_sum**0.5` | 0.686 |