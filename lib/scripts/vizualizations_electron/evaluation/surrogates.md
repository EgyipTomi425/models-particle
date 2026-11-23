# Lepárlás: szurrogát döntési fák (mélység 4) és PySR-képletek

A hűség a háló saját predikcióihoz mért R² a validációs eseményeken. A „fa az igazságra” ugyanez a fa közvetlenül az igazságra illesztve, ez a fa kapacitásának korlátja. A PySR-képletek a jellemzők saját egységeiben vannak: energia GeV-ben, hossz mm-ben (a szegmentációnál standardizált voxelegységben), szög radiánban.

| modell | fa R² | fa MAE (a hálóhoz) | háló MAE | fa az igazságra, MAE | legfontosabb jellemzők | PySR-képlet | PySR R² |
|---|---|---|---|---|---|---|---|
| segmentation_absolute | 0.478 | 0.1369 | 0.4046 | 0.1145 | max_hit_frac, E_voxel_frac, depth_from_first | `0.4749*max_hit_frac` | 0.245 |
| segmentation_trans | 0.371 | 0.1905 | 0.2022 | 0.002557 | spread, n_neighbours, r_to_centroid | `0.8134/n_hits` | 0.188 |
| segmentation_local | 0.369 | 0.1961 | 0.2177 | 0.01086 | max_hit_frac, n_neighbours, dist_to_centroid | `0.3453*(0.6322*n_neighbours + 4.138)**0.5/n_hits` | 0.264 |
| angle_absolute | 0.996 | 0.008051 | 0.0004209 | 0.00808 | centroid_theta | `1.0*centroid_theta` | 1.000 |
| angle_trans | 0.766 | 0.0519 | 0.02162 | 0.0565 | centroid_theta, rms_z, rms_r | `exp(-0.0389953289123508*centroid_z/(0.0502828703162231*centroid_r + 2.3149228))` | 0.689 |
| angle_local | 0.372 | 0.09197 | 0.0008916 | 0.09207 | z_first, early_frac, rms_z | `1.156*max_hit_frac**0.5` | 0.141 |
| energy_absolute | 0.925 | 0.7864 | 0.7539 | 1.103 | E_sum, rms_z, centroid_z | `25.97*E_sum + 17.19*max_hit_frac` | 0.904 |
| energy_trans | 0.916 | 0.8579 | 0.6708 | 1.103 | E_sum, rms_z, centroid_z | `25.74*E_sum + 17.19*max_hit_frac` | 0.893 |
| energy_local | 0.918 | 0.8651 | 0.6803 | 1.085 | E_sum, rms_z | `28.0*E_sum + 11.16*centroid_theta` | 0.892 |