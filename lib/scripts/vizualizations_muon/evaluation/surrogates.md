# Lepárlás: szurrogát döntési fák (mélység 4) és PySR-képletek

A hűség a háló saját predikcióihoz mért R² a validációs eseményeken. A „fa az igazságra” ugyanez a fa közvetlenül az igazságra illesztve, ez a fa kapacitásának korlátja. A PySR-képletek a jellemzők saját egységeiben vannak: energia GeV-ben, hossz mm-ben (a szegmentációnál standardizált voxelegységben), szög radiánban.

| modell | fa R² | fa MAE (a hálóhoz) | háló MAE | fa az igazságra, MAE | legfontosabb jellemzők | PySR-képlet | PySR R² |
|---|---|---|---|---|---|---|---|
| segmentation_absolute | 0.632 | 0.1357 | 0.1955 | 0.1309 | n_hits, n_neighbours, r_to_centroid | `0.6973*exp(-2.44105969979881*n_hits**2/(n_hits*(0.8761799 - 277.676730482776*E_voxel) + 1.90458603490944*n_neighbours + 14.4938625807154*r_to_centroid)**2)` | 0.590 |
| segmentation_trans | 0.472 | 0.2139 | 0.2129 | 0.1086 | n_hits, E_voxel, depth_from_first | `1.274*n_hits*exp(-0.565880360396918*n_hits)` | 0.329 |
| segmentation_local | 0.664 | 0.1338 | 0.1297 | 0.02474 | max_hit_frac, E_voxel, r_to_centroid | `0.847/n_hits` | 0.422 |
| angle_absolute | 0.995 | 0.008639 | 0.0004584 | 0.008657 | centroid_theta | `1.0*centroid_theta` | 1.000 |
| angle_trans | 0.972 | 0.01792 | 0.009667 | 0.02066 | centroid_theta, rms_z | `0.008772*rms_z*(0.3466*centroid_theta**0.5 - 0.2848) + 0.599` | 0.954 |
| angle_local | 0.707 | 0.05546 | 0.001851 | 0.05525 | n_hits, n_voxels, rms_z | `log(exp(1.02516625988995*n_voxels/(n_hits*(0.0474579641338274*n_hits + 3.0132911)**(1/4))))**2` | 0.661 |
| energy_absolute | 0.729 | 0.4316 | 4.621 | 4.587 | E_sum, max_hit_frac | `61.67*(E_sum*max_hit_frac)**0.5 + 7.114` | 0.653 |
| energy_trans | 0.624 | 0.62 | 4.599 | 4.596 | E_sum, n_voxels, max_hit_frac | `48.84*E_sum + 8.299` | 0.385 |
| energy_local | 0.218 | 2.531 | 3.511 | 4.388 | E_sum, centroid_r, rms_r | `48.84*E_sum - 0.1586*rms_r + 11.78` | 0.104 |