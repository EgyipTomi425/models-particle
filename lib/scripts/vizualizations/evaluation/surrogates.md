# Lepárlás: szurrogát döntési fák (mélység 4) és PySR-képletek

A hűség a háló saját predikcióihoz mért R² a validációs eseményeken. A „fa az igazságra” ugyanez a fa közvetlenül az igazságra illesztve, ez a fa kapacitásának korlátja. A PySR-képletek a jellemzők saját egységeiben vannak: energia GeV-ben, hossz mm-ben (a szegmentációnál standardizált voxelegységben), szög radiánban.

| modell | fa R² | fa MAE (a hálóhoz) | háló MAE | fa az igazságra, MAE | legfontosabb jellemzők | PySR-képlet | PySR R² |
|---|---|---|---|---|---|---|---|
| segmentation_absolute | 0.161 | 0.2246 | 0.2187 | 0.05855 | r_to_centroid, event_n_voxels, z | `0.04674*event_n_voxels**0.5` | -0.009 |
| segmentation_trans | 0.078 | 0.2661 | 0.3729 | 0.009064 | spread, neighbour_E_frac, depth_from_first | `4.241*max_hit_frac/(-0.9929*depth_from_first + 1.274*dist_to_centroid + 7.035*max_hit_frac + 4.993*spread)` | -2.053 |
| segmentation_local | 0.092 | 0.2468 | 0.402 | 0.01998 | z, E_voxel_frac, n_neighbours | `0.7288*exp((-0.00434934985604624*n_neighbours - 0.0641278394879338*r_to_centroid + 0.0452146784917168*z)/(132.872888651549*E_voxel_frac + 0.32626596))` | 0.079 |
| angle_absolute | 0.991 | 0.009961 | 0.001959 | 0.01024 | centroid_theta | `1.008*centroid_theta` | 0.996 |
| angle_trans | 0.303 | 0.07471 | 0.06355 | 0.09949 | rms_z, rms_r, centroid_theta | `log(exp(0.281460975678179*centroid_theta + 0.193694288347855*early_frac))**0.5` | 0.055 |
| angle_local | 0.133 | 0.1032 | 0.01667 | 0.1062 | rms_z, z_first, rms_r | `(0.004006*n_voxels*exp(-0.00400595951310375*n_voxels - 0.0132878870361564*rms_z) + 0.01361)**0.25` | -0.004 |
| energy_absolute | 0.902 | 1.266 | 1.177 | 1.71 | E_sum, n_hits, centroid_r | `29.53*E_sum + 0.002398*centroid_r` | 0.812 |
| energy_trans | 0.832 | 1.69 | 1.13 | 2.168 | E_sum, n_hits, rms_r | `26.12*E_sum**0.5` | 0.803 |
| energy_local | 0.814 | 1.777 | 1.074 | 2.158 | E_sum, n_hits, rms_z | `26.24*E_sum**0.5` | 0.770 |