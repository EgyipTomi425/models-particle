**English** | [Magyar](EXTENDED.hu.md)

# v3 extended figures

Supplements to the v3 section of [`lib/readout/README.md`](../../README.md): the 3D detector views, the slot attention,
the signed Shap-CAM profiles and the pion and electron figures. Test split throughout.

## 3D detector views of the Shap-CAM (proton)

Six depth slices; every point is a cell, coloured by the mean of its signed, per-event scaled Shap-CAM value over the
events. The text in these figures is in Hungarian (the shared detector-view module): *szelet* = slice, *pont* = points,
*döntöttség* = decisiveness. The first figure of each task shows the deposited energy of the same events.

**segmentation (decisiveness), 300 test pairs**

![energy](figures/3d_proton_seg_energy.png)
![60 layers](figures/3d_proton_seg_60.png)
![hw#1 (13)](figures/3d_proton_seg_hw1.png)
![ePIC 7](figures/3d_proton_seg_epic7.png)
![5/10/15 (7)](figures/3d_proton_seg_f7.png)

**momentum, 150 test showers**

![energy](figures/3d_proton_energy_energy.png)
![60 layers](figures/3d_proton_energy_60.png)
![hw#1 (13)](figures/3d_proton_energy_hw1.png)
![ePIC 7](figures/3d_proton_energy_epic7.png)
![5/10/15 (7)](figures/3d_proton_energy_f7.png)

**polar angle, 150 test showers**

![energy](figures/3d_proton_angle_energy.png)
![60 layers](figures/3d_proton_angle_60.png)
![hw#1 (13)](figures/3d_proton_angle_hw1.png)
![ePIC 7](figures/3d_proton_angle_epic7.png)
![5/10/15 (7)](figures/3d_proton_angle_f7.png)

## Slot attention of the segmentation network

`XYClsZNet` ends with slot attention: in each of three iterations the two slots compete for every cell (a softmax over
the slots) and are updated from the cells they won; a cell's final A share comes from the slots' last state. Per iteration, on 512 random proton test pairs (60 layers, [`slots_stats_proton.md`](slots_stats_proton.md)):

| iteration | energy share in cells with a slot-0 share of 0.05–0.95 (mean) | event energy given to slot 0: 5 / 50 / 95 % |
|---|---|---|
| 1 | 7.5 % | 59.1 / 90.0 / 100.0 % |
| 2 | 13.1 % | 0.9 / 10.0 / 39.5 % |
| 3 | 17.7 % | 3.6 / 48.2 / 88.8 % |

The event's energy tends to move from one slot to the other between the iterations: the median share of slot 0 is
90 %, 10 % and 48 % in iterations 1–3, and in iteration 3 it varies widely between events (4–89 % for the middle 90 %).
The energy share of the cells split between the slots grows from 7.5 % to 17.7 %. In the examples below the split
between the two showers shows mainly in the final answer. Three example pairs (x–z
projection; rows: readouts; columns: the true A share, after each iteration the share of the slot oriented to shower A
as in the metrics, the final answer):

![example 1](figures/slots_proton_0.png)
![example 2](figures/slots_proton_1.png)
![example 3](figures/slots_proton_2.png)

## Signed Shap-CAM profiles

Positive and negative contributions per layer. For momentum and angle the sign is relative to the baseline that
replaces an absent channel's x–y features by the event mean, so it depends on that choice.

![segmentation](figures/signed_seg.png)
![momentum](figures/signed_energy.png)
![polar angle](figures/signed_angle.png)

## Shap-CAM by momentum: pion and electron

![momentum, pion](figures/momentum_energy_pion.png)
![momentum, electron](figures/momentum_energy_electron.png)
![segmentation, pion](figures/momentum_seg_pion.png)
![segmentation, electron](figures/momentum_seg_electron.png)
![segmentation: the share of layers 40–59](figures/back_seg.png)

## Segmentation examples: pion and electron

The test pair with the median MAE_w60 (60 layers) of each overlap class.

![pion 10 %](figures/seg_example_pion_10.png)
![pion 30 %](figures/seg_example_pion_30.png)
![pion 40+ %](figures/seg_example_pion_40.png)
![electron 10 %](figures/seg_example_electron_10.png)
![electron 30 %](figures/seg_example_electron_30.png)
![electron 40+ %](figures/seg_example_electron_40.png)
