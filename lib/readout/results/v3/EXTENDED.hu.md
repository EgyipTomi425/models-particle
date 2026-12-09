[English](EXTENDED.md) | **Magyar**

# A v3 kiegészítő ábrái

Kiegészítés a [`lib/readout/README.hu.md`](../../README.hu.md) v3 szakaszához: a 3D detektornézetek, a slot attention,
az előjeles Shap-CAM-profilok, valamint a pion és az elektron ábrái. Végig a teszthalmazon.

## A Shap-CAM 3D detektornézetei (proton)

Hat mélységi szelet; minden pont egy cella, színe az előjeles, eseményenként skálázott Shap-CAM-értékének átlaga az
eseményeken. Feladatonként az első ábra ugyanezen események leadott energiája.

**szegmentáció (döntöttség), 300 tesztpár**

![energia](figures/3d_proton_seg_energy.png)
![60 réteg](figures/3d_proton_seg_60.png)
![hw#1 (13)](figures/3d_proton_seg_hw1.png)
![ePIC 7](figures/3d_proton_seg_epic7.png)
![5/10/15 (7)](figures/3d_proton_seg_f7.png)

**impulzus, 150 tesztzápor**

![energia](figures/3d_proton_energy_energy.png)
![60 réteg](figures/3d_proton_energy_60.png)
![hw#1 (13)](figures/3d_proton_energy_hw1.png)
![ePIC 7](figures/3d_proton_energy_epic7.png)
![5/10/15 (7)](figures/3d_proton_energy_f7.png)

**polárszög, 150 tesztzápor**

![energia](figures/3d_proton_angle_energy.png)
![60 réteg](figures/3d_proton_angle_60.png)
![hw#1 (13)](figures/3d_proton_angle_hw1.png)
![ePIC 7](figures/3d_proton_angle_epic7.png)
![5/10/15 (7)](figures/3d_proton_angle_f7.png)

## A szegmentációs háló slot attentionje

Az `XYClsZNet` slot attentionnel végződik: mindhárom iterációban a két slot minden celláért versenyez (softmax a slotok
között), és a megnyert cellákból frissül; egy cella végső A-aránya a slotok utolsó állapotából adódik. Iterációnként, 512 véletlen proton tesztpáron (60 réteg, [`slots_stats_proton.md`](slots_stats_proton.md)):

| iteráció | energiarész a 0,05–0,95 közötti slot-0 arányú cellákban (átlag) | az esemény energiájából a 0-s slotnak jutó rész: 5 / 50 / 95 % |
|---|---|---|
| 1 | 7,5 % | 59,1 / 90,0 / 100,0 % |
| 2 | 13,1 % | 0,9 / 10,0 / 39,5 % |
| 3 | 17,7 % | 3,6 / 48,2 / 88,8 % |

Az esemény energiája iterációról iterációra jellemzően az egyik slotról a másikra kerül át: a 0-s slot részesedésének mediánja
az 1–3. iterációban 90 %, 10 % és 48 %, a 3. iterációban pedig eseményenként nagyon szór (az események középső 90
%-ában 4–89 %). A két slot között megosztott cellák energiarésze 7,5 %-ról 17,7 %-ra nő. Az alábbi példákban a két
zápor szétválása főleg a végső válaszban látszik. Három példapár (x–z vetület; sorok:
kiolvasások; oszlopok: a valódi A-arány, iterációnként az A zápor felé igazított slot aránya, ahogy a metrikákban, a
végső válasz):

![1. példa](figures/slots_proton_0.png)
![2. példa](figures/slots_proton_1.png)
![3. példa](figures/slots_proton_2.png)

## Előjeles Shap-CAM-profilok

Pozitív és negatív hozzájárulás rétegenként. Impulzusnál és szögnél az előjel ahhoz az alapállapothoz viszonyít, amely
egy hiányzó csatorna x–y jellemzőit az esemény átlagára cseréli, így ettől a választástól függ.

![szegmentáció](figures/signed_seg.png)
![impulzus](figures/signed_energy.png)
![polárszög](figures/signed_angle.png)

## Shap-CAM impulzusonként: pion és elektron

![impulzus, pion](figures/momentum_energy_pion.png)
![impulzus, elektron](figures/momentum_energy_electron.png)
![szegmentáció, pion](figures/momentum_seg_pion.png)
![szegmentáció, elektron](figures/momentum_seg_electron.png)
![szegmentáció: a 40–59. réteg részesedése](figures/back_seg.png)

## Szegmentációs példák: pion és elektron

Átfedési osztályonként az a tesztpár, amelynek a MAE_w60-a (60 réteg) az osztály mediánja.

![pion 10 %](figures/seg_example_pion_10.png)
![pion 30 %](figures/seg_example_pion_30.png)
![pion 40+ %](figures/seg_example_pion_40.png)
![elektron 10 %](figures/seg_example_electron_10.png)
![elektron 30 %](figures/seg_example_electron_30.png)
![elektron 40+ %](figures/seg_example_electron_40.png)
