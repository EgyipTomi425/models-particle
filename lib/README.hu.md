[English](README.md) | **Magyar**

# lib — kaloriméteres modellek (3 feladat × 3 koordináta-rendszer)

| feladat | modell | kimenet |
|---|---|---|
| `segmentation` | FractionResUNet3D + hit-kódoló | voxelenkénti A energiafrakció a kombinált A+B eseményben |
| `angle` | AngleCNN3D | részecskénkénti beesési szög θ |
| `energy` | ParticleCNNTransformer + hit-kódoló | részecskénkénti impulzus (GeV) |

## Koordináta-rendszerek (`common/coords.py`)

- `absolute`: x, y, z.
- `trans`: csak eltolás; a zápor kezdőpontja az origóba kerül.
- `local`: eltolás + forgatás; z' a beesési irány mentén fut, ehhez a valódi szög kell.

Mind a 9 (feladat, koordináta) párhoz tartozik lepárlás: szurrogát döntési fa és PySR-képlet
fizikai egységekben (`distill/`). A bemenet 32³-as voxelrács (±3σ ablak a modell saját
koordinátáiban). A fizikai voxelméret részecskénként és keretenként eltér: például a
müon energiamodell transzverzális felbontása abszolútban 237 mm, transzláltban
34,7 mm, lokálisban 5,48 mm. Az azonos rácsméret nem jelent azonos fizikai
felbontást. Az ablakon kívüli hiteket a kód a szélső voxelbe szorítja, nem törli.

## Architektúra röviden

- **Szélesség és paraméterszám:**
  - szegmentáció: 32/80/160 csatorna; transzlált és lokális keretben részecske-lekérdezéses
    fejjel, 5,90 M paraméter, abszolútban anélkül, 5,66 M;
  - szög: 40/80/160 csatorna, 4,72 M;
  - energia: CNN 56 (BatchNorm, az EMA-súlyokhoz újraszámolt statisztikával), transformer
    d = 288, skálánként 4³ token, 5,02 M.
  A rácsméret a checkpointban tárolódik.
- **Részecske-lekérdezéses fej (szegmentáció, `model.ParticleQueryHead`, transzlált és lokális
  keretben):**
  - két felcserélhető lekérdezés olvassa keresztfigyelemmel a háló két belső, fél és negyed
    felbontású jellemzőtérképét;
  - a skalárszorzatuk a voxelbeágyazással egy kis kapun át adódik a U-Net voxel-logitjához;
  - a voxel sorsáról így a két zápor globális képe alapján dönt (Mask2Former, Slot Attention,
    deep clustering).
- **Időcsatorna (szög):** a részecske első voxeléhez mért idő; a zápor a beesés irányában
  halad, így az idő iránya a szög második hordozója.
- **Hit-kódoló:** `common/layers.py: VoxelHitEncoder`, PointNet/PVCNN-elvű. Voxelenként a
  legnagyobb energiájú hiteket egy közös MLP kódolja, majd átlag- és max-pooling következik.
  A slotok száma abszolútban 16, transzlált és lokális keretben 4. 32³-on egy voxelre
  átlagosan 5,1, illetve 1,4 hit jut; a 99. percentilis 31, illetve 3.
  - szegmentáció: energia, xy-sugár a voxelen belül, z-eltolás;
  - energia: ugyanezek, plusz a zápor első hitjéhez mért idő (software compensation).
- **Szimmetria:** az augmentáció és a TTA a koordináta-rendszer valódi szimmetriáit használja.
  Abszolútban és transzlált keretben ez D4, lokálisban csak az y' tükrözés.
- **Adatút:** az adat a GPU-n van, DataLoader nincs. A foglalt voxelek eseményenként
  CSR-sorokban állnak (`common/voxels.py: SparseVoxels`, szegmentációnál `VoxelTable`). A
  sűrű 32³-as bemenet csak batchenként, a GPU-n épül fel (`LazyBatch`).
- **Magyarázatok:**
  - Grad-CAM;
  - Shap-CAM a szegmentációnál egzakt, a szögmodellnél a foglalt voxeleken fut.
    Az energiamodellnél 4×4×4-es voxelblokkok a játékosok, és egy blokk φ-je a voxelek
    energiája szerint oszlik szét; a φ-k összege így továbbra is p − p_alap.
- **Split:** forrászápor szerint csoportos (`common/splits.py`); egyetlen forrászápor sem kerülhet
  egyszerre a tanító és a validációs halmazba.
- A döntések háttere: `docs/literature.md`.

Az `energy` név ellenére a célváltozó a beeső **impulzus**, `p` (GeV/c),
nem a teljes vagy kinetikus energia. A korábbi táblák „GeV” jelölése az
impulzushibára természetes egységrendszerben értendő; `E_sum` detektált energia GeV-ben.

## Eredmények (2026-09-24)

Beállítás:
- 32³-as bemenet, 8 epoch, egy H200 GPU;
- forrászápor szerint csoportos validáció: 4 065 kombinált esemény, azaz 8 130 részecske;
- a részletes táblák és ábrák: `scripts/vizualizations/summary.md` és `evaluation/`.

### Pontosság (validáció)

| modell | paraméter | fő metrika | TTA-val | további |
|---|---|---|---|---|
| `segmentation_absolute` | 5 661 932 | E-súlyozott MAE 0,1263 | 0,1273 | átfedés-mag MAE 0,248 |
| `segmentation_trans` | 5 900 429 | E-súlyozott MAE 0,2135 | 0,2120 | átfedés-mag MAE 0,233 |
| `segmentation_local` | 5 900 429 | E-súlyozott MAE 0,2277 | 0,2288 | átfedés-mag MAE 0,233 |
| `angle_absolute` | 4 722 922 | MAE 1,96 mrad | 1,93 mrad | RMSE 6,8 mrad, bias −0,1 mrad |
| `angle_trans` | 4 722 922 | MAE 63,6 mrad | 62,7 mrad | RMSE 92,5 mrad, bias +11,9 mrad |
| `angle_local` | 4 722 922 | MAE 16,7 mrad | 16,3 mrad | RMSE 34,1 mrad, bias +0,6 mrad |
| `energy_absolute` | 5 022 743 | MAE 1,177 GeV | 1,145 GeV | RMSE 2,02 GeV, R² 0,879 |
| `energy_trans` | 5 022 743 | MAE 1,130 GeV | 1,113 GeV | RMSE 2,11 GeV, R² 0,867 |
| `energy_local` | 5 022 743 | MAE 1,074 GeV | 1,065 GeV | RMSE 1,89 GeV, R² 0,893 |

### Hitszintű validáció átfedési binenként

| modell | összes | 0 % | 10 % | 20 % | 30 % | 40–100 % |
|---|---|---|---|---|---|---|
| `segmentation_absolute` (E-MAE) | 0,127 | 0,014 | 0,101 | 0,285 | 0,213 | 0,163 |
| `segmentation_trans` (E-MAE) | 0,214 | 0,154 | 0,221 | 0,275 | 0,252 | 0,207 |
| `segmentation_local` (E-MAE) | 0,229 | 0,197 | 0,227 | 0,278 | 0,238 | 0,183 |
| `angle_absolute` (mrad) | 1,93 | 2,28 | 1,98 | 1,35 | 1,91 | 2,40 |
| `angle_trans` (mrad) | 63,2 | 63,7 | 65,1 | 50,9 | 64,6 | 118,9 |
| `angle_local` (mrad) | 16,0 | 18,5 | 13,2 | 8,1 | 29,9 | 52,6 |
| `energy_absolute` (GeV) | 1,18 | 1,21 | 1,03 | 1,18 | 1,61 | 1,74 |
| `energy_trans` (GeV) | 1,14 | 1,12 | 0,94 | 1,08 | 1,87 | 2,37 |
| `energy_local` (GeV) | 1,08 | 1,09 | 0,93 | 1,05 | 1,63 | 1,74 |
| exportban kiértékelt események | 4 054 | 1 297 | 1 384 | 1 002 | 204 | 167 |

### Lepárlás (szurrogát fa, mélység 4, és PySR)

A fa R²-ét a validációs eseményeken mérjük a háló saját predikcióihoz. A „fa az igazságra”
egy **külön**, azonos beállítású, közvetlenül az igazságra tanított fa; nem a
lepárolt fa igazsághoz mért hibája, és nem bizonyított kapacitáskorlát.
Szegmentációnál a lepárlás célja `d = |2f_A − 1|`, metrikája súlyozatlan
voxel-MAE; a fő metrika ehelyett az `f_A` energiával súlyozott arányhibája.

| modell | fa R² a hálóhoz | fa R² az igazságra | legfontosabb jellemzők | PySR-képlet (fizikai egységben) | PySR R² |
|---|---|---|---|---|---|
| `segmentation_absolute` | 0,161 | 0,213 | r a súlyponttól, voxelszám, z | 0,047·√voxelszám | ≈ 0 |
| `segmentation_trans` | 0,078 | 0,741 | szórás, szomszéd-E, mélység | (nem ad érdemi képletet) | < 0 |
| `segmentation_local` | 0,092 | 0,415 | z, E-hányad, szomszédok | (nem ad érdemi képletet) | 0,08 |
| `angle_absolute` | 0,991 | 0,990 | súlypont θ | θ ≈ 1,008 · θ_súlypont | 0,996 |
| `angle_trans` | 0,303 | 0,171 | rms_z, rms_r, súlypont θ | — | 0,06 |
| `angle_local` | 0,133 | 0,122 | rms_z, első réteg, rms_r | — | ≈ 0 |
| `energy_absolute` | 0,902 | 0,821 | E_sum, hitszám, súlypont r | p ≈ 29,5 · E_sum + 0,0024 · r | 0,81 |
| `energy_trans` | 0,832 | 0,730 | E_sum, hitszám, rms_r | p ≈ 26,1 · √E_sum | 0,80 |
| `energy_local` | 0,814 | 0,728 | E_sum, hitszám, rms_z | p ≈ 26,2 · √E_sum | 0,77 |

### Sebesség (H200, csak a háló előre-futása, vegyes pontosság, TTA nélkül)

| modell | feldolgozás |
|---|---|
| szegmentáció | ~1 050 kombinált esemény/s (a lekérdezés-fej ~3 %-ot lassít) |
| szög | ~980 részecske/s |
| energia | ~6 800 részecske/s |

A TTA ezt abszolút és transzlált keretben 8-cal, lokálisban 2-vel osztja. A Grad-CAM és a Shap-CAM
lassabb: a szegmentáció ~30, a szög ~20–40, az energia ~30 esemény/s-mal fut egyedül a GPU-n.

### Értelmezés és korlátok

- **Bemenet:** csak a szegmentáció kapja a kombinált (A+B) eseményt. A szög- és az
  energiamodell részecskénként külön kapja a hiteket, a valódi címke (`particle_origin`) szerint
  szétválasztva; a mindkét részecske által eltalált cellák energiáját a forrásfájl alapján
  bontjuk A- és B-részre (`common/shared_hits.py`). A bemenetükben tehát nincs átfedés: a
  pontosságuk tökéletes szegmentációt feltételez, egy szegmentáció → szög/energia láncban a
  szegmentáció hibája ehhez hozzáadódna. Az átfedési binek közti eltérésük a binek
  összetételéből jön.
- **Energia:** a 40–100 %-os átfedési binben
  a részecskék kis impulzusúak (átlag ≈ 3,2 GeV), és szinte semmit nem raknak le (~8 MeV); a 30 %-os binben is az átlagosnál
  lágyabbak (átlag ≈ 7,9 GeV, ≈ 0,12 GeV lerakott energia). A nagyobb
  hiba összefügghet az információszegény bemenettel és a minta összetételével;
  a modellhibát ez önmagában nem zárja ki.
- **Szög:**
  - Abszolút keretben 1,9 mrad. A háló lényegében a súlypont polárszögét finomítja (a
    PySR-képlet szerint θ ≈ 1,008 · θ_súlypont).
  - A lokális keret a valódi beesési szöggel forgat, ezért a ~16 mrad nem valódi mérési
    pontosság: a szög a rétegek dőléséből kiolvasható.
  - A transzlált keret ~63 mrad: a becsapódási pont nélkül csak a zápor alakjára és idejére
    támaszkodhat. A hiba azonban a modell és az előfeldolgozás hatását is tartalmazza.
- **Szegmentáció:**
  - A háló bizonytalankodik. Az energiasúlyozott |2f − 1| a predikcióban 0,69 / 0,74 / 0,74
    (abszolút / transzlált / lokális), az igazságban 0,86 / 0,95 / 0,94. A 0,3–0,7 közti sávba a
    háló az energia 31 / 19 / 18 %-át teszi, az igazság csak 11 / 4 / 4 %-át.
  - A transzlált és a lokális keret részecskénként definiált, vagyis a szegmentálandó címkét
    használja, és egymásra helyezi a záporok kezdőpontját. Ez befolyásolhatja a
    nem átfedő események hibáját is, de önmagában nem magyarázza annak értékét.
    Javaslat: eseményszintű keret
    (lásd `docs/literature.md`, „Feltárt gondok”).
- **Lepárlás:** a szög (abszolút) és az energia döntéseit néhány fizikai mennyiség jól leírja (fa
  R² 0,81–0,99); a szegmentáció voxelenkénti döntöttségét gyengén (R² 0,08–0,16).

## Új részecske-adathalmazok és eredmények

Az elektron- és pion-adathalmazokat a generátor új, explicit
`source_event_A/source_event_B` oszlopaival újrageneráltuk. A müonhoz, elektronhoz és pionhoz egyaránt
20 000 kombinált esemény, mindhárom koordinátarendszer és mind a 9 modell elkészült.
Az eredmények forrászápor szerint csoportos validációból származnak (4 000 validációs
kombinált esemény), a lepárlás pedig mélység-4 döntési fával és PySR szimbolikus
regresszióval futott.

| részecske | kombinált CSV sor | modell-output CSV (helyi, nem kerül fel) | checkpointok |
|---|---:|---|---:|
| müon | 2 000 000 körül | `scripts/csv_muon/muon_hits_with_model_outputs.csv` | 9 |
| elektron | 5 440 515 | `scripts/csv_electron/electron_hits_with_model_outputs.csv` | 9 |
| pion | 21 278 865 | `scripts/csv_pion/pion_hits_with_model_outputs.csv` | 9 |

A kombinált adathalmazok (`<részecske>_standalone_N20000_M0_20GeV_reg_2combined_s1_v3_coords.csv`) az egyrészecskés fájlokból a `cpp/`
C++-építővel készültek: `combined_dataset_builder --input <részecske>_standalone_N100000_M0_20GeV_reg_balanced_s1_v3.csv
--output <…>_2combined_s1_v3_coords.csv --seed 42 --sample-per-bin 5000 --zero-samples 5000 --max-combined-events 20000`; a
felhasznált fájlok SHA-256-ja a `docs/data.sha256`-ban van.

Az alábbi táblákban a validációs főmetrika és a döntési fa hálópredikcióhoz mért
fidelity R²-e szerepel. A szegmentáció metrikája energiasúlyozott MAE, a szögé
mrad, az energiáé GeV.

| részecske | modell | abszolút | transzlált | lokális |
|---|---|---:|---:|---:|
| müon | segmentation (MAE / tree R²) | 0,1086 / 0,6315 | 0,1212 / 0,4716 | 0,1047 / 0,6643 |
| müon | angle (MAE mrad / R²; tree R²) | 0,458 / 1,0000; 0,9953 | 9,667 / 0,9840; 0,9723 | 1,851 / 0,9953; 0,7070 |
| müon | energy (MAE GeV / R²; tree R²) | 4,621 / 0,0176; 0,7292 | 4,599 / 0,0276; 0,6235 | 3,511 / 0,3390; 0,2183 |
| elektron | segmentation (MAE / tree R²) | 0,1026 / 0,4778 | 0,0855 / 0,3707 | 0,0893 / 0,3693 |
| elektron | angle (MAE mrad / R²; tree R²) | 0,421 / 1,0000; 0,9957 | 21,617 / 0,9585; 0,7665 | 0,892 / 0,9988; 0,3716 |
| elektron | energy (MAE GeV / R²; tree R²) | 0,754 / 0,9354; 0,9247 | 0,671 / 0,9422; 0,9159 | 0,680 / 0,9454; 0,9176 |
| pion | segmentation (MAE / tree R²) | 0,1397 / 0,1730 | 0,1970 / 0,0701 | 0,2266 / 0,0788 |
| pion | angle (MAE mrad / R²; tree R²) | 1,888 / 0,9966; 0,9931 | 52,995 / 0,6969; 0,3836 | 14,078 / 0,9583; 0,1336 |
| pion | energy (MAE GeV / R²; tree R²) | 1,382 / 0,8265; 0,8709 | 1,358 / 0,8240; 0,7855 | 1,299 / 0,8303; 0,7790 |

### Hitszintű és részecskeszintű validáció átfedési binenként

Az értékek sorrendje: összes, 0%, 10%, 20%, 30%, 40--100% overlap bin.
Az alábbi szegmentációs sorok **hitszintű**, eseményenkénti energiával súlyozott
MAE-k. A szög- és energiasorok **részecske/zápor szintű** MAE-k: egy részecske
egy értéket kap, ezért ugyanazt a predikciót nem számoljuk bele külön minden
hitnél. Ez a helyes összehasonlítási egység a három feladat eltérő célja miatt.

| részecske/modell | összes | 0% | 10% | 20% | 30% | 40--100% |
|---|---:|---:|---:|---:|---:|---:|
| müon segmentation absolute | 0,1088 | 0,2374 | 0,1756 | 0,1216 | 0,1155 | 0,1048 |
| müon segmentation trans | 0,1215 | 0,1003 | 0,1433 | 0,1385 | 0,1255 | 0,1211 |
| müon segmentation local | 0,1050 | 0,1616 | 0,1276 | 0,1104 | 0,0857 | 0,1038 |
| müon angle absolute | 0,456 | 0,626 | 0,825 | 0,526 | 0,506 | 0,444 |
| müon angle trans | 9,675 | 15,579 | 22,028 | 14,899 | 9,832 | 9,235 |
| müon angle local | 1,848 | 2,448 | 3,193 | 1,556 | 1,478 | 1,825 |
| müon energy absolute | 4,619 | 4,656 | 4,943 | 4,926 | 4,723 | 4,605 |
| müon energy trans | 4,597 | 4,553 | 4,831 | 4,797 | 4,769 | 4,586 |
| müon energy local | 3,508 | 3,324 | 3,181 | 2,620 | 3,592 | 3,532 |
| elektron segmentation absolute | 0,1024 | 0,2203 | 0,1323 | 0,1126 | 0,1036 | 0,1002 |
| elektron segmentation trans | 0,0856 | 0,0928 | 0,1231 | 0,0857 | 0,0505 | 0,0854 |
| elektron segmentation local | 0,0895 | 0,1903 | 0,1202 | 0,0840 | 0,0822 | 0,0878 |
| elektron angle absolute | 0,420 | 0,609 | 0,765 | 0,480 | 0,497 | 0,410 |
| elektron angle trans | 21,624 | 29,994 | 41,277 | 28,079 | 25,715 | 21,079 |
| elektron angle local | 0,889 | 1,446 | 9,495 | 0,957 | 0,879 | 0,756 |
| elektron energy absolute | 0,750 | 0,745 | 0,829 | 0,670 | 0,639 | 0,751 |
| elektron energy trans | 0,668 | 0,706 | 1,045 | 0,590 | 0,596 | 0,664 |
| elektron energy local | 0,684 | 0,657 | 0,885 | 0,550 | 0,618 | 0,684 |
| pion segmentation absolute | 0,1402 | 0,0220 | 0,1322 | 0,2756 | 0,2096 | 0,1640 |
| pion segmentation trans | 0,1974 | 0,1343 | 0,1909 | 0,2525 | 0,2715 | 0,2582 |
| pion segmentation local | 0,2271 | 0,1861 | 0,2189 | 0,2718 | 0,2711 | 0,2518 |
| pion angle absolute | 1,887 | 2,487 | 1,668 | 1,208 | 2,045 | 2,872 |
| pion angle trans | 53,048 | 55,373 | 56,837 | 49,179 | 43,994 | 47,107 |
| pion angle local | 14,008 | 15,970 | 12,556 | 8,627 | 20,723 | 31,713 |
| pion energy absolute | 1,376 | 1,291 | 0,984 | 1,101 | 2,621 | 4,816 |
| pion energy trans | 1,352 | 1,297 | 0,942 | 1,048 | 2,624 | 4,838 |
| pion energy local | 1,293 | 1,227 | 0,895 | 0,997 | 2,511 | 4,882 |

A binenkénti mintaszámok az `A+B` sorok exportértékelésből történő elhagyása után:

| részecske | összes | 0% | 10% | 20% | 30% | 40–100% |
|---|---:|---:|---:|---:|---:|---:|
| müon | 3998 | 69 | 68 | 71 | 76 | 3714 |
| elektron | 3999 | 54 | 55 | 51 | 50 | 3789 |
| pion | 4000 | 1268 | 1270 | 974 | 361 | 127 |

A nyers validáció mindhárom esetben 4000 esemény: a filter müonnál két,
elektronnál egy nagy átfedésű eseményt hagy ki. Protonnál 4065-ből 4054 marad;
a nyers 40–100%-os csoport 178 esemény. Egyes A/B-részecskepredikciók akkor is
hiányozhatnak, ha az esemény megmarad. Az átfedési címke a források `cellID`
metszet/unió aránya, felfelé tíz százalékpontra kerekítve: a „40%” címke
már `(30%, 40%]` tényleges átfedést jelent. Ez nem azonos a voxelkeveredéssel.

### PySR-képletek

Ezek a PySR által választott, fizikai egységű képletek. A PySR R² a képlet
hűsége a háló saját validációs predikciójához; alacsony értéknél nem szabad
fizikai törvényként értelmezni. A szegmentáció képletei standardizált
voxeljellemzőket használnak.

| részecske | modell | képlet | R² |
|---|---|---|---:|
| müon | segmentation absolute | `0,6973 exp(-2,4411 n_hits²/(n_hits(0,8762-277,6767 E_voxel)+1,9046 n_neighbours+14,4939 r_to_centroid)²)` | 0,590 |
| müon | segmentation trans | `1,274 n_hits exp(-0,5659 n_hits)` | 0,329 |
| müon | segmentation local | `0,847/n_hits` | 0,422 |
| müon | angle absolute | `centroid_theta` | 1,000 |
| müon | angle trans | `0,008772 rms_z(0,3466 sqrt(centroid_theta)-0,2848)+0,599` | 0,954 |
| müon | angle local | `log(exp(1,0252 n_voxels/(n_hits(0,04746 n_hits+3,0133)^(1/4))))²` | 0,661 |
| müon | energy absolute | `61,67 sqrt(E_sum max_hit_frac)+7,114` | 0,653 |
| müon | energy trans | `48,84 E_sum+8,299` | 0,385 |
| müon | energy local | `48,84 E_sum-0,1586 rms_r+11,78` | 0,104 |
| elektron | segmentation absolute | `0,4749 max_hit_frac` | 0,245 |
| elektron | segmentation trans | `0,8134/n_hits` | 0,188 |
| elektron | segmentation local | `0,3453 sqrt(0,6322 n_neighbours+4,138)/n_hits` | 0,264 |
| elektron | angle absolute | `centroid_theta` | 1,000 |
| elektron | angle trans | `exp(-0,0389953 centroid_z/(0,0502829 centroid_r+2,3149))` | 0,689 |
| elektron | angle local | `1,156 sqrt(max_hit_frac)` | 0,141 |
| elektron | energy absolute | `25,97 E_sum+17,19 max_hit_frac` | 0,904 |
| elektron | energy trans | `25,74 E_sum+17,19 max_hit_frac` | 0,893 |
| elektron | energy local | `28,0 E_sum+11,16 centroid_theta` | 0,892 |
| pion | segmentation absolute | `exp(-1,9418/(0,8910 depth_from_first+0,01193 event_n_voxels+6,1700 r_to_centroid²))` | 0,126 |
| pion | segmentation trans | `sqrt((0,7209 exp(17,0997 neighbour_E_frac)-0,3786) exp(-17,0997 neighbour_E_frac-3,1614 sqrt(spread)))` | 0,059 |
| pion | segmentation local | `0,541(147,7 E_voxel_frac+1,616 dist_to_centroid/exp(1,3442 r_to_centroid)^0,5)^0,25` | 0,044 |
| pion | angle absolute | `1,006 centroid_theta` | 0,997 |
| pion | angle trans | `0,25 log(5,3424 centroid_theta+3,1745 early_frac+2,5294)` | 0,235 |
| pion | angle local | `0,6033-0,0009209 rms_z` | −0,024 |
| pion | energy absolute | `25,2 E_sum+6,713e-7 centroid_r²+1,947` | 0,770 |
| pion | energy trans | `23,66 sqrt(E_sum)` | 0,693 |
| pion | energy local | `23,99 sqrt(E_sum)` | 0,686 |

### Szögbecslés: képlet és neurális háló abszolút hibája

Az alábbi MAE-k a valódi beesési szöghöz viszonyított validációs hibák,
mrad-ban. A képlet MAE-je közvetlenül a PySR-képlet és az igaz szög között
mért hiba; a háló MAE-je a neurális háló és az igaz szög közötti hiba.

| részecske | koordinátarendszer | PySR-képlet MAE | neurális háló MAE |
|---|---|---:|---:|
| müon | abszolút | 0,87 mrad | 0,46 mrad |
| müon | transzlált | 24,25 mrad | 9,67 mrad |
| müon | lokális | 74,06 mrad | 1,85 mrad |
| elektron | abszolút | 0,61 mrad | 0,42 mrad |
| elektron | transzlált | 67,84 mrad | 21,62 mrad |
| elektron | lokális | 113,50 mrad | 0,89 mrad |
| pion | abszolút | 5,07 mrad | 1,89 mrad |
| pion | transzlált | 110,50 mrad | 53,00 mrad |
| pion | lokális | 120,99 mrad | 14,08 mrad |

Ez alapján az abszolút koordinátás PySR-képletek a leghasználhatóbbak; a
transzlált és lokális rendszerekben a neurális háló lényegesen pontosabb a
képletnél.

Megjegyzés: az elektron energiaképletei a leghasználhatóbbak (R²=0,892--0,904),
az abszolút szögképletek mindhárom részecskénél erősek. A müon energiája valódi
értékre gyenge (háló R²=0,018 abszolútban), ezért a képlet csak a háló
viselkedésének közelítése. A pion magas overlap binjeiben az energiahiba
2,5--4,9 GeV-re nő.

### Abszolút koordinátás impulzus-hiba 5, 10 és 15 GeV körül

Az alábbi értékek a teljes exportált modell-outputból, részecskénként és
eseményenként egyszer számolva készültek. Az „5 GeV” például a 4--6 GeV
közötti igaz értékeket jelenti; a hiba MAE, a zárójelben a mintaelemszám és
az átlagos előjelzett hiba szerepel. Ez nem csak a validációs subset.

| részecske | 5 GeV/c MAE | 10 GeV/c MAE | 15 GeV/c MAE |
|---|---:|---:|---:|
| müon | 5,495 (n=4178; bias +5,495) | 1,071 (n=4282; bias +0,671) | 4,261 (n=4377; bias -4,261) |
| elektron | 0,601 (n=1884; bias +0,420) | 0,706 (n=4822; bias +0,191) | 0,835 (n=6157; bias +0,079) |
| pion | 1,265 (n=2529; bias +0,907) | 1,305 (n=3863; bias +0,392) | 1,437 (n=5376; bias -0,212) |

Az audit során újraszámolt értékek; minden hiba GeV/c-ben. Egy megfigyelés egy
esemény–A/B szerep, nem egy hit; ugyanaz a forrászápor több eseményben szerepelhet.
Csak rendelkezésre álló predikciókat számolunk. A korábbi, nem reprodukálható
darabszámokat és hibákat ez a táblázat váltja fel.

### Lepárlási képletek és fő jellemzők

A PySR szimbolikus regresszió mindhárom új részecskére lefutott. A fenti
képlettábla a PySR-formulákat és a hálóhoz mért R²-t tartalmazza; az alábbi
tábla a protonos README-hez hasonlóan a mélység-4 fa R²-ét, a hálóhoz és az
igazsághoz mért hibáját, valamint a legfontosabb jellemzőket adja meg. Az utolsó
MAE-oszlop egy külön, igazságra tanított fához tartozik. Szegmentációnál itt
a döntöttség súlyozatlan voxelhibáját mérjük; a szöghibák rad-ban, az
impulzushibák GeV/c-ben szerepelnek. A lepárlás nem önálló fizikai törvény.
A modellrövidítések: szeg. = szegmentáció, imp. = impulzus; absz. = abszolút,
transz. = transzlált, lok. = lokális.

| modell | részecske | fa R² a hálóhoz | fa MAE a hálóhoz | háló MAE az igazsághoz | közvetlen fa MAE | legfontosabb jellemzők |
|---|---|---:|---:|---:|---:|---|
| szeg. absz. | müon | 0,632 | 0,1357 | 0,1955 | 0,1309 | n_hits, n_neighbours, r_to_centroid |
| szeg. transz. | müon | 0,472 | 0,2139 | 0,2129 | 0,1086 | n_hits, E_voxel, depth_from_first |
| szeg. lok. | müon | 0,664 | 0,1338 | 0,1297 | 0,0247 | max_hit_frac, E_voxel, r_to_centroid |
| szög absz. | müon | 0,995 | 0,0086 | 0,00046 | 0,0087 | centroid_theta |
| szög transz. | müon | 0,972 | 0,0179 | 0,00967 | 0,0207 | centroid_theta, rms_z |
| szög lok. | müon | 0,707 | 0,0555 | 0,00185 | 0,0553 | n_hits, n_voxels, rms_z |
| imp. absz. | müon | 0,729 | 0,4316 | 4,6214 | 4,5868 | E_sum, max_hit_frac |
| imp. transz. | müon | 0,624 | 0,6200 | 4,5990 | 4,5965 | E_sum, n_voxels, max_hit_frac |
| imp. lok. | müon | 0,218 | 2,5311 | 3,5115 | 4,3881 | E_sum, centroid_r, rms_r |
| szeg. absz. | elektron | 0,478 | 0,1369 | 0,4046 | 0,1145 | max_hit_frac, E_voxel_frac, depth_from_first |
| szeg. transz. | elektron | 0,371 | 0,1905 | 0,2022 | 0,0026 | spread, n_neighbours, r_to_centroid |
| szeg. lok. | elektron | 0,369 | 0,1961 | 0,2177 | 0,0109 | max_hit_frac, n_neighbours, dist_to_centroid |
| szög absz. | elektron | 0,996 | 0,0081 | 0,00042 | 0,0081 | centroid_theta |
| szög transz. | elektron | 0,766 | 0,0519 | 0,0216 | 0,0565 | centroid_theta, rms_z, rms_r |
| szög lok. | elektron | 0,372 | 0,0920 | 0,00089 | 0,0921 | z_first, early_frac, rms_z |
| imp. absz. | elektron | 0,925 | 0,7864 | 0,7539 | 1,1033 | E_sum, rms_z, centroid_z |
| imp. transz. | elektron | 0,916 | 0,8579 | 0,6708 | 1,1033 | E_sum, rms_z, centroid_z |
| imp. lok. | elektron | 0,918 | 0,8651 | 0,6803 | 1,0854 | E_sum, rms_z |
| szeg. absz. | pion | 0,173 | 0,2315 | 0,2498 | 0,0598 | r_to_centroid, event_n_voxels, neighbour_E_frac |
| szeg. transz. | pion | 0,070 | 0,2599 | 0,3483 | 0,0101 | neighbour_E_frac, spread, r_to_centroid |
| szeg. lok. | pion | 0,079 | 0,2524 | 0,4062 | 0,0200 | z, E_voxel_frac, r_to_centroid |
| szög absz. | pion | 0,993 | 0,0097 | 0,00189 | 0,0102 | centroid_theta |
| szög transz. | pion | 0,384 | 0,0797 | 0,0530 | 0,0965 | rms_z, centroid_theta, rms_r |
| szög lok. | pion | 0,134 | 0,1104 | 0,0141 | 0,1125 | rms_z, z_first, centroid_x |
| imp. absz. | pion | 0,871 | 1,3696 | 1,3822 | 1,9148 | E_sum, centroid_r, n_hits |
| imp. transz. | pion | 0,786 | 1,8722 | 1,3579 | 2,4177 | E_sum, n_hits, rms_r |
| imp. lok. | pion | 0,779 | 1,9095 | 1,2994 | 2,3611 | E_sum, rms_z, centroid_x |

Az `E_sum` a zápor összes detektált energiája, a `max_hit_frac` a legnagyobb
hit relatív részesedése; a többi jellemző jelentése a részecskénkénti
`distill/surrogate.json` és `evaluation/surrogates.md` fájlokban szerepel.

### TTA, magyarázatok és sebesség

A részecske-modellekhez ugyanaz a TTA-stratégia tartozik, mint a protonhoz:
abszolút és transzlált rendszerben a D4-szimmetria 8 transzformációja, lokális
rendszerben az y' tükrözés. A TTA a mentett validációs eredményekben külön
szerepel; a fő táblázat az egyszeri előre-futás eredményeit mutatja. A
Grad-CAM, Shap-CAM, koordinátarendszer-ábrák, overlap-ábrák és a modell-output
CSV mindhárom új részecskéhez elkészült.

Az új részecskékre külön H200 sebességmérés nem készült, ezért a protonos
sebességtáblázat számai nem másolhatók rájuk. A hálóarchitektúra, voxelrács,
TTA-szorzó és magyarázó eljárások azonban azonosak; az effektív sebességet a
hit- és voxel-sűrűség részecskénként befolyásolja.

### Értelmezés és korlátok részecskénként

- **Müon:** az abszolút szögmodell kiváló (0,458 mrad), de az energia
  visszaállítása gyenge (abszolút R²=0,018); a 5 és 15 GeV körüli nagy hibák
  a középtartomány felé húzó becslést mutatják. A szegmentáció fa-fidelityje
  0,472--0,664.
- **Elektron:** mindhárom energia-koordinátarendszer erős (R²=0,935--0,945),
  az abszolút szögmodell 0,421 mrad. A transzlált szöghiba 21,6 mrad; az abszolút becsapódási hely elvesztése
  lehetséges tényező, nem külön igazolt kizárólagos ok. A lokális szögkiugrás
  négy, szélsőségesen a voxelablakon kívülre kerülő részecskéhez kötődik.
- **Pion:** az abszolút szög 1,888 mrad, az energia R²-e 0,824--0,830.
  A 30--100%-os overlap binekben az energia MAE 2,5--4,9 GeV-re nő, a
  háló döntöttségének lepárlása pedig transzlált és lokális keretben gyenge
  (fa-fidelity R²=0,070 és 0,079); ez nem közvetlen szegmentációs pontosság.
- **Közös pipeline-korlát:** a szög- és energiamodellek a tényleges
  `particle_origin` szerinti, már szétválasztott részecske-hiteket kapják.
  Ezért ezek a pontosságok tökéletes szegmentációt feltételeznek; éles
  szegmentációs hibák esetén a láncolt végső teljesítmény rosszabb lesz.
- **Közös validáció:** a split forrásrészecske-csoportos, tanító/validációs forrásátfedés nélkül;
  mindegyik részecskénél 4 000 kombinált esemény validációs, a binbontásban
  pedig a táblázatban megadott eseményszámok szerepelnek.

Részletes metrikák, ábrák, `summary.json`, kiértékelés és lepárlási fájlok a
`scripts/vizualizations_muon/`, `scripts/vizualizations_electron/` és
`scripts/vizualizations_pion/` könyvtárakban találhatók.

## Alternatív lepárlási képletek: fizikai értelmezés (XAI)

Az alábbi válogatás a **négy részecske mind a 9 modelljének** megőrzött
`pysr.hall_of_fame` jelöltlistájából készült, új illesztés nélkül. Olyan
alternatívákat emelünk ki, amelyek geometriai, alak- vagy energialerakódási
függést jelenítenek meg a háló közelítésében; az algebrailag egyenértékű változatokat nem ismételjük.
A korábbi kiválasztás `model_selection="best"`: a pontosság és a komplexitás
kompromisszuma, **nem feltétlenül a legkisebb veszteségű képlet**
([PySR dokumentáció](https://pysr.ai/api#model-selection)).

**Jelölés és bizonyíték.** A képletekben szereplő összes bemeneti név itt a
`x / feature_scale[x]` skálázott változót jelenti, **átlaglevonás nélkül**;
a skála modellenként a `surrogate.json` fájlban van. Az együtthatókat
kerekítettük, a **C** a mentett `complexity`, amellyel a jelölt visszakereshető.
A kimenet szögnél rad, az „energia” feladatnál a háló becsült impulzusa GeV/c-ben.
Szegmentációnál a cél a háló **döntöttsége**, `d = |2 p_A − 1|` (itt `p_A` a predikált A-frakció), nem maga az
A-frakció: 0 az 50/50, 1 a teljesen egyértelmű hozzárendelés. E képletek
önmagukban nem mondják meg, melyik részecskéhez tartozik a voxel.

A jelöltek `loss` értéke a hálóhoz mért MSE a keresés legfeljebb 5000 tanítópontján;
csak azonos modellen belül hasonlítható össze. Az alternatívákhoz **nincs külön
elmentett validációs R²**, ezért a korábban kiválasztott képlet R²-ét nem
rendeljük hozzájuk. Az értelmezések a képlet alakjából és a jellemzők definícióiból
adódó hipotézisek, nem újonnan igazolt fizikai törvények.

A jellemzők olvasásához:

- `E_sum`: detektált összenergia; `n_hits`: hitmultiplicitás; `n_voxels`:
  foglalt voxelek száma egy részecskéhez, `event_n_voxels`: a kombinált eseményben.
- `centroid_theta`, `centroid_r`, `centroid_z`: energiasúlyozott súlypont
  polárszöge, tengelytől vett sugara és mélysége, a modell saját keretében.
  `rms_r`, `rms_z`: a súlypont körüli transzverzális és hosszirányú RMS-méret.
- `early_frac`: az első hittől számított 250 mm-es **z-ablak** energiahányada;
  nem időbeli hányad és nem közvetlen elektromágneses részarány.
- Szegmentációnál `n_hits` és `max_hit_frac` **voxelen belüli** hitszám és
  domináns hit energiahányada; szög/energia esetén részecskeszintűek.
  `spread`: voxelen belüli, energiasúlyozott transzverzális hit-szórás,
  voxelméretben; `n_neighbours`: foglalt szomszédok száma a 3×3×3 környezetben.
- `r_to_centroid`, `dist_to_centroid`: a kombinált esemény súlypontjától vett
  transzverzális, illetve térbeli távolság; `depth_from_first`: az első foglalt
  voxelhez mért z-mélység. A szegmentáció koordinátái már a PySR-skálázás előtt
  standardizált modellkoordináták, így a távolságok **nem mm-ben értendők**.

### Proton: energia, multiplicitás és záporalak

Forrás: `scripts/vizualizations/<modell>/distill/surrogate.json`.

- **Szegmentáció, abszolút (C8):**
  `d ≈ log(r_to_centroid + depth_from_first + event_n_voxels)/2.320692`.
  A döntöttség az eseményméret, a mélység és a súlyponttól vett távolság közös
  függvénye. Ez elkülönülő peremterületekre vagy eseményösszetételre utalhat;
  a kiválasztott képlet negatív validációs R²-e miatt csak gyenge mintázat.
- **Szegmentáció, transzlált (C5), lokális (C8):**
  `d ≈ 0.652706 − r_to_centroid/23.515028`, illetve
  `d ≈ exp(0.074503*(z − r_to_centroid) − 0.501046)`.
  Mindkettő radiális, a második mélységi változást is használ. Az előjel
  keretfüggő, tehát nem általános „perem = tisztább” szabály; transzláltban a
  kiválasztott, szingularitásra hajlamos képlet R²-e −2,05.
- **Szög, abszolút (C9):**
  `θ ≈ 0.148493*(centroid_theta + 0.048527/centroid_r − 0.075089)`.
  A súlypontszög mellé becsapódási helytől függő korrekció kerül.
  Ez detektorgeometriai kalibráció jelöltje; az `1/centroid_r` tag miatt a
  tengely közelében nem szabad extrapolálni.
- **Szög, transzlált (C5):** `θ ≈ 0.356315 + 0.059030*early_frac`.
  A rögzített z-ablakban maradó energia a pálya vetületével és a zápor
  fejlődésével is korrelálhat. Lokálisban nem emelünk ki új szögképletet:
  már a kiválasztott jelölt validációs R²-e is negatív.
- **Energia, abszolút (C9):**
  `p ≈ E_sum/0.277350 + 1.534320*centroid_r + n_hits`.
  Az energiaösszeg mellett külön multiplicitási és helyfüggő válasz jelenik
  meg: a háló nem pusztán az összenergiát kalibrálja.
- **Energia, transzlált (C8):**
  `p ≈ 10.621285*sqrt(E_sum) + early_frac − 2.548436`.
  A gyökös alapkalibrációt a korai lerakódás korrigálja. A gyökös alak a
  vizsgált mintára illesztett nemlinearitás, nem univerzális kalorimétertörvény.
- **Energia, lokális (C11):**
  `p ≈ 2*log(n_hits) + 2.896875*E_sum − rms_z + 9.308189`.
  A hitszám logaritmikus, csökkenő meredekségű korrekciót, a hosszanti kiterjedés levonást ad.
  Ez azonos látható energiánál is alakfüggő hálóválaszt jelez.

### Müon: nyomgeometria és az impulzusbecslés korlátja

Forrás: `scripts/vizualizations_muon/<modell>/distill/surrogate.json`.

- **Szegmentáció, abszolút (C6), transzlált (C4):**
  `d ≈ exp(−0.226949 − n_hits/max_hit_frac)`, illetve
  `d ≈ exp(−0.364817*n_hits)`.
  Több hithez kisebb döntöttség, domináns hithez nagyobb döntöttség társul:
  a voxelbeli zsúfoltság és energiakoncentráció a két fontos jel.
- **Szegmentáció, lokális (C11):**
  `d ≈ (2.111438/(n_hits + dist_to_centroid/exp(1.965943 + E_voxel)))²`.
  A súlyponttól távolabbi voxel bizonytalanabb; nagyobb voxelenergia ezt a
  távolsági hatást gyengíti. A kombinált esemény súlypontja nem egy nyom tengelye.
- **Szög, transzlált (C9):**
  `θ ≈ (rms_r + 1.404518)/(2.934365*(rms_z + 0.738635))`.
  Ez a legközvetlenebb geometriai alternatíva: közel egyenes, detektor-z-hez
  képest θ szögű nyomnál a **skálázatlan** `rms_r/rms_z ≈ tan(θ)`.
  A képlet konstansai és skálái empirikus korrekciók; a szélesség önmagában
  nem ad előjelet vagy azimutszöget.
- **Szög, lokális (C5):** `θ ≈ n_voxels/n_hits − 0.570518`.
  A foglalt voxelek/hitek aránya a nyom rácson való szétterülését méri.
  A valódi szöggel forgatott keretben ez rácsorientációs jel, nem független
  szögmérés. Abszolútban a további jelöltek főleg a már ismert súlypontszög
  apró kalibrációi, ezért nem soroljuk őket külön.
- **Energia, abszolút (C5):** `p ≈ max_hit_frac*E_sum + 8.984321`.
  Saját egységekben a szorzat a legerősebb hit energiájával arányos:
  `p ≈ 472.35*E_max + 8.9843` (energiák GeV-ben). A nagy konstans a háló
  középtartomány felé húzó becslését teszi láthatóvá.
- **Energia, transzlált (C7), lokális (C11):**
  `p ≈ E_sum/0.602577 − rms_z + 9.276157`, illetve
  `p ≈ 9.295559 + 1.970636*E_sum − 0.338343*rms_z*rms_r`.
  A jelöltekben a hosszabb, illetve szélesebb nyomhoz levonás tartozik.
  Abszolútban a háló R²-e 0,018, lokálisban viszont 0,339: a javulás valós
  validációs megfigyelés, de a valódi irány és a finomabb rács hatása nincs
  különválasztva. A lokális kiválasztott képlet hálóhoz mért R²-e csak 0,104;
  ebből nem következik igazolt szórási törvény vagy önálló mérési módszer. Ez összhangban van az áthaladó,
  közel minimumionizáló müon gyengén impulzusfüggő kaloriméterjelével
  ([PDG, 34.2 és 34.6](https://pdgweb.lbl.gov/2021/reviews/rpp2021-rev-passage-particles-matter.pdf)).

### Elektron: közös energiaskála és koncentrációkorrekció

Forrás: `scripts/vizualizations_electron/<modell>/distill/surrogate.json`.

- **Szegmentáció, abszolút (C8):**
  `d ≈ (1.148056 − sqrt(max_hit_frac))²*sqrt(n_hits)`.
  A koncentrációt és a multiplicitást együtt használja. Az U alakú függés
  nem jelent egyszerű „koncentráltabb = tisztább” szabályt: többféle
  voxelpopuláció összevonásának jele is lehet.
- **Szegmentáció, transzlált (C6), lokális (C8):**
  `d ≈ (n_neighbours + 8.108656)/n_hits²`, illetve
  `d ≈ 2.894772/(n_hits + (dist_to_centroid/2.479430)²)`.
  Az összefüggő szomszédság és a voxelbeli hitmultiplicitás külön szerepet kap;
  lokálisban az eseménysúlyponttól vett távolság is módosítja a döntöttséget.
- **Szög, transzlált (C3):** `θ ≈ 0.169613*centroid_theta`.
  Saját egységben `θ ≈ 0.9669*θ_súlypont`: az első réteghez képesti
  geometriai irány eltolás után is hordoz információt. Abszolútban az
  alternatívák lényegében a már kiválasztott súlypontszöget finomítják.
- **Szög, lokális (C3):** `θ ≈ 2.174377/rms_r`.
  Inverz szélességkorreláció, de a tanítási loss is alig jobb a konstansnál
  (0,02038 kontra 0,02143); nem erős fizikai bizonyíték. A valódi szöggel
  definiált keret korlátja itt is érvényes.
- **Energia, mindhárom keret (C3):**
  `p ≈ 4.839863*E_sum` / `4.840223*E_sum` / `4.846011*E_sum`
  (abszolút / transzlált / lokális).
  GeV-ben megadott `E_sum` mellett az együtthatók 31,13 / 31,14 / 31,17: szinte ugyanaz a
  kalorimetrikus alapkalibráció. Ez összhangban van az elektron elektromágneses
  záporának összegzett energiajelével; a 31 körüli tényező a konkrét detektor
  és minta kalibrációja ([PDG, 34.5](https://pdgweb.lbl.gov/2021/reviews/rpp2021-rev-passage-particles-matter.pdf)).
- **Energia, transzlált (C10):**
  `p ≈ 0.760617*(6.100302*E_sum − log(rms_z) + max_hit_frac)`.
  A képletben a többi változót rögzítve a hossz levonást, a koncentráció
  növekményt ad. Az igazságra végzett rugalmas feltételes kontrollban azonban
  a negatív hosszkapcsolat nem robusztus (r = −0,0129; 95%: [−0,0556; +0,0291]).
  A háló predikciójában gyenge negatív kapcsolat marad (r = −0,0614). Ezért
  a tagot a közelítés korrelált változóihoz kötjük, nem általános fizikai
  hossz–energia törvényhez vagy igazolt szivárgás-kompenzációhoz.
- **Energia, lokális (C7):**
  `p ≈ 4.322119*E_sum + 0.692678*max_hit_frac`.
  Itt is megjelenik az abszolút/transzlált kiválasztott képletek koncentrációs
  tagja. Emiatt a korábbi lokális képlet `centroid_theta` tagja nem tekinthető
  egyedüli fizikai magyarázatnak.

### Pion: a látható energia mellett topológia is számít

Forrás: `scripts/vizualizations_pion/<modell>/distill/surrogate.json`.

- **Szegmentáció, abszolút (C4), transzlált (C5), lokális (C5):**
  `d ≈ sqrt(event_n_voxels/5.283858)`,
  `d ≈ 1.811802/(spread + 2.891069)`, illetve
  `d ≈ 0.475910 + 0.039347*depth_from_first`.
  Eseményméret, voxelbeli szóródás és hosszanti fejlődés: három külön jel.
  A nagyobb hit-szórás kisebb döntöttséggel jár, ami keveredéssel is
  összefér, de egy széles zápor is okozhatja. A kiválasztott képletek
  0,044–0,126-os validációs R²-e miatt ezek csak gyenge szerkezeti hipotézisek.
- **Szög, abszolút (C7):**
  `θ ≈ 0.147298*centroid_theta − 0.00127027*E_sum`.
  A súlypontirányt az energialerakódás korrigálja; ez energiával változó
  záporalak vagy súlyponteltolódás nyoma lehet, oksági magyarázat nélkül.
- **Szög, transzlált (C5):** `θ ≈ 0.350433 + 0.063360*early_frac`.
  A korai z-ablak a pálya vetületére és a záporfejlődésre érzékeny proxy.
  Lokálisban nem választunk új fizikai szögmagyarázatot: a korábban
  kiválasztott képlet validációs R²-e −0,024.
- **Energia, abszolút (C3):** `p ≈ 6.188026*E_sum`.
  GeV-ben megadott `E_sum` mellett `p ≈ 37.66*E_sum`: egyszerű kalorimetrikus alapvonal,
  amelyhez a korábban kiválasztott képlet helyfüggő korrekciót is ad.
  Ez a 37,66 nem hasonlítható közvetlenül a proton többtagú képletének
  29,5-ös szorzójához; az azonos alakú kontrollt alább adjuk meg.
- **Energia, transzlált (C9):**
  `p ≈ 3.534697*E_sum + n_hits + early_frac + 2.186136`.
  Külön megjelenik a látható energia, a multiplicitás és a korai lerakódás.
  Ez a hadronzápor alakfüggő hálóválaszának értelmezhető jelöltje;
  a korai hányad nem az elektromágneses komponens közvetlen mérése.
- **Energia, lokális (C8):**
  `p ≈ 4.237514*E_sum + sqrt(centroid_theta) + 3.839994`.
  Az energiakalibráció mellé a lokális tengelyhez képesti súlyponteltérés
  kerül: aszimmetria- vagy geometriai válaszkorrekció lehet. A valódi szöggel
  létrehozott keret miatt ez nem bizonyít önálló rekonstruálhatóságot.

A szegmentációs közelítések kiléphetnek a [0, 1] tartományból, a reciprokos és
logaritmikus tagok pedig a bemeneti tartomány szélén instabilak lehetnek.
Az itt kiemelt alakok magyarázó jelöltek; a háló kiváltásához vagy a mért
fizikával való igazolásukhoz külön, igazságra mért validáció kellene.

### Az XAI-értelmezések ellenőrzése és korlátai (2026-11-08)

A megőrzött képletek mellett az eredeti adatokból kontrollokat is számoltunk;
a hálókat és checkpointokat nem módosítottuk. Az alábbi eredmények pontosítják,
mely összefüggés igazolt, és melyik marad hipotézis.

**Szegmentáció: külön cél, külön fa.** A fő metrika eseményenkénti,
energiával súlyozott `f_A`-hiba, a kedvezőbb teljes A/B-felcseréléssel. A lepárlás
az összes foglalt voxel súlyozatlan `|d_pred − d_true|` átlagát méri,
`d_true = |2f_A − 1|` mellett. Így az elektron abszolút 0,4046 és 0,1026
hibája nem ellentmondás. A közvetlen fa pedig nem a hálót utánzó fa:
elektron transzláltban az előbbi igazsághibája 0,002557, az utóbbié 0,196672.

Az összehasonlítás alapvonala a lepárlás 4000 tanítóeseményén választott
konstans medián, ugyanazon validációs voxelhalmazon mérve:

| Részecske | Keret | Konstans MAE | Közvetlen fa MAE | Lepárolt fa MAE |
|---|---|---:|---:|---:|
| proton | abszolút | 0,040222 | 0,058545 | 0,253993 |
| proton | transzlált | 0,017522 | 0,009064 | 0,400714 |
| proton | lokális | 0,017488 | 0,019981 | 0,430096 |
| müon | abszolút | 0,319571 | 0,130935 | 0,215480 |
| müon | transzlált | 0,209934 | 0,108560 | 0,258816 |
| müon | lokális | 0,115687 | 0,024740 | 0,139324 |
| elektron | abszolút | 0,260512 | 0,114502 | 0,401695 |
| elektron | transzlált | 0,032453 | 0,002557 | 0,196672 |
| elektron | lokális | 0,037922 | 0,010863 | 0,214281 |
| pion | abszolút | 0,042990 | 0,059808 | 0,286090 |
| pion | transzlált | 0,017666 | 0,010060 | 0,372867 |
| pion | lokális | 0,017406 | 0,019967 | 0,436222 |

Elektron transzláltban a valódi döntöttség átlaga 0,9675: a majdnem konstans
cél a kis hibát részben magyarázza, de a közvetlen fa még a konstansnál is
92%-kal jobb. Protonnál és pionnál abszolútban és lokálisban viszont a konstans
jobb a közvetlen fánál. A döntöttség nem tartalmaz A/B-azonosságot, ezért egyik
kis MAE sem bizonyít jobb teljes szegmentációt.

**Átfedés és alaphiba.** Müonnál a nyers validáció 92,9%-a, elektronnál
94,75%-a a 40–100%-os címkecsoportban van. Az abszolút keretben az állandó
`f_A = 0,5` becslés MAE-je 0%-os átfedésnél mindkettőre közel 0,5,
a nagy átfedésű csoportban azonban csak 0,1410, illetve 0,1817. A háló
megfelelő hibái 0,2374/0,1048 és 0,2203/0,1002: a nagy átfedés kisebb
nyers MAE-je részben a kevert cél eloszlásából következik. Az alapvonal a
filter előtti eseményeken készült. Müon abszolútban nincs ablakon kívüli hit;
elektron abszolút 0%-nál csak az energia 0,104%-a kerül kívülre, tehát az
ablak nem általános magyarázata ennek a hibasorrendnek.

**Elektron szögkiugrás.** A 10%-os binben 55 esemény és 110 részecske-előfordulás
van. A hiba mediánja 0,609 mrad, átlaga 9,495 mrad. Négy részecske — 297/A,
276/A, 503/A, 299/B — adja az abszolút hiba 84,0%-át; náluk az energia
99,718–99,988%-a a lokális ablakon kívülre kerül és szélső voxelekbe szorul.
A forgatás numerikusan helyes; a nagyon kis energiájú első réteghez kötött
origó és az ablakkezelés erős magyarázatjelölt. A négy elem nélkül 1,575 mrad
lenne az átlag, de ez csak érzékenységvizsgálat, nem javított teljesítmény.
Az origó/ablak megváltoztatásával végzett kontroll még szükséges.

**Müon: a lokális előny eredete részben nyitott.** A 100 000 eredeti forrásban
`corr(p, θ) = 0,00285`; kizárólag irányból tanított nemlineáris kontroll
validációs R²-e körülbelül 0,002. Ez nem magyarázza a lokális háló 0,339-es
R²-ét. Egyedi forrászáporokon azonos kis regresszorral az `E_sum` és hitszám
R²-e 0,0364; lokális RMS-ekkel 0,1225, saját pontfelhőből becsült PCA-alakkal
csak 0,0434. Van valódi irányhoz viszonyított alakjel, de ez nem bizonyítja,
hogy a háló többszörös szórásból méri az impulzust. A 237 / 34,7 / 5,48 mm-es
transzverzális voxelméret és a valódi irány használata összekeveredik;
azonos fizikai felbontás és becsült irány mellett kellene új kontroll.

**Proton–pion: közös kalibráció.** Azonos `1 ≤ p < 20` GeV/c tartományban,
egyedi forrászáporokkal, az eredeti csoportos felosztással és egyenlő súlyú
1 GeV/c-es binekkel, kizárólag tanítóadatokon illesztve:

| Igazságra illesztett alak | Proton | Pion |
|---|---|---|
| Origón átmenő | `p ≈ 41,606 E_sum` | `p ≈ 36,265 E_sum` |
| Szabad konstans tag | `p ≈ 29,886 E_sum + 3,838` | `p ≈ 26,419 E_sum + 3,643` |

Itt `E_sum` GeV-ben, `p` GeV/c-ben szerepel, **PySR-skálázás nélkül**.
Az 5–15 GeV/c tartományban is megmarad a sorrend. A közvetlen validációs
átlagos `E_sum/p` arány 5–10 között 0,02059/0,02460, 10–15 között
0,02281/0,02557 (proton/pion): ebben a mintában a proton látható hányada
kisebb. Az eltérő alakú eredeti képletek együtthatóinak összevetése félrevezető;
az inverz regresszió meredekségének reciproka sem közvetlen detektorválasz.
A kontrollok MAE-je körülbelül 2,12 GeV/c, ezért nem új ajánlott modellek.

**Elektron hosszkorrekció.** A `log(rms_z)` erősen korrelál a koncentrációval
(Spearman −0,636) és a valódi szöggel (−0,616). Az `E_sum`, `θ` és
`max_hit_frac` rugalmas spline-kontrollja után a valódi impulzus negatív
maradékkorrelációjának 95%-os intervalluma tartalmazza a nullát, míg a hálóénál
[−0,1030; −0,0183]. A hossz külön nemlineáris tagként kis javulást ad
(igazságra R² 0,9012 → 0,9045), de az általános negatív fizikai előjel nem
igazolt. A kontroll 6034 egyedi validációs forráson, 500 bootstrap-mintával
készült, rögzített tanítóillesztéssel; ez megfigyeléses kapcsolat, nem okság.

**Adatút és mérési alkalmazhatóság.** Az összevonás kulcsa a `cellID` mellett
a transzlált/lokális koordinátákat is tartalmazza. Így közös fizikai cellák
hozzájárulásai külön A és B sorokban maradhatnak: elektronnál 1 311 273 közös
esemény–cella mellett csak 10 `A+B` sor van, müonnál 574 995 mellett 6653.
A voxelenergia összeadódik, de a hitkódoló és a koncentráció/hitszám jellemzők
a szimulációban külön tárolt hozzájárulásokból információt kaphatnak. Ennek
hatása nincs kimérve. A transzlált keret részecskeazonosságot, a lokális valódi
irányt is használ. Ez mérési bemenethez képesti információtöbblet, nem azonos
a train/validáció közti forrásátfedéssel; utóbbit az ellenőrzés nem talált.
Az `A+B`-szűrés és a közös sorokra csak B-kimenetet tároló export miatt a
hiányzó részecskék egy része a CSV-ből nem állítható helyre.

A következő fizikai következtetések előtt cella szerinti összegzés, teljes
exportlefedés, azonos fizikai voxelméret és becsült irányú keretek kontrollja
szükséges. A képletek egyelőre a háló és az adott szimuláció értelmezhető
közelítései. A meglévő validáció auditja nem független végső teszt.

Az ellenőrzések [részletes számai](docs/audit-2026-11-08/results/) és
[reprodukciós kódja](docs/audit-2026-11-08/REPRODUCE.md) megmaradtak mellékletként.
Mind a 12 szegmentációs esetben egyezik az újraépített és mentett voxel-darabszám;
a CSV-ből számolt háló-döntöttséghiba eltérése legfeljebb 4,3×10⁻⁵. Az eredeti
modellek és eredményfájlok változatlanságát 114 fájl SHA-256 lenyomata igazolja.

## Záporalak – jobb 3D alak (a `report_hu.pdf` folytatása, 2026-11-17)

Ugyanaz az adat, felosztás és eseményenkénti NLL, mint a reportban; részletek, kód és eredmények:
[shape-form-particle](https://github.com/EgyipTomi425/shape-form-particle). Két új elem: (1) a zápor a detektorban a ferde belépési síkkal levágott forgástest
(az origó az első találati réteg); a vágás rögzített sablonja (× Ā) új paraméter nélkül javít; (2) új zárt formula: zápor (gamma- vagy
plató-mélységprofil × Gauss-mag + Cauchy-test + exponenciális udvar) + nyom a hatótávig (csillapítással, a többszörös szórás szerint
szélesedve) + csúcs a belépési pontban + folt a hatótáv végén + diffúz távoli udvar; 75–143 paraméter.

| részecske | baseline (report) | baseline × Ā (újraillesztve) | új formula | MLP (report / finomhangolt) | Δ új − baseline × Ā (teszt / független s2) | rés bezárva |
|---|---:|---:|---:|---:|---:|---:|
| elektron | 14,8479 | 14,8406 | 14,8167 | 14,8068 / 14,8067 | −0,0239 / −0,0236 | 70 % |
| pion | 18,1563 | 18,1420 | 18,1235 | 18,1221 / 18,1208 | −0,0186 / −0,0212 | 88 % |
| proton | 18,2536 | 18,2331 | 18,1940 | 18,1922 / 18,1898 | −0,0391 / −0,0409 | 90 % |
| müon | 16,0899 | 16,0846 | 16,0120 | 16,0046 / 16,0034 | −0,0726 / −0,0739 | 89 % |

Olvasás: NLL = eseményenként a lerakódások átlagos negatív log-valószínűsége (kisebb = jobb); Δ = páros különbség ugyanazokon az
eseményeken; „rés bezárva” = (régi − új) / (régi − háló), ahol régi = baseline × Ā, háló = a finomhangolt MLP, vagyis a régi képlet és a háló közti távolság hány %-át hozza be a formula.
Az adat az ePIC LFHCal önálló DD4hep-szimulációja (60 réteg 4 mm szcintillátor + 15,2 mm acél, előtte 40,4 mm acél).

- **Fizika:** a legnagyobb egyedi javulás a müon nyomának többszörös szórás szerinti szélesedése (illesztve c ≈ 74 mm, k ≈ 1,41;
  Highland erre a detektorra ≈ 62–63 mm, 1,35–1,41). Az elektron távoli udvara (~1 % energia) azonnali elektromágneses energia; a
  hadronok távoli energiájának fele–háromnegyede neutronoktól jön.
- **Mennyire írja le a záport:** az átlagos profil sugárirányban a hálóhoz közeli (müonnál jobb), mélységben a háló jobb, de
  hadronoknál (p ≥ 2 GeV) a formula eltérése csak ~1,5–2 %. A szimbolikus regresszió (PySR) ≤ 0,0025 nat-ot ad hozzá: a formula telítődött.
- **Szögfüggő kiegészítés – nem modellpredikció:** ha a beesési szöget bemenetként megadjuk, és 6–8 belépési paramétert a szöggel
  együtt az adatra illesztünk (empirikus korrekció), a 3D-likelihood müonnál −0,045, protonnál −0,008, pionnál −0,009, elektronnál
  −0,002 nat-tal javul. A végleges formula és a fenti számok szög nélküliek; a háló sem kap szöget.
- **Hiányzik:** a záporonkénti ingadozás (a formula átlag; hadronoknál 3 főkomponens a variancia csak ~40–50 %-a) és a 100 ns után
  érkező energia (hadronoknál legalább 3–5 %).
- **Alakok:** a report 98 %-os cseppje közel optimális; a szuper-tojás protonnál 3,5 %-kal, pionnál 3,8 %-kal kisebb, müonra ~38 L.

Képletek, illesztett értékek, fogalomtár: a [shape-form-particle](https://github.com/EgyipTomi425/shape-form-particle) README-je és részecskénkénti kártyái (`results/particles/<részecske>/formula.hu.md`).

## Szerkezet

```
registry.py        a 9 modell katalógusa (kulcs → checkpoint, kimeneti mappa, CSV-előtag)
runner.py          modellek építése, tanítás/betöltés, lépések, CSV-export, folytatás
evaluation.py      validáció átfedési binenként, lepárlás-összefoglaló
common/            koordináták, adathalmazok, split, A+B-szétválasztás, rétegek, batch-ek, ábrák
models/<feladat>/  config, data, model, loss, training, metrics, explain, plots, pipeline
distill/           szurrogát fák és PySR, fizikai jellemzők
ui/                UI-szerződés: manifest.json, admin-alapértelmezések (lásd ui/README.md)
readout/           a részecske-issue #3 kiolvasási csatornái: átfedési mérték, egzakt felosztások (readout/README.hu.md)
docs/              irodalom
scripts/           run_models.ipynb, run_all.py, smoke_test.py, ablations.py,
                   build_combined_coords.py; kimenetek: csv/ (CSV + manifest), vizualizations/
checkpoints/       <kulcs>.pth, a tanítás során jön létre (a kimenethez nem szükséges)
```

## Parancsok (a `scripts/` mappából)

```
python build_combined_coords.py        # a koordinátás 20k kombinált adathalmaz (egyszer kell)
python smoke_test.py                   # gyors végpontok közti teszt, 1 epoch, a valódi súlyok nem változnak
python run_all.py --train --surrogate --pysr --visualize --csv    # minden modell (8 epoch, 32³)
python run_all.py --models segmentation_trans --explain --csv     # egy modell kimenetei
python run_all.py --export-from ../cache/columns                  # félretett oszlopokból: CSV, kiértékelés, manifest
python ablations.py segmentation_no_hit_encoder segmentation_narrow   # kimenet: vizualizations/ablations/
python -m lib.ui.settings show         # admin-alapértelmezések (a repó gyökeréből)
```
