[English](README.md) | **Magyar**

# Kiolvasási csatornák (részecske-issue #3), 1. lépés: az átfedési mérték

Mennyi energiát kever össze két átfedő zápor (A és B) energiájából egy kiolvasási cellán belül a 60 csemperéteg C
egybefüggő kiolvasási csatornára bontása. A mérés hálózat nélkül történik, a könyvtár kombinált A+B adathalmazain.

## Definíciók

- **Oszlop**: egy torony, azaz egy (x, y) keresztirányú hely. **Csatorna** c: az [a_c, a_{c+1}) rétegek. **Kiolvasási
  cella**: egy oszlop egy csatornában. A réteg indexét z-ből számoljuk (60 réteg 3662,4 mm-től, 20,5 mm-es lépéssel); a
  cellID-t nem használjuk.
- Az m. esemény **intervallumköltsége**: W_m(i, j) = Σ az oszlopokra min(E_A[i:j], E_B[i:j]) / E_tot,m.
- Egy P felosztás **átfedési mértéke**: O(P) = az események átlaga Σ_c W_m(a_c, a_{c+1}). Csatornánként összeadódik, így
  a 13 csatornás felosztások mind az 1 119 487 075 980 elemén vett optimumot dinamikus programozás egzaktul megtalálja.
- **O60**: minden réteg külön csatorna, azaz az egyes cellákban már meglévő keveredés. **O1**: minden réteg egy
  csatornában. **η** = (O − O60) / (O1 − O60) ∈ [0, 1] azt mutatja, a két véglet közötti keveredés mekkora részét
  okozza a felosztás.
- O(P) azt méri, mennyit kever egy felosztás. Nem korlát egy energiaarányokat becslő hálózatra.

## Adatok

A könyvtár `combined_20k_v3_coords` (p + p), `_pion`, `_electron` és `_muon` adathalmazai:
- 20 000 azonos típusú részecskepár, 0–20 GeV/c, a kiegyensúlyozott s1 v3 fájlokból.
- Lakatos Róbert párosítása szerint: cella-Jaccard átfedési osztályok, 0, ≤ 10, 10–20 és 20–30 %-nál 5000–5000 pár, a
  40 % fölöttiekből az összes.
- Minden lerakódás számít (nincs idővágás), ahogy a szegmentációs modell is kapja.
- A ritka A+B sorokat (A és B egy sorban) a forrásfájllal bontjuk. A kombinált fájl cellaenergiája megmarad, a
  forrásból csak az A:B arányt vesszük; a forrás energiái ≤ 1,1·10⁻⁶ relatív eltéréssel egyeznek vele.

## Eredmények (C = 13, ha nincs más jelölve; η, a kisebb a kevesebb keveredés)

| | p + p | π + π | e + e | μ + μ |
|---|---|---|---|---|
| O60 / O1 | 0,032 / 0,086 | 0,037 / 0,090 | 0,166 / 0,236 | 0,225 / 0,321 |
| optimum (egzakt) | **0,143** | **0,160** | **0,053** | **0,447** |
| szélességei elölről hátra | 1 1 2 1 1 2 2 2 2 3 3 6 34 | 2 2 1 1 1 1 1 2 2 2 3 5 37 | 1 ×10, 2, 2, 46 | 2 3 3 4 4 4 5 5 5 6 7 6 6 |
| optimum, szélesség ≤ 10 (A korlát) | 0,178 | 0,188 | 0,150 | 0,447 |
| optimum, szélesség 2/3/8 (B korlát) | 0,205 | 0,206 | 0,228 | 0,464 |
| egyenlő energiakvantilisek | 0,158 | 0,172 | 0,073 | 0,450 |
| közel egyenletes | 0,358 | 0,347 | 0,508 | 0,472 |
| ePIC `lfhcal.xml`, 8 szegmens (C = 8) | 0,399 | 0,396 | 0,536 | 0,621 |
| ePIC kiolvasás, 7 szegmens (C = 7) | 0,466 | 0,467 | 0,562 | 0,665 |
| az optimum η-jának bootstrap-szórása (500 ismétlés) | 0,0014 | 0,0019 | 0,0005 | 0,0015 |
| félminta: a másik fél optimumának η-vesztesége | 0,0025 | 0,0016 | 0,0000 | 0,0006 |
| felosztások az optimum 95 %-os bootstrap-résén belül | 98 | 17 | 1 | 516 |
| események közös oszlop nélkül | 23,2 % | 23,3 % | 1,3 % | 1,8 % |

- A B korlát optimuma p-nél, e-nél és μ-nél az elöl finom sorrend (2,2,2,2,3,3,3,3,8,8,8,8,8), π-nél
  (3,2,2,2,2,3,3,3,8,8,8,8,8).
- **Az optimum az eseménykeveréktől függ.** A p + p optimuma a másik három mintán η = 0,168 (π), 0,130 (e) és 0,559 (μ)
  értéket ad, a saját optimumuk 0,160, 0,053 és 0,447 (`results/comparison/cross_application.csv`).
- **D > 1000 mm nem garantálja, hogy nincs közös oszlop:** az ilyen p + p események közül 689 / 5262, a π + π
  események közül 561 / 5073 osztozik egyen. Az issue kontrollmintáját (ΔO = 0) ezért itt a „nincs közös oszlop”
  feltétel adja.

Adathalmazonkénti ábrák: `eta_vs_C.png` (optimum minden C-re), `layouts.png` (csatornák, átlagos hosszirányú profil,
rétegenkénti O60), `landscape13.png` (mind az 1,1·10¹² felosztás η-ja), `cut_stability.png` (az egyes vágások
bootstrap-gyakorisága).

## Ellenőrzések (mind a négy adathalmazon)

- **Dinamikus programozás a teljes felsorolással szemben**: 1200 véletlen költségvektor (L ≤ 14, szélességkorláttal is),
  és mind az 1 119 487 075 980 13 csatornás felosztás a GPU-n (`cuda/exhaustive.cu`, C++/CUDA program, amelyet az
  `exhaustive.py` CMake-kel fordít le; kb. 26 s adathalmazonként).
  A felsorolás minimuma és maximuma pontosan egyezik a dinamikus programozáséval.
- **B korlát**: a {2 ×4, 3 ×4, 8 ×5} szélességek mind a 90 090 sorrendje. A legjobb 7·10⁻¹⁸-on belül egyezik a
  korlátozott dinamikus programozással.
- **Két független út**:
  - az intervallumköltségekből számolt O60 és O1 ≤ 4·10⁻¹⁶-on belül egyezik a közvetlen cella- és oszlopösszegekkel;
  - a GPU-s prefixösszegek 300 eseményen ≤ 4·10⁻¹⁶-on belül egyeznek a CPU-s intervallumösszegekkel.
- **Eseményenként, 4000 véletlen felosztáson**: O60 ≤ O(P) ≤ O1, és egy csatorna finomítása soha nem növeli O-t, mindkettő
  2·10⁻¹⁶-on belül.
- **A közös oszlop nélküli események** W_m-je pontosan 0.

## Fájlok és futtatás

- `results/<adathalmaz>/`: `summary.json` (számok és ellenőrzések), `partitions.csv`, `W.csv` (az 1830
  intervallumköltség standard hibával), `cut_frequency.csv`, `landscape13.csv`, `overlap_classes.csv`, ábrák.
  `results/comparison/`: a keresztalkalmazási táblázat.
- `python lib/scripts/readout_study.py [--datasets ...]` mindent lefuttat; az eseményenkénti költségek a `lib/cache/`-be
  kerülnek. `python -m lib.readout.checks` a `partitions.py` kis ellenőrzéseit futtatja. Mindkettőt a repó gyökeréből kell
  indítani.
- **Még nincs benne:**
  - az issue hálózatos kiértékelése (modell a hurokban);
  - más eseménykeverékek (0–80 GeV/c, vegyes részecsketípusok);
  - hardverrészletek (a B korlát minden toronyra ugyanazt a felosztást feltételezi).

# 2. lépés: hálózatok a hurokban és más kritériumok

## A 2. lépés összefoglalója (amit a mérések mutatnak; a fizikai következtetések a csapatéi)

- **A háttérmérték optimuma az eseménykeveréktől függ.**
  - A kombinált fájlokon (0–20 GeV/c, kiegyensúlyozott átfedési osztályok) a felosztással befolyásolható rész 92 %-a a 20 és 30 %-os átfedési osztályból jön, és az optimum hátsó csatornája 34–37 réteges.
  - 0–80 GeV/c-n az optimális hátsó csatorna 13–19 rétegre rövidül.
  - A legfeljebb 15 rétegű csatornákkal vett optimum közel marad az optimumhoz, protonra és pionra is:
    - minden impulzustartományban η-ban 0,006-on belül;
    - minden 1 MIP-ig terjedő kiolvasási küszöbnél költségben 0,0006-on belül.
- **Szegmentációs hálózatok, proton párok, küszöb nélkül** (val_opt, és a teszthalmaz egyszer; 1–3 seed):
  - mind a 60 réteg: 0,1576 (teszten 0,1569);
  - a háttérmérték optimuma +0,0080-nal [+0,0035, +0,0126] magasabb (teszten +0,0076 [+0,0029, +0,0126]);
  - a közel egyenletes 0,0046-tal [0,0006, 0,0088] alacsonyabb a háttérmérték optimumánál (teszten 0,0048 [0,0000, 0,0101]);
  - a B és a szélesség ≤ 8 0,002–0,003-mal alacsonyabb, ezt három seed nem dönti el;
  - az egy seedes felosztások ±0,008-on belül szóródnak, ami az egyes futások szórásának nagysága.
  - A felosztásra kondicionált hálózat 426 felosztáson ugyanezt a sorrendet adja, lapos optimummal a legfeljebb kb. 14 rétegű csatornákra.
- **0,25 MIP-es kiolvasási küszöbbel, pion párokon és 0–80 GeV/c-s proton párokon** (egy-egy seed; a val_opt és a teszt egyezik) a háttérmérték optimuma a legalacsonyabb 13 csatornás felosztások között van:
  - **a küszöbbel** a szélesség ≤ 12 és ≤ 15 változata vele egyenlő, a szélesség ≤ 8 és a közel egyenletes 0,006–0,007-tel magasabb;
  - **0–80 GeV/c-s párokon** a szélesség ≤ 12 változat a második, a 4–5 rétegű első csatornájú felosztások 0,011–0,027-tel magasabbak;
  - **pion párokon** a háttérmérték optimuma a legalacsonyabb, a pion halmaz szélesség ≤ 12 és ≤ 15 változata viszont nem (0,1723 és 0,1675, szemben a szélesség ≤ 8 0,1663-ával).
- **Egyes záporok impulzusa (0–80 GeV/c):**
  - protonra a háttérmérték optimumának a legnagyobb a vesztesége a 13 csatornás felosztások közül a val_opt-on és a teszten is, mindkét seeddel;
  - pionra a teszten a legnagyobb, a val_opt-on a többiekhez képest a seedek közti szóráson belül van.
- **A tanítási veszteség többet változtat, mint a felosztás:** ha a keresztentrópiához hozzáadjuk a rétegszintű hibát, a közel egyenletes és a B 0,151-et, a háttérmérték optimuma 0,164-et ér el (egy-egy futás).
- **Sejtés a választáshoz:**
  - Egyik felosztás sem a legjobb minden kritériumban.
  - A finom első csatornák ott segítik a szegmentációt, ahol küszöb, pionok vagy nagyobb impulzus van.
  - A hosszú hátsó csatorna az impulzusban, és küszöb nélkül a proton szegmentációban kerül pénzbe.
  - A legfeljebb 12–15 rétegű csatornákra korlátozott háttérmérték-optimum megtartja a finom elejét, és korlátozza a hátsó csatornákat. Az elvégzett futásokban:
    - a legjobbak között van küszöbbel és 0–80 GeV/c-s proton párokon;
    - a legjobbak közelében van a proton impulzusban;
    - pion párokon viszont nem, és egy egyseedes küszöb nélküli proton futása magas (szélesség ≤ 15: 0,1734).
  - Egy választáshoz ehhez a családhoz több seed kellene, valamint a valódi kiolvasási küszöb és zaj.

## Adatok: felosztás közös záporok nélkül

- **A kombinált fájlok újrahasznosítják a záporokat.** Lakatos Róbert párosítása ugyanazt az egyrészecskés eseményt több párban is felhasználja. A protonfájl 40 650 A/B helyén 28 035 különböző zápor van, a pionfájl 40 000 helyén 28 018. Egy záport az (impulzus, θ, φ) azonosít. Minden ismételt előfordulásról ellenőriztük, hogy ugyanazok a cellái (a legnagyobb relatív energiaeltérés 9·10⁻¹⁶).
- **Az eseményszám szerinti felosztás ezért szivárog:** a held-out események 57 %-ában (proton) és 56 %-ában (pion) van olyan zápor, amely egy tanítóeseményben is szerepel. Az első hálózatos futások (`results/models_*`, `_gs` nélkül) ezzel a felosztással készültek.
- **Csoportos felosztás (`showers.py`).** A kombinált eseményeket a „közös zápora van” gráf összefüggő komponensei szerint osztjuk fel, ahogy a `lib/common/splits.py` is, csak három részre. A legnagyobb komponens (protonnál 4879 esemény) a tanítóhalmazban marad. A komponenseket osztályonként helyezzük el, hogy a val_opt és a teszt a komponensek adta határon belül megtartsa az átfedési osztályokat:

  | | események | átfedési osztályok 0 / 10 / 20 / 30 / 40+ % |
  |---|---|---|
  | val_opt, proton | 2 479 | 750 / 750 / 750 / 139 / 90 |
  | teszt, proton | 2 478 | 750 / 750 / 750 / 138 / 90 |

  Egyetlen zápor sem kerül két oldalra.
- **Új A+B párok (`--synth`).** Minden epoch 15 000 új párt ad két tanító záporból, a szimulált helyükön egymásra téve, ahogy a kombinált események is készülnek. A párok 75 %-ában a partner az energiasúlypont szerinti 64 legközelebbi zápor egyike, 25 %-ában véletlen zápor. A záporokból visszaépített párok bitre ugyanazokat a tokeneket adják, mint a kombinált események.

## Hálózatok és metrika

- **Bemenet:** minden foglalt (torony, csatorna) cellára az energia és az egy rétegre jutó energia MeV-ben, a csatorna átlagos mélysége és szélessége, valamint a torony helye az abszolút tornyok rácsán. Nincs standardizálás és nincs időoszlop. Minden adat a GPU-n marad (DataLoader nincs).
- **net1 (`net.py`):** egy torony celláit összevonja, majd 2D U-Net fut a toronyrácson.
- **net3 (`net3.py`):** minden blokkban először attention egy torony csatornái között (a pozíció a mélységből és a szélességből jön, mélység menti kernel nincs), majd 3×3 konvolúció egy csatorna tornyai között, csak a foglalt cellákon. Ehhez jön a net1 2D U-Netje. 5,35 M paraméter.
- **Metrika: rétegszintű MAE.** Eseményenként a cellákra vett összeg: (E_cella / E_össz) |p(a cella csatornája) − f_A(cella)|, a jobbik A/B irányítással; ennek az átlaga az eseményekre. Egy csatorna predikciója annak minden rétegére érvényes, így a metrika tartalmazza az összevonás árát. A tökéletes csatornaszintű predikció értéke a felosztás alsó határa.

## Viszonyítás: a lib FractionResUNet3D modellje

A `scripts/readout_lib_reference.py` a lib exportált, találatonkénti predikcióit (`segmentation_absolute`) a cellákhoz rendeli.

- **Beolvasás ellenőrzése:** a lib saját metrikáját pontosan visszakapjuk, 0,1263 a 4 065 validációs eseményén.
- **A két metrika eltér.** A lib metrikája a voxelszintű aránnyal vet össze: a találatsorok 45 %-ánál törtérték az igazság. A fenti cellaszintű metrikában ugyanezek a predikciók 0,172-t adnak.
- **Összevetés:** azon a 742 eseményen, amely a lib modellje és ez a vizsgálat számára is held-out, a lib modelljének rétegszintű MAE-je 0,198. Az alábbi hálózatoké ugyanezeken az eseményeken 0,165–0,184; a net3 + új párok esetén a különbség −0,034 [−0,040, −0,028].

## A hálózatok első összevetése (proton, val_opt, egy seed, 8 epoch)

| hálózat | C = 60 | háttérmérték optimuma, C = 13 | különbség (95 %-os bootstrap-intervallum) | C = 60 konstans mélységbemenettel |
|---|---|---|---|---|
| net1 | 0,1775 | 0,1796 | +0,0021 [+0,0003, +0,0039] | 0,1907 |
| net1 + új párok | 0,1639 | 0,1688 | +0,0049 [+0,0032, +0,0066] | 0,1738 |
| net3 | 0,1748 | 0,1804 | +0,0056 [+0,0034, +0,0079] | 0,1925 |
| net3 + új párok | 0,1605 | 0,1694 | +0,0088 [+0,0070, +0,0107] | 0,1798 |

- Az új párok mindkét hálózat hibáját kb. 0,014-gyel csökkentik.
- **A 60 réteg és a 13 csatornás optimum közötti különbség nő, ahogy a hálózat javul.** A gyengébb hálózatok kevésbé használják a mélységet: a mélységbemenet elvételére kevésbé nő a hibájuk.
- Átfedési osztályonként a net3 + új párok C = 60 esetén 0,013, 0,087, 0,343, 0,310 és 0,251 a 0, 10, 20, 30 és 40+ %-os osztályban. A hiba nagy része a 20 és 30 %-os osztályból jön.

## Más keresztirányú felbontás (csak háttérmérték)

A `scripts/readout_transverse.py` a rács gx × gy szomszédos tornyát egy kiolvasási oszloppá vonja össze.

| torony cellánként | O60 (p + p) | optimum C = 13-mal | csatornaszám (C) összesen 8752 × 13 kiolvasási csatornánál | O ennél a C-nél |
|---|---|---|---|---|
| 1 × 1 | 0,0321 | 0,0398 | 13 | 0,0398 |
| 2 × 1 | 0,0426 | 0,0516 | 26 | 0,0439 |
| 2 × 2 | 0,0559 | 0,0657 | 52 | 0,0559 |
| 4 × 2 | 0,0691 | 0,0799 | 60 | 0,0691 |

O az esemény energiájának a kiolvasási cellákon belül összekevert hányada. Azonos számú kiolvasási csatornánál az egytornyos cella O-ja a legkisebb. Még a 2 × 1 torony mind a 60 réteggel (0,0426) is többet kever, mint az egyedi torony 13 csatornával. O csak a keveredést méri.

## A háttérmérték 0–80 GeV/c-n (egyedi záporokból épített párokon)

A kombinált adathalmazok csak 0–20 GeV/c-t fednek le. A `scripts/readout_oracle_pairs.py` a 2M eseményes minta 100 296 egyedi protonzáporából épít párokat (egy determinisztikus 5 %, `scripts/readout_single_cells.py`; csak a tanító és a val_opt záporokból).

- **A párok építése:** mindkét zápor a szimulált helyén marad, és a párokat cella-Jaccard (J) osztályonként húzzuk. A kombinált fájlok pontosan ezeket az osztályokat használják: az átfedési címkéjük 10 · ⌈10 J⌉, ezt mind a 20 325 proton eseményen ellenőriztük.
- **A táblázat:** minden impulzustartományban ugyanazok az osztályok, J = 0, (0; 0,1] és (0,1; 0,2], 5000–5000 pár (mindkét zápor a tartományban).

| | 0–20 GeV/c | 20–40 GeV/c | 40–80 GeV/c | 0–80 GeV/c |
|---|---|---|---|---|
| optimum, szélességek elölről hátra | 2 2 2 2 2 2 2 2 3 3 5 7 26 | 5 3 2 2 2 2 3 3 3 4 5 8 18 | 5 3 3 3 3 3 3 3 4 4 6 7 13 | 4 3 3 2 2 2 3 3 3 4 5 8 18 |
| az optimum η-ja | 0,122 | 0,121 | 0,100 | 0,118 |
| a kombinált halmaz optimumának η-ja (… 6 34) | 0,142 | 0,212 | 0,223 | 0,199 |
| a legfeljebb 15 rétegű csatornákkal vett optimum η-ja | 0,127 | 0,122 | 0,100 | 0,118 |
| közel egyenletes | 0,229 | 0,162 | 0,119 | 0,156 |
| energiahányad a 26. réteg mögött | 17 % | 27 % | 32 % | 28 % |

- Az optimális hátsó csatorna rövidül, ahogy nő az impulzus.
- A kombinált halmaz optimuma a 34 rétegű hátsó csatornával 20 GeV/c fölött jelentősen többet kever.
- **A legfeljebb 15 rétegű csatornákkal vett optimum minden tartományban legfeljebb 0,005-tel marad el az optimumtól.**
- Mind az öt osztállyal (a 20 GeV/c alatt ritka J ∈ (0,2; 0,3] osztállyal együtt) a kép ugyanaz: a hátsó csatorna 26, 22, 16 és 19. A kombinált halmaz optimumának η-ja 0,142, 0,193, 0,241 és 0,220; a legfeljebb 15 rétegű optimumé 0,128, 0,146, 0,138 és 0,149 (`results/oracle_pairs_proton/`).
- Az intervallumköltségekből számolt O60 és O1 7·10⁻¹⁶-on belül egyezik a közvetlen cellaösszegekkel.

## Mely eseményekre van hangolva a háttérmérték optimuma

`scripts/readout_oracle_classes.py`: a háttérmérték átfedési osztályonként a kombinált p + p halmazon (`results/<adathalmaz>/overlap_class_optima.csv`).

| átfedési osztály | események | részesedés a teljes Σ(O1 − O60) tartományból | az osztály saját optimuma | a teljes optimum η-ja az osztályon belül (saját optimum) |
|---|---|---|---|---|
| 0 % | 5000 | 0,0002 | 5 3 2 1 3 3 4 3 6 8 8 5 9 | 0,090 (0,004) |
| 10 % | 5000 | 0,041 | 3 2 3 2 2 2 2 4 4 4 5 7 20 | 0,163 (0,097) |
| 20 % | 5000 | 0,426 | 2 2 2 2 1 2 2 2 2 3 4 6 30 | 0,159 (0,142) |
| 30 % | 4728 | 0,493 | 2 1 1 1 1 1 1 1 1 2 3 4 41 | 0,128 (0,105) |
| 40 %+ | 597 | 0,039 | 1 1 1 1 1 1 1 1 2 47 1 1 1 | 0,128 (0,026) |

- A felosztással befolyásolható tartomány 92 %-át a 20 és 30 %-os osztály adja. A teljes optimum (… 6 34) az ő optimumukhoz áll közel, amelyeknek 30, illetve 41 rétegű a hátsó csatornája.
- A 0 és 10 %-os osztály a háttérmértékhez szinte semmit nem ad, egy hálózat átlagos hibájához viszont ugyanannyi eseménnyel járul. Ezek optimuma egyenletesebb.
- A pion halmaznál ugyanez a minta: 42 % és 51 % a 20 és 30 %-os osztályra, 29 és 41 rétegű hátsó csatornával.

## Kiolvasási küszöb (háttérmérték)

A `scripts/readout_oracle_threshold.py` minden kiolvasási cellára (torony × csatorna) T küszöböt tesz: a T alatti cella nem olvasódik ki.

- **Az adatokban nincs küszöb.** A CSV-k minden Geant4-lerakódást tartalmaznak: a proton cellák felében 16 keV alatt van az energia.
- **A MIP-skála az adatokból jön:** 1 MIP a müonpárok legvalószínűbb cellaenergiája, 0,675 MeV. A legalább 0,5 MIP-es cellák a proton cellák 15,5 %-át teszik ki, és az energia 94 %-át hordozzák.
- **Költség küszöbbel:** kiolvasási cellánként a keveredett energia min(E_A, E_B), ha a cella kiolvasódik, illetve a teljes energiája, ha nem; ez az esemény energiájához viszonyítva. T = 0-nál ez az 1. lépés háttérmértéke, ezt a szkript ellenőrzi. A költség csatornánként továbbra is összeadódik, így az optimum minden C-re egzakt.

**Optimális csatornaszám (kombinált halmazok, 0–20 GeV/c):**

| T (MIP) | 0 | 0,1 | 0,25 | 0,5 | 1 |
|---|---|---|---|---|---|
| p + p | 60 | 23 | 20 | 17 | 8 |
| π + π | 60 | 32 | 27 | 22 | 9 |

Ezeknél a küszöböknél a kombinált halmaz C = 13 optimumának még hosszabb a hátsó csatornája (39–45 réteg).

**Párok 0–80 GeV/c-n, T = 0,25 MIP (proton; költség, a kisebb a jobb):**

| | 0–20 | 20–40 | 40–80 | 0–80 GeV/c |
|---|---|---|---|---|
| optimális C | 17 | 27 | 35 | 35 |
| C = 13 optimum ennél a küszöbnél | 0,0589 (… 8 31) | 0,0612 (… 8 23) | 0,0598 (… 8 17) | 0,0698 (… 8 21) |
| küszöb nélküli optimum, szélesség ≤ 15 | 0,0594 | 0,0615 | 0,0599 | 0,0700 |
| a kombinált halmaz optimuma (… 6 34) | 0,0590 | 0,0631 | 0,0660 | 0,0737 |
| minden réteg (C = 60) | 0,0622 | 0,0610 | 0,0584 | 0,0672 |

- Minden 1 MIP-ig terjedő küszöbnél és minden tartományban a (küszöb nélkül talált) legfeljebb 15 rétegű felosztás 0,0006-on belül van a C = 13 optimumhoz.
- A pion ugyanezt mutatja, pl. 40–80 GeV/c-n 0,25 MIP-nél: 0,0566 (optimum), 0,0566 (szélesség ≤ 15), 0,0663 (a kombinált pion halmaz optimuma).
- Fájlok: `results/oracle_threshold/` (kombinált halmazok) és `results/oracle_threshold/pairs_<részecske>/`.

## Átlagos hosszirányú profilok

`results/profiles/` (egyedi záporok, 0–80 GeV/c):

| proton, p (GeV/c) | az energia 50 %-a eddig a rétegig | 90 %-a eddig | a 24. réteg mögött | a 36. réteg mögött |
|---|---|---|---|---|
| 0–5 | 6 | 24 | 10 % | 3 % |
| 10–20 | 13 | 36 | 25 % | 10 % |
| 40–80 | 16 | 40 | 33 % | 14 % |

A pion hasonló, kicsit mélyebb.

## A 2. lépés fájljai (mindet a repó gyökeréből kell futtatni)

| szkript | mit csinál | eredmények |
|---|---|---|
| `scripts/readout_models.py` | specialisták felosztásonként a kombinált halmazokon (`--arch net1/net3`, `--split showers`, `--synth N`, `--max-widths`, `--threshold-mip`, `--seeds`) | `results/models_<adathalmaz>_<beállítások>/` |
| `scripts/readout_compare.py` | az összes specialista-checkpoint a val_opt-on (a `--split test` csak egyszer, a végén), különbségek seed × esemény bootstrappal | `results/compare_*` |
| `scripts/readout_search.py` | felosztásra kondicionált net3, 426 jelölt, ±1 lokális keresés; kiválasztás a val_opt A felén, érték a B felén | `results/search_*` |
| `scripts/readout_learned.py` | a hálózattal együtt tanult felosztás (puha vagy straight-through) | `results/learned_*` |
| `scripts/readout_diagnostics.py` | mélységabláció, összevetés a lib modelljével | `results/diagnostics/` |
| `scripts/readout_lib_reference.py` | a lib FractionResUNet3D predikciói a cellaszintű metrikában | `results/lib_reference/` |
| `scripts/readout_single_cells.py` | a 2M eseményes 0–80 GeV/c minták 5 %-a cellákként (folyamatos beolvasással) | `lib/cache/readout_single_*.npz` |
| `scripts/readout_energy.py` | egyes záporok impulzusa felosztásonként | `results/energy_<részecske>*/` |
| `scripts/readout_models_pairs.py` | szegmentációs hálózatok egyedi záporokból épített 0–80 GeV/c-s párokon | `results/models_pairs_*` |
| `scripts/readout_oracle_pairs.py` | a háttérmérték 0–80 GeV/c-s párokon, impulzustartományonként | `results/oracle_pairs_*` |
| `scripts/readout_oracle_threshold.py` | a háttérmérték kiolvasási küszöbbel (kombinált halmazok; párokra `--pairs-from`) | `results/oracle_threshold/` |
| `scripts/readout_oracle_classes.py` | a háttérmérték átfedési osztályonként | `results/<adathalmaz>/overlap_class_optima.csv` |
| `scripts/readout_transverse.py` | a háttérmérték toronycsoportosításokra | `results/transverse/` |
| `scripts/readout_summary.py` | minden kritérium felosztásonként | `results/summary_partitions.csv` |
| `scripts/readout_depth_errors.py` | hol keletkezik mélységben a hálózatok rétegszintű hibája (rétegcsoportonként, seedekre átlagolva) | `results/depth_errors/` |
| `scripts/readout_axes.py` | a klasszikus kéttengelyes szegmentálás (kipróbálva, nem kritérium) | `results/axes_*` |
| `scripts/readout_queue.sh` | GPU-feladatsor memóriakorláttal, az éjszakai futásokhoz | – |

## Hogyan válik szét A és B a mélységgel

A `results/<adathalmaz>/separation_by_depth.csv` (a `scripts/readout_oracle_classes.py` kimenete) átfedési osztályonként és rétegcsoportonként mutatja:
- az A és a B energiasúlypontja közti, energiával súlyozott távolságot tornyokban;
- a csoport energiájának keveredett hányadát.

Csak azok az események számítanak, amelyekben mindkét zápor ad energiát a csoportba.

| p + p, átfedési osztály | 0–6. réteg | 6–12 | 12–24 | 24–36 | 36–60 |
|---|---|---|---|---|---|
| 20 %: távolság / keveredett hányad | 2,23 / 0,032 | 2,21 / 0,041 | 2,53 / 0,033 | 3,89 / 0,018 | 6,28 / 0,008 |
| 30 %: távolság / keveredett hányad | 1,40 / 0,072 | 1,37 / 0,082 | 1,92 / 0,056 | 3,87 / 0,016 | 5,70 / 0,012 |

- Az átfedő proton pároknál a két zápor a 36. réteg mögött 3–4-szer messzebb van egymástól, mint elöl, és ott alig keveredik. A háttérmérték csak a keveredést számolja, ezért ezeknek a rétegeknek az összevonását olcsónak látja.
- A pionnál a 20 %-os osztály ugyanezt mutatja. A 30 %-os osztályban (8173 rétegszelet a 36. réteg mögött) a távolság a 36. réteg mögött 1,7 torony, a keveredett hányad 0,082.

## Egyes záporok impulzusa (proton, 0–80 GeV/c)

`scripts/readout_energy.py`: felosztásonként egy hálózat (8 epoch, egy seed) 70 124 tanító záporon, kiértékelés 15 117 val_opt záporon. A veszteség mean((p̂ − p)² / p). A szélesség a (p̂ − p) / p 16–84 %-os tartományának fele.

| felosztás | C | val. veszteség | különbség a 60 réteghez képest (95 %-os bootstrap) | szélesség 0–5 / 10–20 / 40–60 / 60–80 GeV/c-n |
|---|---|---|---|---|
| minden réteg | 60 | 1,502 | – | 0,301 / 0,117 / 0,086 / 0,082 |
| B korlát (2 2 2 2 3 3 3 3 8 8 8 8 8) | 13 | 1,551 | +0,049 [−0,009, +0,107] | 0,340 / 0,132 / 0,090 / 0,086 |
| közel egyenletes | 13 | 1,633 | +0,131 [+0,042, +0,228] | 0,342 / 0,133 / 0,090 / 0,084 |
| ePIC kiolvasás (5 5 10 10 10 10 10) | 7 | 1,637 | +0,135 [+0,049, +0,234] | 0,319 / 0,134 / 0,093 / 0,087 |
| háttérmérték optimuma (… 3 6 36) | 13 | 1,700 | +0,198 [+0,119, +0,286] | 0,324 / 0,138 / 0,095 / 0,092 |

- A 13 csatornás felosztások közül a háttérmérték optimumának a legnagyobb a vesztesége. A 36 rétegű hátsó csatornájába 40–80 GeV/c-n az energia harmada esik.
- A B, amelynek hátsó csatornái 8 rétegesek, veszteségben nem különböztethető meg a 60 rétegtől.
- A háttérmérték optimuma csak 5 GeV/c alatt jobb a B-nél, a finomabb eleje miatt.
- Több felosztás két seeddel és a teszthalmazon lent, az egyes záporokról szóló részben.

## Felosztásra kondicionált hálózat 426 jelöltön

A `scripts/readout_search.py` egyetlen net3-at tanít új párokkal, véletlen 13 csatornás felosztásokon:
- Dirichlet-szélességek véletlen sorrendben;
- ugyanezek finomtól durváig rendezve;
- perturbált háttérmérték-jelöltek.

A hálózat ezután 426 jelöltet értékel ki:
- a háttérmérték optimuma minden W = 5 … 60 maximális szélességre;
- a háttérmérték 200 legjobb felosztása (k-legjobb dinamikus programozás, teljes felsorolással ellenőrizve);
- 200 véletlen felosztás;
- a B, az egyenlő kvantilisek, a közel egyenletes és a geometriai szélességek.

A val_opt-ot az eseményszám alapján két félre bontjuk. A kiválasztás az A félen történik, az értékeket a B félen adjuk meg. A két fél rangsora egyezik (Spearman 0,80). Eredmények (`results/search_combined_20k_v3_coords_net3_synth15000/`):

| jelöltek | rétegszintű MAE a B félen |
|---|---|
| a háttérmérték optimuma W ≤ 14-gyel (W = 5 … 14) | 0,1622 – 0,1627 |
| a háttérmérték optimuma W = 15 … 31-gyel | 0,1633 – 0,1640 |
| a háttérmérték optimuma W ≥ 32-vel (a korlát nélküli optimumban W = 36) | 0,1650 – 0,1663 |
| a háttérmérték 200 legjobb felosztása | 0,1650 ± 0,0007 |
| 200 véletlen felosztás | 0,1633 (átlag) |
| közel egyenletes / B / egyenlő kvantilisek | 0,1620 / 0,1628 / 0,1649 |

- Spearman-korreláció a háttérmérték η-ja és a hálózat MAE-je között, az összes jelöltre: −0,28.
- **A háttérmérték optimumához képest** a B félen (eseményenként párosítva) a legjobb felosztások 0,003-mal [0,0015; 0,0045] kisebb hibájúak; ilyenek a W ≤ 6, 8, 10, 12 és a lokális keresés eredményei.
- **A lokális keresés** (a három legjobb A-félbeli jelöltből egy-egy vágás ±1 mozgatása) az A felet legfeljebb 0,0006-tal, a B felet legfeljebb 0,0012-vel javítja; az optimum széles és lapos.
- A kondicionált hálózat a tanítás során gyakran látja a közel egyenletes felosztásokat, ez kedvezhet nekik. A (lent szereplő) specialistáknál ez a torzítás nincs.

## Az egyes felosztások padlója és a hálózatok hibája

A padló egy tökéletes csatornaszintű predikció (p_c = a csatorna f_A-ja) rétegszintű MAE-je. Ez a hibának az a része, amelyet egyedül az összevonás okoz. A `results/floors_val.csv` (val_opt) szerint:

| felosztás | szélességek | padló | háttérmérték η |
|---|---|---|---|
| a háttérmérték optimuma | 1 1 2 1 1 1 2 2 2 2 3 6 36 | 0,0134 | 0,166 |
| szélesség ≤ 12 | 1 1 2 2 2 2 2 3 3 6 12 12 12 | 0,0149 | 0,175 |
| szélesség ≤ 8 | 2 2 2 2 2 2 3 5 8 8 8 8 8 | 0,0188 | 0,216 |
| B korlát | 2 2 2 2 3 3 3 3 8 8 8 8 8 | 0,0189 | 0,216 |
| közel egyenletes | 5 4 5 4 5 5 4 5 5 4 5 4 5 | 0,0283 | 0,353 |
| ePIC kiolvasás (C = 7) | 5 5 10 10 10 10 10 | 0,0353 | 0,471 |
| egy csatorna | 60 | 0,0651 | 1 |

- A padló ugyanúgy rendezi a felosztásokat, mint a háttérmérték.
- A hálózatok hibája 0,16 körül van, egy nagyságrenddel minden padló fölött. A hibájuk nagy része a hányadok előrejelzéséből adódik, nem az összevonásból.
- A háttérmérték optimumának a legkisebb a padlója, a hálózati hibája mégis nagyobb a legtöbb 13 csatornás felosztásénál (lent a specialisták). A hátsó csatornák finomsága többet segít az előrejelzésen, mint amennyibe a többlet-összevonás kerül.

## Kipróbált, de kritériumként nem használt módszerek

**A hálózattal együtt tanult felosztás** (`learned.py`, `scripts/readout_learned.py`). A 12 vágás folytonos paraméter: a rétegek τ hőmérsékletű szigmoid tagsággal tartoznak a csatornákhoz, és a rétegszintű hiba is ezzel a tagsággal van felírva. τ → 0-nál a puha batch pontosan visszaadja a kemény tokeneket (ellenőrizve: ugyanazok a tokenek, ugyanaz a metrika).
- **Puha tagság (τ 2 → 0,05):** a vágások az üres hátsó részbe vándorolnak, az eredmény 1 1 1 1 1 47 2 1 1 1 1 1 1. Magas τ-nál minden vágás elmossa a szomszédait, és ez ott a legolcsóbb, ahol nincs energia.
- **Straight-through** (előre a kemény felosztás, hátra a puha gradiens):
  - közel egyenletesről indulva 1 2 1 13 14 8 3 3 2 4 3 4 2 lesz a végeredmény, a közösen tanított hálózat 0,1512-t ér el a val_opt-on;
  - a háttérmérték optimumáról indulva 1 1 1 1 1 34 4 4 5 3 1 2 2.
- **Ellenőrzés standard tanítással:** az első tanult felosztásra a szokásos módon tanított specialista 0,1638-at, 0,1774-et és 0,1763-at ér el (három seed; átlag 0,1725), ami rosszabb a lenti háttérmérték-típusú felosztásoknál. A 0,1512 a közös tanításé, amely a rétegszintű hibát közvetlenül is optimalizálja.
- **Ok:** egy vágás gradiense a veszteség azonnali változását látja: a csatorna célértéke ott tisztább, ahol f_A nem változik a mélységgel. Azt nem látja, hogy a finomabb bemenet mit ad a hálózatnak újratanítás után.

**Klasszikus szegmentálás két záportengellyel** (`axes.py`). Energiával súlyozott EM két egyenest illeszt (az IP-n át vagy szabadon) a kiolvasási cellákra, és a cellákat a tengelytől mért oldalirányú távolságuk szerint osztja ki. 120 val_opt eseményen egy csatornával a legjobb (0,207), mind a 60 réteggel rosszabb (0,220–0,232). Egyetlen Gauss oldalprofillal nem használja a mélységet, így nem az alapján rangsorolja a felosztásokat, hogy mennyi információt őriznek meg.

## A tanítási veszteség többet számít, mint a felosztás

A tanult felosztással közösen tanított hálózatot egy kontrollal vetettük össze: ugyanaz a kód, rögzített felosztással (`readout_learned.py --lr-part 0`).

| futás | felosztás | rétegszintű MAE (val_opt) |
|---|---|---|
| közel egyenletesről tanult felosztás | 1 2 1 13 14 8 3 3 2 4 3 4 2 | 0,1512 |
| ugyanez a tanítás, közel egyenletesen rögzített felosztással | 5 4 5 4 5 5 4 5 5 4 5 4 5 | 0,1510 |
| specialista (csak keresztentrópia), közel egyenletes | 5 4 5 4 5 5 4 5 5 4 5 4 5 | 0,1633 |

- A felosztás tanulása semmit nem tesz hozzá. A hibát a veszteségfüggvény csökkenti: a keresztentrópia mellett maga a rétegszintű MAE is szerepel benne, a straight-through kóddal tanítva.
- Ez kb. 0,012-vel csökkenti a metrikát, többel, mint bármelyik itt mért különbség a 13 csatornás felosztások között. Ebben a vizsgálatban minden specialista csak keresztentrópiával tanult.
- **Ugyanez a rögzített tanítás más felosztásokra** (egy-egy futás, val_opt): közel egyenletes 0,1510, B korlát 0,1512, szélesség ≤ 8 0,1612, háttérmérték optimuma 0,1637.
  - Csak keresztentrópiával ugyanezek seedátlaga 0,1610, 0,1636, 0,1625 és 0,1656.
  - A jobb veszteség a közel egyenletest és a B-t kb. 0,01-gyel csökkenti, a háttérmérték optimumát 0,002-vel; így vele a háttérmérték optimuma kb. 0,013-mal van a közel egyenletes és a B fölött.
  - A B-vel szinte azonos szélesség ≤ 8 ebben az egyetlen futásban 0,010-zel van a B fölött. Ez akkora, mint a máshol látott futások közti szórás, így ennek a tanításnak az egyes futásai nem választják szét a 0,01-nél közelebbi felosztásokat.

## Specialisták seedekkel (proton párok, 0–20 GeV/c, küszöb nélkül)

A `scripts/readout_compare.py` minden specialista-checkpointot kiértékel (net3 új párokkal, csoportos felosztás, keresztentrópia, 8 epoch). A különbségeket a seedekre és az eseményekre is újramintázzuk (hierarchikus bootstrap). A teszthalmazt egyszer, minden tanítás után értékeltük ki. Az egy seedes soroknál az intervallum nem tartalmazza a seedek közti szórást.

| felosztás | szélességek | seed | val_opt átlag (szórás) | − 60 réteg, val_opt [95 %] | − háttérmérték optimuma, val_opt [95 %] | teszt átlag | − háttérmérték optimuma, teszt [95 %] |
|---|---|---|---|---|---|---|---|
| minden réteg (C = 60) | 60 × 1 | 3 | 0,1576 (0,0030) | – | -0,0080 [-0,0126, -0,0035] | 0,1569 | -0,0076 [-0,0126, -0,0029] |
| optimum, szélesség ≤ 12 | 1 1 2 2 2 2 2 3 3 6 12 12 12 | 1 | 0,1587 (–) | +0,0011 [-0,0018, +0,0044] | -0,0069 [-0,0105, -0,0032] | 0,1567 | -0,0078 [-0,0125, -0,0035] |
| a 0–80 GeV/c-s párok optimuma | 4 3 2 2 2 2 3 3 3 4 5 8 19 | 1 | 0,1602 (–) | +0,0026 [-0,0003, +0,0058] | -0,0054 [-0,0091, -0,0017] | 0,1596 | -0,0050 [-0,0095, -0,0007] |
| közel egyenletes | 5 4 5 4 5 5 4 5 5 4 5 4 5 | 3 | 0,1610 (0,0020) | +0,0034 [-0,0001, +0,0070] | -0,0046 [-0,0088, -0,0006] | 0,1597 | -0,0048 [-0,0101, +0,0000] |
| optimum, szélesség ≤ 6 | 2 3 2 3 3 5 6 6 6 6 6 6 6 | 1 | 0,1622 (–) | +0,0046 [+0,0016, +0,0080] | -0,0034 [-0,0071, +0,0004] | 0,1615 | -0,0030 [-0,0077, +0,0012] |
| a keresés legjobbja | 1 1 2 2 1 3 2 3 5 9 13 8 10 | 2 | 0,1624 (0,0044) | +0,0048 [-0,0004, +0,0100] | -0,0032 [-0,0087, +0,0022] | 0,1624 | -0,0021 [-0,0084, +0,0043] |
| optimum, szélesség ≤ 8 | 2 2 2 2 2 2 3 5 8 8 8 8 8 | 3 | 0,1625 (0,0041) | +0,0049 [+0,0005, +0,0097] | -0,0031 [-0,0081, +0,0020] | 0,1615 | -0,0030 [-0,0083, +0,0025] |
| optimum, szélesség 2/3/8 (B) | 2 2 2 2 3 3 3 3 8 8 8 8 8 | 3 | 0,1636 (0,0029) | +0,0060 [+0,0021, +0,0098] | -0,0020 [-0,0065, +0,0022] | 0,1625 | -0,0020 [-0,0071, +0,0029] |
| háttérmérték optimuma (DP) | 1 1 2 1 1 1 2 2 2 2 3 6 36 | 3 | 0,1656 (0,0037) | +0,0080 [+0,0035, +0,0126] | – | 0,1645 | – |
| optimum, szélesség ≤ 10 (A) | 1 1 2 2 2 2 2 3 5 10 10 10 10 | 1 | 0,1673 (–) | +0,0098 [+0,0066, +0,0131] | +0,0017 [-0,0018, +0,0055] | 0,1651 | +0,0006 [-0,0039, +0,0049] |
| tanult (straight-through, egyenletesről) | 1 2 1 13 14 8 3 3 2 4 3 4 2 | 3 | 0,1725 (0,0075) | +0,0149 [+0,0068, +0,0216] | +0,0069 [-0,0013, +0,0139] | 0,1713 | +0,0067 [-0,0020, +0,0146] |
| optimum, szélesség ≤ 15 | 1 1 2 1 2 2 2 2 3 4 10 15 15 | 1 | 0,1734 (–) | +0,0158 [+0,0125, +0,0193] | +0,0077 [+0,0038, +0,0117] | 0,1724 | +0,0079 [+0,0034, +0,0123] |

- A teszthalmazon a sorrend követi a val_opt-ot.
- A seedek közti szórás 0,002–0,004, egyes futások legfeljebb 0,006-tal térnek el a felosztásuk átlagától (szélesség ≤ 8: 0,1596, 0,1607, 0,1672). Az egy seedes sorok (szélesség ≤ 6, 10, 12, 15, a párok optimuma) ezért nem adnak rangsort.
- A hiba mélységi eloszlása (`results/depth_errors/`): a háttérmérték optimumának többlethibája a 60 réteghez képest minden mélységben megjelenik, legnagyobb a 12–36. rétegben. A hosszú hátsó csatorna az egész esemény predikcióját befolyásolja, nem csak az összevont rétegekét.

## Más beállítások: kiolvasási küszöb, pionok, 0–80 GeV/c-s párok (egy-egy seed)

Ezeknél a futásoknál felosztásonként egy seed van, így a kb. 0,005 alatti különbségek a tanítások közti szóráson belül vannak.

**0,25 MIP-es kiolvasási küszöb (proton párok, 0–20 GeV/c):**

| felosztás | szélességek | val_opt | teszt |
|---|---|---|---|
| minden réteg (C = 60) | 60 × 1 | 0,1547 | 0,1521 |
| optimum, szélesség ≤ 15 | 1 1 2 1 2 2 2 2 3 4 10 15 15 | 0,1563 | 0,1564 |
| optimum, szélesség ≤ 12 | 1 1 2 2 2 2 2 3 3 6 12 12 12 | 0,1566 | 0,1560 |
| háttérmérték optimuma (DP) | 1 1 2 1 1 1 2 2 2 2 3 6 36 | 0,1571 | 0,1572 |
| optimum, szélesség ≤ 8 | 2 2 2 2 2 2 3 5 8 8 8 8 8 | 0,1634 | 0,1635 |
| közel egyenletes | 5 4 5 4 5 5 4 5 5 4 5 4 5 | 0,1639 | 0,1631 |

**Pion párok (0–20 GeV/c):**

| felosztás | szélességek | val_opt | teszt |
|---|---|---|---|
| háttérmérték optimuma (DP) | 2 2 1 1 1 1 1 2 2 2 3 5 37 | 0,1581 | 0,1591 |
| optimum, szélesség ≤ 8 | 3 2 2 2 2 2 3 4 8 8 8 8 8 | 0,1663 | 0,1656 |
| optimum, szélesség ≤ 15 | 2 2 1 1 1 2 2 2 3 4 10 15 15 | 0,1675 | 0,1670 |
| minden réteg (C = 60) | 60 × 1 | 0,1679 | 0,1656 |
| optimum, szélesség ≤ 12 | 2 2 2 1 2 2 2 2 3 6 12 12 12 | 0,1723 | 0,1705 |

**0–80 GeV/c-s proton párok** (egyedi záporokból épített párok, J-osztályonként 1000; `scripts/readout_models_pairs.py`):

| felosztás | szélességek | val | teszt |
|---|---|---|---|
| a kombinált (0–20 GeV/c) halmaz optimuma | 1 1 2 1 1 2 2 2 2 3 3 6 34 | 0,2223 | 0,2214 |
| a kombinált halmaz optimuma, szélesség ≤ 12 | 1 1 2 2 2 2 2 3 3 6 12 12 12 | 0,2268 | 0,2264 |
| minden réteg (C = 60) | 60 × 1 | 0,2285 | 0,2295 |
| közel egyenletes | 5 4 5 4 5 5 4 5 5 4 5 4 5 | 0,2333 | 0,2343 |
| a 0–80 GeV/c-s párok optimuma, szélesség ≤ 15 | 4 3 2 2 2 2 3 3 4 5 6 9 15 | 0,2364 | 0,2373 |
| a 0–80 GeV/c-s párok optimuma | 4 3 2 2 2 2 3 3 3 4 5 8 19 | 0,2490 | 0,2490 |

- **0,25 MIP-es küszöbbel** minden kiolvasási cellán a finom elejű felosztások együtt vannak:
  - a val_opt-on mind a 60 réteg, a szélesség ≤ 15, a szélesség ≤ 12 és a háttérmérték optimuma egymástól 0,0025-ön belül van;
  - a teszten a három 13 csatornás egymástól 0,0012-n belül van, mind a 60 réteg pedig 0,004–0,005-tel alacsonyabb;
  - a szélesség ≤ 8 (2 rétegű eleje) és a közel egyenletes (4–5 rétegű eleje) mindkét halmazon 0,006–0,007-tel van a háttérmérték optimuma fölött.
- **A kombinált pion halmazon** a háttérmérték optimuma a legalacsonyabb az eddig tanított felosztások közül.
- **0–80 GeV/c-s proton párokon:**
  - a kombinált halmaz háttérmérték-optimuma a legalacsonyabb, és a 60 réteg alatt van;
  - a 4–5 rétegű első csatornájú felosztások (a párok háttérmérték-optimuma és annak szélesség ≤ 15 változata, a közel egyenletes) magasabbak.
  - A 60 rétegű hálózat a tanítás alatt felzárkózik (tanítási veszteség a háttérmérték optimumához képest: −0,034 a 2. epochban, −0,006 a 8.-ban), így ez a sorrend függhet a 8 epochos kerettől.

## Egyes záporok impulzusa: minden felosztás, két seed, teszthalmaz

`scripts/readout_energy.py`; a veszteség mean((p̂ − p)² / p) a záporokra (a kisebb a jobb). Proton:

| felosztás | szélességek | val_opt veszteség, 0. / 1. seed | teszt veszteség, 0. / 1. seed |
|---|---|---|---|
| minden réteg (C = 60) | 60 × 1 | 1,502 / 1,532 | 1,319 / 1,392 |
| optimum, szélesség ≤ 8 | 2 2 2 2 2 2 3 5 8 8 8 8 8 | 1,577 / – | 1,422 / – |
| optimum, szélesség ≤ 12 | 1 1 2 2 2 2 2 3 3 6 12 12 12 | 1,608 / – | 1,435 / – |
| a keresés legjobbja | 1 1 2 2 1 3 2 3 5 9 13 8 10 | 1,580 / – | 1,447 / – |
| a 0–80 GeV/c-s párok optimuma, szélesség ≤ 15 | 4 3 2 2 2 2 3 3 4 5 6 9 15 | 1,610 / – | 1,452 / – |
| a 0–80 GeV/c-s párok optimuma | 4 3 2 2 2 2 3 3 3 4 5 8 19 | 1,655 / – | 1,456 / – |
| optimum, szélesség ≤ 10 (A) | 1 1 2 2 2 2 2 3 5 10 10 10 10 | 1,574 / – | 1,464 / – |
| optimum, szélesség 2/3/8 (B) | 2 2 2 2 3 3 3 3 8 8 8 8 8 | 1,551 / 1,594 | 1,464 / 1,413 |
| optimum, szélesség ≤ 15 | 1 1 2 1 2 2 2 2 3 4 10 15 15 | 1,580 / – | 1,470 / – |
| közel egyenletes | 5 4 5 4 5 5 4 5 5 4 5 4 5 | 1,633 / – | 1,480 / – |
| ePIC kiolvasás, 7 szegmens | 5 5 10 10 10 10 10 | 1,637 / – | 1,493 / – |
| tanult (straight-through, egyenletesről) | 1 2 1 13 14 8 3 3 2 4 3 4 2 | 1,663 / – | 1,495 / – |
| háttérmérték optimuma (DP) | 1 1 2 1 1 1 2 2 2 2 3 6 36 | 1,700 / 1,763 | 1,531 / 1,499 |

Pion:

| felosztás | szélességek | val_opt veszteség, 0. / 1. seed | teszt veszteség, 0. / 1. seed |
|---|---|---|---|
| minden réteg (C = 60) | 60 × 1 | 1,987 / 1,961 | 1,977 / 1,962 |
| közel egyenletes | 5 4 5 4 5 5 4 5 5 4 5 4 5 | 2,103 / – | 2,198 / – |
| optimum, szélesség ≤ 8 | 3 2 2 2 2 2 3 4 8 8 8 8 8 | 2,181 / 2,100 | 2,224 / 2,154 |
| optimum, szélesség 2/3/8 (B) | 3 2 2 2 2 3 3 3 8 8 8 8 8 | 2,105 / 2,179 | 2,267 / 2,149 |
| a 0–80 GeV/c-s párok optimuma, szélesség ≤ 15 | 4 3 2 2 2 3 3 3 4 4 6 9 15 | 2,220 / – | 2,307 / – |
| ePIC kiolvasás, 7 szegmens | 5 5 10 10 10 10 10 | 2,203 / – | 2,321 / – |
| optimum, szélesség ≤ 15 | 2 2 1 1 1 2 2 2 3 4 10 15 15 | 2,198 / – | 2,355 / – |
| a 0–80 GeV/c-s párok optimuma | 4 3 2 2 2 3 3 3 3 4 5 8 18 | 2,305 / – | 2,406 / – |
| háttérmérték optimuma (DP) | 2 2 1 1 1 1 1 2 2 2 3 5 37 | 2,215 / 2,159 | 2,424 / 2,330 |

- **Proton:** a háttérmérték optimumának mind a négy oszlopban a legnagyobb a vesztesége a 13 csatornás felosztások közül.
- **Pion:** a teszten a legnagyobb (mindkét seed); a val_opt-on a 0–80 GeV/c-s párok optimuma (0. seed) és a B (1. seed) magasabb.
- **Szórás:** egy felosztás két seedje közti különbség 0,03–0,12. A többi 13 csatornás felosztás ezen belül van egymáshoz képest.

## Korlátok

- **Seedek:**
  - a küszöb nélküli proton specialistáknak 1–3 seedjük van;
  - a küszöbös, a pion és a 0–80 GeV/c-s pár hálózatoknak egy;
  - az impulzushálózatoknak egy vagy kettő.
  - A tanítások közti szórás (≈ 0,004 a rétegszintű MAE-ben) akkora, mint a legtöbb különbség a 13 csatornás felosztások között.
- Minden hálózat 8 epochig tanult, és még javult; hosszabb tanítást nem vetettünk össze.
- **A kiolvasás modellje egyszerű:** egyes futásokban kemény küszöb kiolvasási cellánként, nincs zaj, nincs SiPM-telítődés és nincs időinformáció.
- **Csak azonos fajú párok** (p + p, π + π) szerepeltek; a vegyes párok (Norbert és Róbert III. fázisa) nem.
- **A hardvert nem ellenőriztük:** hogy a B korlát megvalósítható-e kiolvasónként 108 csatornával (8 torony?), azt Norbert tudja megmondani.
- **Teszt egyszer:** a zárolt teszthalmazokat egyszer, a végén értékeltük ki a végső táblázatokban szereplő felosztásokra; ezek alapján nem választottunk.
