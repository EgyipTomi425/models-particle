[English](README.md) | **Magyar**

# Végső összevetés (2026-12-02): a régi hálók és az x–y hálók két 13 csatornás kiolvasáson

## Mit és hogyan vetettünk össze

**A két kiolvasás.**
- **hw#1 = 3 2 2 2 2 3 3 3 8 8 8 8 8.** Csak 2-, 3- és 8-rétegű összeadókból áll (az issue II. fázisának B korlátja).
  Mind a 90 090 ilyen sorrend közül ennek a legkisebb az orákulum-vesztesége (η 0,224, `hw238/summary.md`); a négy
  2-rétegű csatornája egymás után jön. Az issue cserés keresése a befagyasztott modellel a 3 2 2 2 3 2 3 3 8 8 8 8 8-on
  állt meg (P*_2/3/8, val 0,17332 a 0,17335-tel szemben); a kettő egy cserényire van egymástól, a csere egyik irányban
  sem szignifikáns (Δ +0,00003 [−0,00008; +0,00014]), és minden összevetésben a zajon belül egyenlők.
- **DP ≤ 6 = 3 3 3 3 3 4 5 6 6 6 6 6 6.** A legjobb szabad szélességű felosztás: az összes modellen és protokollon
  ennek a legkisebb a legnagyobb lemaradása, a val_opt-on és a teszten is („Melyik felosztás van minden modellnél közel a
  legjobbhoz” fejezet).

**Az összevetett modellek.**
- **Régi modell (2026-09):** a lib eredeti hálói, a saját adatukon (kombinált események, 0–20 GeV/c); az impulzus- és
  a szögháló a contribution time-mal. A számaik más mérőszám más adaton, csak tájékoztatásul szerepelnek.
- **Baseline:** ugyanezek az architektúrák a kiegyensúlyozott párokon, contribution time nélkül újratanítva, mind a 60
  réteget olvasva (szegmentálás 3 seed, impulzus és szög seed 0).
- **Régi architektúra a kiolvasásra finomhangolva:** a baseline hálók 1 epochig, 20 ezer, az adott felosztással
  kiolvasott tanító páron (szegmentálás 3 seed, impulzus és szög seed 0).
- **x–y hálók** (`lib/readout/xyclsz.py`), közvetlenül a kiolvasáson tanítva, seed 0:
  - a bemenet a detektor saját cellái (torony × csatorna): energia, energia rétegenként, a csatorna mélysége és
    szélessége, a torony helye; nincs voxelrács és nincs adatból számolt normalizálás;
  - minden csatorna egy x–y szelet; a toronyrácsán 3×3-as konvolúciók futnak, majd a szelet egyetlen tokenné
    sűrűsödik, és egy z menti transformer köti össze a 13 szeletet (a hosszirányú fejlődést);
  - szegmentálás: két „slot” osztja szét az esemény celláit a két zápor között; impulzus és szög: záporonként egy szám
    a szeletek figyelemmel összesített képéből;
  - **közös szűrők:** egyetlen 3×3-as szűrőkészlet minden csatornára, amelyet a csatorna mélységéből és szélességéből
    számolt tényező csatornánként skáláz és eltol;
  - **csatornánként saját szűrők:** minden csatornának saját, azonos méretű szűrői vannak, mind a 13 csatornáé egyetlen
    csoportos mátrixszorzásban számolva (`torch.nn.functional.grouped_mm`).

**Hogyan tanultak az x–y hálók** (minden eredmény előtt rögzítve).
- Közös szűrők: 8 epoch nulláról, majd még 4 epoch kisebb tanulási rátával (1e-4).
- Csatornánként saját szűrők: ugyanaz a 8 epochos közös modell, pontosan átírva csatornánkénti szűrőkre
  (`per_channel_from_shared`: minden csatorna a közös szűrőkből indul, a saját mélység- és szélességtényezőivel szorozva,
  így a kimenet nem változik), majd ugyanaz a 4 epoch. A két ág ugyanazt az adatot ugyanabban a sorrendben, ugyanazzal
  az ütemezéssel látja. Nulláról tanítva a csatornánkénti háló lassabban tanult (8 epoch után 0,1266 a DP ≤ 6-on), ezért
  ez a többletszabadság tisztességes próbája.
- Viszonyításként a közös szűrős háló a teljes 60 rétegen is így tanult (8 + 4 epoch).
- Impulzus és szög: ugyanazok a záporok és ugyanaz az igazság, mint a régi modelleknél (a tanító párok A és B zápora; a
  teszten a tesztpárok 30 000 zápora, mindegyik külön, azaz tökéletes szegmentálással). Veszteség: impulzus Huber a
  log p-n; szög Huber a θ-n 10 mrad-os egységben, mint a régi szögmodellnél.

**Hogyan olvasd a táblázatokat.**
- Minden szám a zárolt tesztpárokon van (15 000 pár; impulzusnál és szögnél 30 000 zápor), egyszer kiértékelve.
- **Δ a baseline-hoz:** a sor hibája a 60 réteget olvasó, újratanított baseline-hoz képest; a negatív a jobb. Az x–y
  soroknál ez egy 13 csatornás háló a teljes, 60 rétegű mélységi felbontású régi hálóval szemben.
- **Δ a régi architektúrához, ugyanazon a kiolvasáson:** az x–y háló a finomhangolt régi hálóval szemben, ugyanazon a 13
  csatornán: ennyit ad hozzá az új architektúra ugyanabból a bemenetből.
- Zárójelben: párosított bootstrap 95% az eseményeken (egy esemény két zápora együtt). Csak az események zaját
  tartalmazza, a tanítási seedek közti szórást nem.
- Paraméterszám és predikció/másodperc: csak a háló előreszámolása, a bemenet már a GPU-n, egy H200, a régi pipeline-ok
  saját kiértékelési kötegmérete (64 esemény, 128 zápor) és vegyes pontossága (`lib/scripts/readout13_speed.py`,
  `results/readout13/pp_k0.2/speed.csv`). A kiolvasás a régi hálók bemenetét (a 32³-as rácsot) nem változtatja, így a
  finomhangoltak a baseline sebességével futnak.

## Eredmények (teszt)

**Szegmentálás** (15 000 tesztpár). A MAE_w60 az esemény energiájának az a része, amelyet a háló a rossz zápornak
ad, az eseményekre átlagolva. A záporenergia hibája a medián |Ê_A/E_A − 1| azon a 11 244 eseményen, ahol a két zápor
közös tornyot érint (a többi minden hálónak könnyű).

| modell | kiolvasás | MAE_w60 | záporenergia hibája, közös tornyú események | paraméter | esemény/s | Δ a baseline-hoz [95%] | Δ a régi architektúrához, ugyanazon a kiolvasáson [95%] |
|---|---|---|---|---|---|---|---|
| régi modell (2026-09) ¹ | 60 réteg | (0,126) ¹ | – | 5,66 M | – | – | – |
| baseline: régi architektúra, újratanítva | 60 réteg | 0,1612 | 21,4% | 5,66 M | 1 045 | – | – |
| régi architektúra, finomhangolva | hw#1 | 0,1630 | 36,8% | 5,66 M | 1 045 | +1,1% [+0,8; +1,4] | – |
| régi architektúra, finomhangolva | DP ≤ 6 | 0,1634 | 38,1% | 5,66 M | 1 045 | +1,4% [+1,0; +1,7] | – |
| x–y, közös szűrők | hw#1 | 0,1061 | 4,3% | 1,17 M | 4 105 | −34,2% [−34,9; −33,4] | −34,9% [−35,6; −34,1] |
| x–y, közös szűrők | DP ≤ 6 | 0,1068 | 4,2% | 1,17 M | 4 105 | −33,7% [−34,5; −33,0] | −34,6% [−35,4; −33,9] |
| x–y, csatornánként saját szűrők | hw#1 | 0,1060 | 4,2% | 5,08 M | 4 367 | −34,2% [−34,9; −33,5] | −35,0% [−35,7; −34,2] |
| x–y, csatornánként saját szűrők | DP ≤ 6 | 0,1068 | 4,3% | 5,08 M | 4 367 | −33,8% [−34,5; −33,0] | −34,7% [−35,4; −33,9] |
| viszonyításként: x–y, közös szűrők | 60 réteg | 0,1028 | 4,0% | 1,17 M | – | −36,2% [−36,9; −35,5] | – |

¹ Az eredeti háló a saját validációs halmazán (kombinált, 0–20 GeV/c-s események), energiával súlyozott találat-szintű
MAE: más mérőszám más adaton, az oszloppal nem összevethető.

**Impulzus** (30 000 tesztzápor, mindegyik külön). σ68 = a p̂/p − 1 (q84 − q16)/2-je.

| modell | kiolvasás | σ68 | paraméter | zápor/s | Δ a baseline-hoz [95%] | Δ a régi architektúrához, ugyanazon a kiolvasáson [95%] |
|---|---|---|---|---|---|---|
| régi modell (2026-09) ¹ | 60 réteg | (MAE 1,18 GeV/c, R² 0,879) ¹ | 5,02 M | – | – | – |
| baseline: régi architektúra, újratanítva | 60 réteg | 10,22% | 5,02 M | 6 405 | – | – |
| régi architektúra, finomhangolva | hw#1 | 11,67% | 5,02 M | 6 405 | +14,2% [+12,4; +15,8] | – |
| régi architektúra, finomhangolva | DP ≤ 6 | 11,46% | 5,02 M | 6 405 | +12,1% [+10,5; +13,6] | – |
| x–y, közös szűrők | hw#1 | 9,10% | 0,83 M | 16 788 | −11,0% [−12,6; −9,6] | −22,0% [−23,5; −20,6] |
| x–y, közös szűrők | DP ≤ 6 | 8,94% | 0,83 M | 16 788 | −12,6% [−14,1; −11,2] | −22,0% [−23,3; −20,6] |
| x–y, csatornánként saját szűrők | hw#1 | 9,13% | 3,76 M | 16 715 | −10,7% [−12,3; −9,3] | −21,8% [−23,3; −20,4] |
| x–y, csatornánként saját szűrők | DP ≤ 6 | 9,15% | 3,76 M | 16 715 | −10,5% [−12,1; −9,1] | −20,2% [−21,5; −18,8] |
| viszonyításként: x–y, közös szűrők | 60 réteg | 8,59% | 0,83 M | – | −16,0% [−17,5; −14,7] | – |

¹ A saját adatán (0–20 GeV/c), a contribution time-mal; más mérőszám, nem összevethető.

**θ polárszög** (30 000 tesztzápor, mindegyik külön). A θ̂ − θ σ68-a mrad-ban.

| modell | kiolvasás | σ68 (mrad) | paraméter | zápor/s | Δ a baseline-hoz [95%] | Δ a régi architektúrához, ugyanazon a kiolvasáson [95%] |
|---|---|---|---|---|---|---|
| régi modell (2026-09) ¹ | 60 réteg | (MAE 1,96) ¹ | 4,72 M | – | – | – |
| baseline: régi architektúra, újratanítva | 60 réteg | 1,000 | 4,72 M | 980 | – | – |
| régi architektúra, finomhangolva | hw#1 | 1,142 | 4,72 M | 980 | +14,2% [+12,8; +15,5] | – |
| régi architektúra, finomhangolva | DP ≤ 6 | 1,148 | 4,72 M | 980 | +14,7% [+13,1; +16,1] | – |
| x–y, közös szűrők | hw#1 | 1,343 | 0,83 M | 16 788 | +34,2% [+32,0; +36,1] | +17,5% [+15,6; +19,1] |
| x–y, közös szűrők | DP ≤ 6 | 1,352 | 0,83 M | 16 788 | +35,2% [+32,9; +37,1] | +17,8% [+16,0; +19,6] |
| x–y, csatornánként saját szűrők | hw#1 | 1,386 | 3,76 M | 16 715 | +38,5% [+36,6; +40,7] | +21,3% [+19,6; +23,2] |
| x–y, csatornánként saját szűrők | DP ≤ 6 | 1,407 | 3,76 M | 16 715 | +40,6% [+38,4; +42,7] | +22,6% [+20,7; +24,4] |
| viszonyításként: x–y, közös szűrők | 60 réteg | 1,161 | 0,83 M | – | +16,0% [+14,3; +17,5] | – |

¹ A saját adatán, a contribution time-mal; MAE, nem σ68; nem összevethető.

Minden medián torzítás kicsi: impulzusnál ±0,4%-on, szögnél ±0,05 mrad-on belül.

**Hol javult a szegmentálás** (teszt; MAE_w60 / záporenergia hibája, a pár átfedési osztálya szerint):

| modell | átfedés 0% | 10% | 20% | 30% | 40% |
|---|---|---|---|---|---|
| események | 4 096 | 4 066 | 3 692 | 2 772 | 374 |
| régi architektúra, 60 réteg (baseline, 3 seed) | 0,003 / 0,0% | 0,041 / 0,9% | 0,302 / 32,7% | 0,350 / 62,5% | 0,410 / 82,5% |
| régi architektúra finomhangolva, hw#1 (3 seed) | 0,003 / 0,0% | 0,042 / 0,9% | 0,305 / 59,0% | 0,352 / 82,0% | 0,421 / 92,7% |
| x–y, közös szűrők, hw#1 | 0,004 / 0,0% | 0,036 / 0,9% | 0,188 / 6,8% | 0,231 / 9,1% | 0,247 / 8,3% |
| x–y, közös szűrők, 60 réteg | 0,004 / 0,0% | 0,034 / 0,9% | 0,184 / 6,6% | 0,224 / 8,7% | 0,237 / 8,2% |

## Mit változtatnak az új hálók, és mennyire használhatók

**Szegmentálás: a régi háló gondja az átfedő záporok voltak, és az x–y háló épp itt nyer.**
- A kevéssé érintkező záporokat (0 és 10%-os átfedési osztály) minden háló jól szétválasztja.
- Erősen átfedő záporoknál (20–40%-os osztály) a régi háló egy zápor energiáját még mind a 60 réteggel is 33–83%-os
  medián hibával adja meg, a 13 csatornára finomhangolva 59–93%-kal, mert ekkor az összevont cellákat a nagyobb
  zápornak adja („Az energiaszétosztás” fejezet). Az x–y háló 13 csatornán: 7–9%.
- Cellánként az x–y háló az erősen átfedő záporok energiájának ötödét-negyedét még a rossz zápornak adja (MAE_w60
  0,19–0,25), de ezek a hibák a zápor összegében nagyrészt kioltják egymást.
- Az összes eseményen: a rossz zápornak adott energia a 16,1%-ról (régi háló, 60 réteg) 10,6%-ra csökken (x–y háló, 13
  csatorna), a közös tornyú események záporenergia-hibája pedig 21%-ról 4%-ra, torzítás nélkül.

**Impulzus: jobb a régi hálónál, még 13 csatornával is a 60 réteggel szemben.** σ68 8,9–9,2% 13 csatornával, szemben
a régi háló 10,2%-ával mind a 60 réteggel és 11,5–11,7%-ával ugyanazon a 13 csatornán.

**Szög: a régi háló marad jobb.** Az x–y szögháló ugyanazon a bemeneten 16–18%-kal marad el tőle (60 rétegen 1,16 vs
1,00 mrad; 13 csatornán 1,34–1,35 vs 1,14–1,15 mrad). Ez egy első változat: egyetlen terv, egy seed, 12 epoch,
adatbővítés nélkül; a régi szögháló 5,7-szer annyi paraméteres, és voxelszinten geometriai szögcsatornákat is kap. A
különbség okát nem vizsgáltuk.

**Mennyibe kerül a kiolvasás az egyes architektúráknak** (13 csatorna a saját 60 rétegükhöz képest):

| feladat | régi architektúra | x–y háló (közös szűrők) |
|---|---|---|
| szegmentálás, MAE_w60 | +1,1 … +1,4% (finomhangolva; az energiaszétosztás erősen torz) | +3,2 … +3,9% (energiaszétosztás 4,0 → 4,2–4,3%) |
| impulzus, σ68 | +12 … +14% | +4 … +6% |
| szög, σ68 | +14 … +15% | +16 … +17% |

**A csatornánként saját szűrők nem segítenek.** Ugyanazzal a tanítással a szegmentálásban egyenlők a közös szűrőkkel
(0,1060 vs 0,1061 és 0,1068 vs 0,1068), az impulzusban egyenlők vagy kicsit rosszabbak, a szögben rosszabbak (+3–4%).
A csatorna mélységével és szélességével hangolt közös szűrők itt elegendők, 4,3–4,5-ször kevesebb paraméterrel.

**A hw#1 és a DP ≤ 6 az x–y hálóknak egyenértékű.** A különbségeik (szegmentálás 0,0007, impulzus 0,16 százalékpont,
szög 0,009 mrad, váltakozó irányban) a tanítási zaj nagyságrendjébe esnek; minden modell egyszer tanult.

**Sebesség.** Az x–y hálók másodpercenként 3,9–4,2-szer (szegmentálás), 2,6-szor (impulzus) és 17-szer (szög) annyi
predikciót adnak, mint a régi hálók, 4,8–6,0-szor kevesebb paraméterrel (közös szűrők).

**Mennyire használható most.**
- Korábban: 13 csatornás kiolvasással a régi szegmentálás vagy pontosságot vesztett (befagyasztva +7% MAE_w60), vagy
  finomhangolva az összevont energiát a nagyobb zápornak adta; az átfedő záporok energiája még 60 réteggel sem volt
  megbízható.
- Most: 13 csatornás kiolvasással az x–y háló jobban szétválaszt két átfedő proton-záport, mint a régi háló a teljes 60
  rétegű mélységgel, és ahol közös tornyot érintenek, az energiájukat kb. 4%-os (medián) hibával adja. Egy zápor
  impulzusa is jobb, mint korábban; a szöghöz a régi háló marad a választás.

**Korlátok.**
- Az x–y modellek egy-egy seeddel tanultak. A vegyes kiolvasásokon tanított x–y háló három seed között 0,109–0,117
  MAE_w60 között szórt a val_opt-on (60 réteg); a dedikált hálókat nem ismételtük. Ez jóval kisebb a régi hálóhoz
  mért nyereségnél, de nagyobb a hw#1/DP ≤ 6 és a szűrőfajták közti különbségeknél.
- Csak proton–proton párok (vegyes részecskék, III. fázis, még nem), kiolvasási küszöb és zaj nélkül, csak szimuláció.
- Impulzus és szög tökéletes szegmentálással: a szegmentálás → impulzus láncot még nem mértük.
- Az x–y impulzus- és szöghálókat bf16-ban értékeltük, ahogy tanultak. fp32-ben a mediánjuk elmozdul (impulzus
  −0,5 … −2%, szög +0,06 … +0,31 mrad), miközben a σ68 legfeljebb 0,08 százalékponttal vagy 0,017 mrad-dal változik: a
  kimenetük függ a számábrázolás pontosságától. Az fp32-es eredmények az `arch_xyreg*_cont4_test_fp32` mappákban
  vannak. A szegmentáló hálóknál ez nem jelentkezik (a MAE_w60 0,00002-vel változik).

**Fájlok.**
- Kód: `lib/readout/xyclsz.py` (`XYClsZNet`, `XYClsZReg`, a közös törzs `encode`, `ChannelGroups`,
  `per_channel_from_shared`); `lib/scripts/arch_pairs.py` (szegmentálás), `lib/scripts/arch_single.py` (impulzus és
  szög), `lib/scripts/readout13_speed.py`, `lib/scripts/readout13_final_table.py`.
- Eredmények a `lib/readout/results/readout13/pp_k0.2/` alatt: `final_table.md` és `.csv`, `speed.csv`; modellenként
  `arch_xyclsz*_cont4_final_test/` (szegmentálás) és `arch_xyreg*_cont4_test/` (impulzus, szög).
- Checkpointok: `lib/cache/arch/pp_k0.2/` (`*_cont4.pt`, mellettük a `.json`-ban a tanítási előzmények).
- Ennek a körnek minden checkpointja (újratanított, kiolvasásra felkészített, finomhangolt és x–y hálók), az
  eseményenkénti eredmények és a párkészletek a `v2_2026_12` release-ben vannak (`checkpoints_proton_*.zip`,
  `results_readout13_proton.zip`, `pairs_k0.2.zip`). A `lib/`-be kell kicsomagolni őket; a súlyok ellenőrzése:
  `cd lib && sha256sum -c checkpoints_v2.sha256`.

---

# I. fázis a kiegyensúlyozott párokon (2026-12-01/02): a kiolvasás mérése a visszatanított régi modellekkel

Ez a rész a 3-as issue I. fázisát követi, ahogy le van írva, új adaton és a visszatanított régi modellekkel. A lenti
korábbi lépések a saját hálóimmal készültek a régi, 0–20 GeV/c-s kombinált fájlokon, egy-egy seeddel. Azok a számok
nem összevethetők ezzel a résszel, és ez a rész felülírja őket.

## Összefoglaló (amit a mérések mutatnak; a fizikai következtetések a csapatéi)

Ahol nincs másképp jelölve, val_opt; a végén lévő egyszeri zárt teszt (2026-12-02) megerősíti az alábbi mért pontokat.

1. **Mérőszám.** Az issue csatornaszintű MAE_w-je nem felosztásfüggetlen: csatornák összevonásakor akkor is csökken,
   ha semmi új információ nem kerül be. A fő mérőszám itt a cellaszintű igazsággal számolt MAE_w60.
2. **A régi modell befagyasztva (az issue csővezetéke).**
   - A 13 csatorna ára +0,012 … +0,024 MAE_w60.
   - Az issue kontroll-ellenőrzése (4. fejezet, 6. pont) az előre rögzített tűrésen belül átmegy (0,01 MAE_w; közel
     egyenletes: +0,0059 [+0,0047; +0,0072]), de az eltérés nem nulla: a veszteség az 1 m-nél távolabbi záporoknál is
     ott van.
   - A modell sosem látott csatorna-platókat.
3. **A régi modell felosztásonként finomhangolva** (1 epoch; a 60 réteg ugyanígy).
   - A kontroll rendben van, a 13 csatorna ára +0,0016 … +0,0026 MAE_w60 (1–1,6%).
   - Ennek a nyereségnek ára van, amit a MAE_w60 nem mutat: a finomhangolt háló az összevont cellákat a nagyobb
     zápornak adja. A közös tornyú eseményeken a kisebb zápor energiájának mediánban 39–47%-át elveszíti (befagyasztva
     0,5–0,7%-át, 60 rétegen 3–4%-át); a kiolvasásra felkészített modell 52–55%-át; az új architektúránál nincs ilyen
     torzítás (teszt fejezet, „Az energiaszétosztás”).
   - Az impulzusbecslő σ68-a 10,5%-ról 11,5 … 12,0%-ra nő (a DP ≤ 6 a legjobb).
   - A szögbecslő σ68-a 1,00-ről 1,13 … 1,30 mrad-ra nő (a 2 rétegű első csatornák a legjobbak, a közel egyenletes a
     legrosszabb).
4. **A felosztás megválasztása kevéssé számít:** az értelmes 13 csatornás felosztások minden modellnél 0,001–0,0015-ön
   belül vannak egymáshoz.
   - A robusztus választás a **DP ≤ 6 (3 3 3 3 3 4 5 6 6 6 6 6 6)**:
     - legnagyobb lemaradása 0,0004 öt modellfutáson és 35 felosztáson (a finomhangolt régi modellel együtt 0,0008, 7
       felosztáson);
     - mindhárom befagyasztott seedben a legjobb;
     - az impulzusbecslőnek is a legjobb 13 csatornás felosztás.
   - Az issue ±1-es finomítása (befagyasztott modell, 3 seed, csak akkor lép, ha a párosított intervallum kizárja a
     0-t) három lépésben a **P*_I = 3 4 2 3 3 4 6 5 6 6 5 7 6** felosztáshoz vitte a DP ≤ 6-ot: 0,17213 a 0,17255 helyett,
     −0,0004.
   - Az új architektúra három seedjére átlagolva neki is a DP ≤ 6 a legjobb 13 csatornás felosztása (+0,0003 a saját
     60 rétegéhez képest).
5. **Az orákulum.**
   - A saját optimuma (23 rétegű utolsó csatornával) minden futásban lemarad.
   - A legszélesebb csatornára adott korlát lazításával az η csökken, de egyik modell sem javul.
   - Az issue „front coarse” 2/3/8 sorrendje egy modell kivételével mindenhol a legrosszabb hardveres sorrend.
6. **II. fázis.**
   - A (legfeljebb 10 réteg csatornánként): az ára az issue értelmében (5.2 pont) **nulla**, mert a P*_I (legszélesebb
     csatornája 7 rétegű) és a DP ≤ 6 eleve teljesíti. Az orákulum saját optimuma az A korláttal,
     3 2 2 2 2 2 3 3 4 7 10 10 10, befagyasztva +0,0012 MAE_w60-nal marad el a P*_I-tól.
   - B (2/3/8): a cserés finomítás után a legjobb sorrend a hw best #3 = 3 2 2 2 3 2 3 3 8 8 8 8 8; egyetlen csere sem
     javít rajta szignifikánsan. A P*_I-hoz képest befagyasztva +0,0012 MAE_w60-ba kerül.
7. **Új architektúra a detektor felbontásán** (az issue C opciója, 4. lépés).
   - Az xyclsz3 60 rétegen 0,105–0,109 MAE_w60-at ér el (a régi modell 0,161), és felére csökkenti az energiahibát.
   - Mivel használja a mélységet, a 13 csatorna neki többe kerül: kb. +0,0045-be (4,5%).

## Adat

- **Párok:** a kiegyensúlyozott proton párok, `pp_k0.2` (`lib/pairgen`).
  - 100 000 pár: 70 000 tanító, 15 000 val_opt, 15 000 teszt.
  - 0 és 80 GeV/c között minden 1 GeV/c-s impulzuscellában ugyanannyi pár van, és a cellán a 0–40 %-os cella-Jaccard átfedési osztályok osztoznak.
  - Egyetlen zápor sincs két halmazban.
- **Közös cellák:** a két zápor által elért cella egy cella E_A + E_B energiával, ahogy egy kiolvasás látja. Az igazság az energiával súlyozott A-arány.

## Modellek (2. lépés)

- **Melyek:** a lib kilenc régi modellje (szegmentáció, θ polárszög, impulzus; mindegyik absolute, trans és local koordinátákban), a régi architektúrával, bemeneti transzformációkkal és tanítási beállításokkal, ezeken a párokon újratanítva (`lib/scripts/retrain_old_models.py`).
  - Az absolute koordinátás szegmentálónak (a kiolvasás-vizsgálat modelljének) 0., 1. és 2. seedje van. Teszten a kiválasztási pontszám 0,1885 / 0,1878 / 0,1884.
  - Az absolute koordinátás impulzus- és szögmodellnek a 0. seedje van. A teszt párokon (30 000 zápor, külön sorokkal)
    az impulzus MAE 3,90 GeV/c (R² 0,897, medián |hiba| 1,83 GeV/c), a θ MAE pedig 1,11 mrad (medián 0,63 mrad).
  - A hat trans/local modellnek a 0. seedje van.
  - Mind a kilenc teszteredménye (`lib/cache/retrained/pp_k0.2/*/test/metrics.json`; szegmentálás: energiával súlyozott
    voxel-MAE; szög: θ MAE, zárójelben a medián; impulzus: MAE és R²):

    | modell | absolute | trans | local |
    |---|---|---|---|
    | szegmentálás | 0,0990 / 0,0975 / 0,0986 (seed 0/1/2) | 0,1171 | 0,1498 |
    | θ polárszög | 1,11 mrad (0,63) | 20,6 mrad (8,4) | 2,43 mrad (0,99) |
    | impulzus | 3,90 GeV/c, R² 0,897 | 3,42 GeV/c, R² 0,914 | 3,33 GeV/c, R² 0,918 |
  - A 2026-09-24-i eredeti modellek (`lib/README.md`) absolute koordinátában ezt közölték: szegmentálás 0,126, θ
    1,96 mrad, impulzus 1,18 GeV/c, R² 0,879. Ezek nem vethetők össze egy az egyben:
    - a régebbi, kombinált proton-eseményeken mérték őket, 0–20 GeV/c-n, más átfedési összetétellel;
    - a szög- és az impulzusmodell használta a contribution time-ot;
    - a szegmentálás száma találat-szintű, nem voxel-szintű;
    - az impulzus GeV/c-ben mért MAE-je nő az impulzustartománnyal (itt 0–80 GeV/c); az R² a közelebbi összevetés.
    - Az eredeti proton-checkpointok nincsenek ebben a mappában, így ezeken a párokon nem lehetett újra kiértékelni őket.
- **Contribution time nélkül:**
  - a szögmodell időcsatornája és az energiamodell idő-jellemzője ki van kapcsolva (`USE_TIME_CHANNEL`, `USE_TIME_FEATURE`);
  - a szegmentáció sosem használta.
- **Trans/local szegmentáció:** ezek a keretek minden találatot az őt keltő részecske keretében ábrázolnak, tehát bemenetként használják az igazságot. Visszatanítom őket, de a kiolvasás vizsgálatában nem használhatók.

## Kiolvasás (az issue csővezetéke, `lib/pairgen/readout.py`)

1. Tornyonként és csatornánként összeadódnak a csatorna rétegeinek lineáris energiái (A és B külön az igazsághoz).
   - Zéró-elnyomási küszöb csak az összegre hatna; itt nincs.
   - Rétegenkénti kalibráció nincs: mind a 60 réteg mintavételezése azonos.
2. Uniform Broadcast: a csatorna minden rétege E_chan / w_c energiát kap.
3. Ezután változatlanul futnak a modell saját transzformációi: sztenderdizált koordináták, 32³ voxel, energiaskálázás.

A befagyasztott szegmentációs modell voxelenként jósol. Egy csatornacella jóslata a visszavetített találatai átlaga.

## Mérőszámok (az issue 3.1 pontja, `lib/scripts/readout13_frozen.py`)

Eseményenként, a jobban illő A/B-irányításban (a hálók tetszőlegesen címkézik a két záport):
- MAE_w = Σ E_chan |f̂_A − f_A| / E_tot;
- a rekonstruált zápor-energia, Ê_A = Σ f̂_A E_chan, E_A-hoz viszonyítva: medián |Ê_A / E_A − 1| és az átlagos torzítás;
- a határozottság, ⟨|2 f̂_A − 1|⟩.

Impulzus és zápor-távolság (D) szerint is, párosított bootstrap intervallumokkal. A kontrollminta azok az események,
ahol A és B nem oszt tornyot: ott egyetlen felosztás sem kever össze semmit.

**MAE_w60, a fő mérőszám.** Az issue MAE_w-je a csatorna jóslatát a csatorna igazságával veti össze. A csatorna
igazsága azonban a felosztással együtt változik: egy széles csatorna átlagolja A-t és B-t, így az ezt az átlagot jósló
modell „helyesnek” számít.
- A MAE_w ezért akkor is a durvítást jutalmazza, ha semmi új információ nem kerül be. Ha a befagyasztott modell saját
  60 rétegű jóslatait az orákulum-optimum csatornáira átlagoljuk, a MAE_w 0,1610-ről 0,1566-ra csökken, a MAE_w60
  viszont 0,1610 marad (`lib/scripts/readout13_metric_check.py`, seed 0, val_opt).
- A MAE_w60 egy csatorna minden eredeti cellájának (torony × réteg) a csatorna jóslatát adja, és ezt a cella saját
  igazságával veti össze: Σ E_cella |f̂_csatorna − f_cella| / E_tot. Az igazság minden felosztásra ugyanaz, és a csatorna
  okozta keveredés hibának számít.
- A MAE_w-t a táblázatok továbbra is közlik.

## Protokollok: mit jelent „a modell a kiolvasással”

Ugyanazokat a felosztásokat ötféleképpen mérjük, hogy szétváljon a kiolvasás okozta információvesztés attól, amire a
modellt tanították:

| protokoll | modell | mit mutat |
|---|---|---|
| befagyasztott | a régi 60 rétegű szegmentáló modell: kiolvasás → Uniform Broadcast → a saját transzformációi (az issue csővezetéke) | az issue kérdése szó szerint; benne van az is, hogy a modell sosem látott csatorna-platókat |
| profil-visszavetítés | mint a befagyasztott, de a csatorna energiáját a tanító átlagos mélységprofilja osztja szét | megváltoztatja-e a visszavetítés módja a sorrendet |
| finomhangolt (ft) | a régi modell, 1 epoch 20 ezer tanító páron az adott felosztás kiolvasásával, LR 1e-4; kontrollként a 60 réteg ugyanígy finomhangolva | a felosztás ára, ha a modell már látta |
| kiolvasásra felkészített | a régi architektúra nulláról, vegyes felosztások kiolvasásán tanítva (60 réteg, Dirichlet 13 csatorna, 2/3/8 sorrendek, jelöltek ±1 réteg) | egy modell minden felosztásra; ez rangsorolta a keresés 35 kezdő felosztását |
| új architektúra | a 4. lépés (lent), ugyanazon a keveréken tanítva | egy erősebb modell is ugyanígy rangsorol-e |

## A régi modell befagyasztva (az issue csővezetéke): három seed (`lib/scripts/readout13_seeds.py`)

A betanított `segmentation_absolute` a 0., 1. és 2. seeddel, val_opt (15 000 pár), Uniform Broadcast. A Δ a 60 rétegű
referenciától vett eltérés, seedenként ugyanazokon az eseményeken, a seedekre átlagolva. Az issue kontrollja a
D > 1000 mm (4750 esemény). A teljes táblázat: `results/readout13/pp_k0.2/frozen_val_seeds/summary.md`.

| felosztás | szélességek | MAE_w60, seed 0 / 1 / 2 | Δ a 60 réteghez [95 %] | Δ a D > 1000 mm kontrollon | hány seedben a legjobb |
|---|---|---|---|---|---|
| 60 réteg (referencia) | 60 × 1 | 0,1610 / 0,1597 / 0,1612 | – | – | – |
| DP, legszélesebb csatorna ≤ 6 | 3 3 3 3 3 4 5 6 6 6 6 6 6 | 0,1725 / 0,1726 / 0,1726 | +0,0119 [+0,0114, +0,0125] | +0,0037 [+0,0030, +0,0044] | 3/3 |
| DP, legszélesebb csatorna ≤ 8 | 3 3 2 2 2 3 3 4 6 8 8 8 8 | 0,1731 / 0,1731 / 0,1732 | +0,0125 [+0,0119, +0,0130] | +0,0043 [+0,0036, +0,0050] | 0/3 |
| hw best #1 (2/3/8) | 3 2 2 2 2 3 3 3 8 8 8 8 8 | 0,1735 / 0,1735 / 0,1731 | +0,0127 [+0,0121, +0,0133] | +0,0048 [+0,0040, +0,0056] | 0/3 |
| közel egyenletes | 5 4 5 4 5 5 4 5 5 4 5 4 5 | 0,1731 / 0,1735 / 0,1740 | +0,0129 [+0,0123, +0,0135] | +0,0043 [+0,0036, +0,0051] | 0/3 |
| egyenlő energia-kvantilisek | 3 3 1 2 2 2 2 3 3 4 5 9 21 | 0,1731 / 0,1745 / 0,1732 | +0,0129 [+0,0123, +0,0135] | +0,0056 [+0,0048, +0,0064] | 0/3 |
| DP, legszélesebb csatorna ≤ 10 (az orákulum optimuma az A korláttal) | 3 2 2 2 2 2 3 3 4 7 10 10 10 | 0,1735 / 0,1740 / 0,1737 | +0,0131 [+0,0125, +0,0137] | +0,0052 [+0,0045, +0,0060] | 0/3 |
| hw front fine (issue) | 2 2 2 2 3 3 3 3 8 8 8 8 8 | 0,1741 / 0,1738 / 0,1736 | +0,0132 [+0,0126, +0,0138] | +0,0053 [+0,0045, +0,0061] | 0/3 |
| DP-optimum (orákulum) | 3 2 2 2 2 2 2 2 3 4 5 8 23 | 0,1737 / 0,1754 / 0,1741 | +0,0138 [+0,0131, +0,0144] | +0,0069 [+0,0061, +0,0078] | 0/3 |
| hw front coarse (issue) | 8 8 8 8 8 3 3 3 3 2 2 2 2 | 0,1815 / 0,1822 / 0,1812 | +0,0210 [+0,0203, +0,0218] | +0,0098 [+0,0088, +0,0109] | 0/3 |
| DP l_var=0 l_shape=4 | 1 1 1 1 1 2 2 2 2 3 4 7 33 | 0,1839 / 0,1882 / 0,1811 | +0,0237 [+0,0229, +0,0246] | +0,0190 [+0,0177, +0,0202] | 0/3 |

- **Az issue kontroll-ellenőrzése csak a tűrése miatt megy át.** Az előre rögzített tűréssel (0,01 MAE_w, 0,02 a medián
  |Ê_A/E_A − 1|-ben) a közel egyenletes felosztás belül van: +0,0059 [+0,0047; +0,0072] a val_opt közös torony nélküli
  eseményein (seed 0, `results/readout13/pp_k0.2/checks.json`). Az eltérés viszont nem nulla: ha a két zápor több mint
  1 m-re van egymástól, minden felosztás akkor is veszít +0,004 és +0,019 MAE_w60 között. A befagyasztott modell sosem
  látott csatorna-platókat, így a vesztesége nagyrészt nem a felosztás által elvett információ.
- **A sorrend a seedeken át stabil.** A DP ≤ 6 mindhárom seedben a legjobb 13 csatornás felosztás.
- **A visszavetítés módja nem számít.** Ha a csatorna energiáját a tanító átlagos mélységprofilja osztja szét az
  egyenletes helyett (seed 0, 9 felosztás), az eseményenkénti MAE_w60 átlagosan 0,001-gyel mozdul. Az átlagok legfeljebb
  0,0001-gyel változnak (a 33 rétegű hátsó csatornánál 0,001-gyel), és a sorrend ugyanaz (Spearman 0,98).

**Miért különböznek ilyen kevéssé a felosztások ennél a modellnél?** Ha a befagyasztott modell saját 60 rétegű
jóslatait egy felosztás csatornáira átlagoljuk (új futtatás nélkül), a MAE_w60 mind a 26 jelölt 13 csatornás
felosztásnál legfeljebb 0,00004-gyel változik, és még egyetlen, mind a 60 réteget összefogó csatornánál is csak
0,0009-cel. Ugyanezzel az átlagolással a MAE_w 0,0044–0,0095-tel csökken (`metric_check.md`, seed 0). A modell jóslatai
egy tornyon belül alig változnak a mélységgel, vagyis kevés hosszirányú információt használ. Az igazság viszont függ a
mélységtől: az orákulum szerint az összekevert energia aránya 0,026 60 réteggel és 0,072 egy csatornával.

## A régi modell felosztásonként finomhangolva: három seed

Minden felosztás ugyanazt a rövid finomhangolást kapta: 1 epoch 20 000, vele kiolvasott tanító páron, LR 1e-4; a
checkpointot 3000 másik tanító pár alapján választottuk. Kontrollként a 60 réteg ugyanígy finomhangolva. Táblázat:
`results/readout13/pp_k0.2/ft_val_seeds/summary.md`.

| felosztás | MAE_w60, seed 0 / 1 / 2 | Δ a (finomhangolt) 60 réteghez [95 %] | Δ a D > 1000 mm kontrollon |
|---|---|---|---|
| 60 réteg (referencia, finomhangolva) | 0,1608 / 0,1593 / 0,1610 | – | – |
| egyenlő energia-kvantilisek | 0,1621 / 0,1610 / 0,1627 | +0,0016 [+0,0010, +0,0021] | −0,0000 [−0,0004, +0,0003] |
| DP, legszélesebb csatorna ≤ 10 | 0,1618 / 0,1613 / 0,1628 | +0,0016 [+0,0011, +0,0022] | −0,0002 [−0,0006, +0,0002] |
| hw best #1 (2/3/8) | 0,1626 / 0,1612 / 0,1630 | +0,0019 [+0,0014, +0,0025] | +0,0001 [−0,0002, +0,0005] |
| hw front fine (issue) | 0,1627 / 0,1628 / 0,1624 | +0,0023 [+0,0017, +0,0029] | +0,0000 [−0,0004, +0,0004] |
| DP, legszélesebb csatorna ≤ 6 | 0,1628 / 0,1624 / 0,1628 | +0,0023 [+0,0018, +0,0029] | +0,0001 [−0,0003, +0,0005] |
| közel egyenletes | 0,1626 / 0,1622 / 0,1632 | +0,0023 [+0,0017, +0,0030] | −0,0003 [−0,0006, +0,0001] |
| DP-optimum (orákulum) | 0,1642 / 0,1623 / 0,1623 | +0,0026 [+0,0020, +0,0032] | +0,0001 [−0,0003, +0,0005] |

- **Az issue kontroll-ellenőrzése itt rendben van.** A kontrollmintán minden Δ nulla a saját intervallumán belül: a
  finomhangolás után a veszteség azokból az eseményekből jön, ahol a felosztás tényleg összekeveri A-t és B-t.
- **A 13 csatorna ára ennél a modellnél** +0,0016 és +0,0026 MAE_w60 között van (a 60 rétegű érték 1–1,6%-a).
- **Egyik felosztás sem nyer minden seedben.** Seedenként felváltva a kvantilis, a DP ≤ 10 és a DP-optimum a legjobb.
  A csoporton belüli különbségek (≤ 0,001) a seedek közötti szórás nagyságrendjébe esnek.

## A legszélesebb csatorna (mindig 13 csatorna): `lib/scripts/readout13_width_table.py`

Az orákulum-optimum, ha minden csatorna legfeljebb W réteg széles (W = 5 … 20), és korlát nélkül. A W = 10 az issue
II. fázisának A pontja. Val_opt, seed 0; Δ ugyanannak a modellnek a W ≤ 6 felosztásához képest:

| legszélesebb csatorna ≤ W | szélességek, elölről hátra | η (orákulum) | befagyasztott régi modell | Δ | xyclsz2 | Δ | xyclsz3 | Δ |
|---|---|---|---|---|---|---|---|---|
| 5 | 5 3 3 4 5 5 5 5 5 5 5 5 5 | 0,279 | 0,1732 | +0,0006 | 0,1401 | +0,0006 | 0,1107 | +0,0010 |
| 6 | 3 3 3 3 3 4 5 6 6 6 6 6 6 | 0,245 | 0,1725 | – | 0,1395 | – | 0,1097 | – |
| 7 | 3 3 2 2 3 3 4 5 7 7 7 7 7 | 0,229 | 0,1734 | +0,0009 | 0,1401 | +0,0006 | 0,1099 | +0,0001 |
| 8 | 3 3 2 2 2 3 3 4 6 8 8 8 8 | 0,219 | 0,1731 | +0,0005 | 0,1402 | +0,0007 | 0,1098 | +0,0001 |
| 9 | 3 2 2 2 2 3 3 4 5 7 9 9 9 | 0,213 | 0,1730 | +0,0005 | 0,1404 | +0,0009 | 0,1095 | −0,0003 |
| 10 (a II. fázis A korlátja) | 3 2 2 2 2 2 3 3 4 7 10 10 10 | 0,208 | 0,1735 | +0,0010 | 0,1408 | +0,0013 | 0,1098 | +0,0001 |
| 12 | 3 2 2 2 2 2 3 3 4 5 8 12 12 | 0,202 | 0,1732 | +0,0006 | 0,1409 | +0,0014 | 0,1097 | −0,0000 |
| 15 | 3 2 2 2 2 2 2 3 3 4 7 13 15 | 0,197 | 0,1737 | +0,0012 | 0,1409 | +0,0015 | 0,1098 | +0,0001 |
| 20 | 3 2 2 2 2 2 2 3 3 4 6 9 20 | 0,193 | 0,1732 | +0,0006 | 0,1409 | +0,0014 | 0,1098 | +0,0001 |
| nincs korlát (DP-optimum) | 3 2 2 2 2 2 2 2 3 4 5 8 23 | 0,192 | 0,1737 | +0,0012 | 0,1413 | +0,0018 | 0,1100 | +0,0003 |

- Az orákulum η-ja a korlát lazításával monoton csökken, de egyik modell sem javul korlát nélkül.
- A befagyasztott régi modellnél és az xyclsz2-nél a korlát nélküli optimum szignifikánsan rosszabb a W ≤ 6-nál. Az
  xyclsz3-nál 6 és 20 között minden korlát ±0,0003-on belül ugyanazt adja; csak a W ≤ 5 rosszabb, mert 5 rétegű első
  csatornát kényszerít.
- Az intervallumok (párosított bootstrap, 95%): `results/readout13/pp_k0.2/width_table.md`.

## Az issue kontrollmintája és a veszteség a keveredés szerint (az issue 3.3 pontja)

**A kontrollminta.**
- Az issue a D > 1000 mm eseményeket veszi ΔO = 0 mintának, és kéri annak ellenőrzését, hogy ezeknél O1 = 0, vagyis A
  és B nem oszt tornyot.
- Nem mindegyiknél teljesül: a D > 1000 mm-es 20 632 tanító eseményből 4748 (23%) oszt tornyot (val 1037/4750, test
  1092/4799).
- Minden felosztásra a pontos ΔO = 0 minta a közös torony nélküli események (O1 = 0): a train 22,9%-a, a val_opt és a
  test 25%-a. Mindkét mintát közöljük; a táblázatokban a „kontroll” az utóbbi.

**Az orákulum csak az átfedő eseményeken.**
- O1 > 0 feltétellel (a tanító párok 77,1%-a): O60 = 0,0337 és O1 = 0,0934 (0,0260 és 0,0720 helyett).
- Minden O ugyanazzal az 1,297-es szorzóval nő, így az η nem változik.

**A veszteség a keveredés szerint** (`lib/scripts/readout13_decompose.py`, MAE_w60, seed 0–2, val_opt).
- Egy tipikus jelölt felosztásnál az események 28%-ánál ΔO = 0.
- **Befagyasztott modell:** a veszteség már ΔO = 0-nál megvan (+0,006 … +0,022), és a ΔO-val negatívan korrelál
  (−0,09 … −0,16).
- **Finomhangolt modell:** a veszteség ΔO = 0-nál ±0,0005-ön belül nulla, és a ΔO-val pozitívan korrelál
  (+0,04 … +0,07).
- **A ΔO-ban nem monoton, ellentétben az issue várakozásával.** A finomhangolt DP ≤ 6-nál, ΔO-binenként
  [0, 1e-12) / (0, 0,002) / [0,002, 0,005) / [0,005, 0,01) / [0,01, 0,02) / ≥ 0,02 a veszteség
  −0,0002 / −0,0003 / +0,009 / +0,014 / +0,002 / +0,003.
  Kis keveredésnél van a csúcs, a legnagyobb keveredésnél alacsony. Ott a záporok annyira átfednek, hogy a 60 rétegű
  modell saját hibája már 0,35–0,41 (30–40%-os átfedési osztály).

**Impulzus és távolság szerint** (`lib/scripts/readout13_bins.py`; finomhangolt régi modell, 3 seed; táblázatok:
`ft_val_seeds/bins.md` és `frozen_val_seeds/bins.md`).

| események | DP ≤ 6 | DP ≤ 10 | hw best #1 | közel egyenletes | DP-optimum |
|---|---|---|---|---|---|
| nagyobb impulzus 0–20 GeV/c (974) | −0,0010 | −0,0007 | −0,0006 | −0,0012 | −0,0005 |
| nagyobb impulzus 20–40 GeV/c (2807) | −0,0012 | −0,0011 | −0,0008 | −0,0010 | −0,0004 |
| nagyobb impulzus 40–80 GeV/c (11 219) | +0,0035 | +0,0025 | +0,0028 | +0,0035 | +0,0036 |
| D < 100 mm (4075) | −0,0030 | −0,0031 | −0,0031 | −0,0030 | −0,0031 |
| D 100–300 mm (3225) | +0,0116 | +0,0090 | +0,0099 | +0,0120 | +0,0118 |
| D 300–1000 mm (2950) | +0,0031 | +0,0030 | +0,0031 | +0,0034 | +0,0045 |
| D > 1000 mm (4750) | +0,0001 | −0,0002 | +0,0001 | −0,0003 | +0,0001 |

- A táblázat a MAE_w60 eltérését mutatja a finomhangolt 60 réteghez képest.
- Az ár azokban a párokban jelentkezik, ahol az egyik zápor 40 GeV/c fölötti, és ahol a záporok 100–300 mm-re vannak
  egymástól.
- Szinte egybeeső záporoknál (D < 100 mm) a MAE_w60 a kiolvasás után kicsit kisebb. Közben az energiamegosztásuk
  romlik: a medián abs(Ê_A/E_A − 1) 0,53-ról 0,71–0,76-ra nő.

## Melyik felosztás van minden modellnél közel a legjobbhoz (`lib/scripts/readout13_consensus.py`)

Minden futásnál (modell és protokoll) egy felosztás lemaradása a MAE_w60-ja mínusz a futás legjobb felosztásáé, a
val_opt eseményeken párosítva. A futások:
- a befagyasztott régi modell (3 seed);
- a kiolvasásra felkészített régi modell;
- az xyclsz v1;
- az xyclsz2 és az xyclsz3 (evolúciós keresésük gyorsítótára, amely minden kezdő felosztást tartalmaz).

Mindegyik 35 felosztást értékelt ki; ezeket a szélességeik alapján párosítjuk. A táblázat a futásokon vett legnagyobb
lemaradás (minimax) szerint rendez; az első sorok:

| felosztás | szélességek | befagyasztott (3 seed) | felkészített | v1 | v2 | v3 | legnagyobb lemaradás | hány futásban holtverseny a legjobbal |
|---|---|---|---|---|---|---|---|---|
| DP, legszélesebb csatorna ≤ 6 | 3 3 3 3 3 4 5 6 6 6 6 6 6 | 0 | +0,0004 | 0 | 0 | +0,0003 | **+0,0004** | 4/5 |
| DP, legszélesebb csatorna ≤ 8 | 3 3 2 2 2 3 3 4 6 8 8 8 8 | +0,0006 | +0,0003 | +0,0006 | +0,0007 | +0,0004 | +0,0007 | 0/5 |
| DP, legszélesebb csatorna ≤ 7 | 3 3 2 2 3 3 4 5 7 7 7 7 7 | +0,0009 | +0,0003 | +0,0002 | +0,0006 | +0,0005 | +0,0009 | 1/5 |
| DP, legszélesebb csatorna ≤ 9 | 3 2 2 2 2 3 3 4 5 7 9 9 9 | +0,0004 | +0,0006 | +0,0006 | +0,0009 | +0,0001 | +0,0009 | 2/5 |
| legjobb 2/3/8 sorrendek (hw #1 … #10, Pareto, front fine) | pl. 3 2 2 2 2 3 3 3 8 8 8 8 8 | +0,0008 … +0,0015 | +0,0003 … +0,0006 | +0,0001 … +0,0010 | +0,0009 … +0,0013 | +0,0001 … +0,0007 | +0,0012 … +0,0015 | 0–2/5 |
| DP, legszélesebb csatorna ≤ 10 (az orákulum optimuma az A korláttal) | 3 2 2 2 2 2 3 3 4 7 10 10 10 | +0,0012 | +0,0003 | +0,0007 | +0,0013 | +0,0004 | +0,0013 | 0/5 |

Teljes táblázat: `results/readout13/pp_k0.2/consensus_frozen3_aware_v1_v2_v3_bywidths.md`. A 7 finomhangolt
felosztásra hatodik futásként a finomhangolt régi modellt (3 seed) is hozzávéve: a DP ≤ 6 legnagyobb lemaradása 0,0008
(a finomhangolt futásból), a DP ≤ 10-é és a legjobb 2/3/8 sorrendé 0,0013, az orákulum-optimumé 0,0019
(`consensus_frozen3_ft3_v1_v2_v3.md`).

- **Az értelmes felosztások közötti különbség minden modellnél kicsi:** ≤ 0,001–0,0015 MAE_w60, miközben a finomhangolt
  régi modellnél a teljes 60 → 13 ár 0,0016–0,0026.
- **A 2/3/8 megkötés ára kb. 0,001 MAE_w60** a legjobb szabad felosztáshoz képest.
- **A biztos vesztesek egy modell kivételével mindenütt ugyanazok:**
  - az issue „front coarse” sorrendje (8 8 8 8 8 3 3 3 3 2 2 2 2): +0,008 … +0,010; a kivétel a kiolvasásra
    felkészített régi modell;
  - a nagyon hosszú (28–33 rétegű) hátsó csatornás felosztások: +0,002 … +0,012;
  - az xyclsz3-nál a durva eleje: közel egyenletes +0,002, W ≤ 5 +0,001.
- **A kiolvasásra felkészített régi modell szinte közömbös:** mind a 35 felosztás 0,001-en belül van.

## Az impulzus- és a szögbecslő a kiolvasás után (a Teams-kritika)

A betanított `energy_absolute` és `angle_absolute` (seed 0) mindegyik záporból a saját kiolvasását kapja: a
csatornaösszegeket, Uniform Broadcastot, majd a saját transzformációikat. Ez tökéletes szegmentálást feltételez, így
csak az látszik, mit tesz a kiolvasás a becslőkkel.

| felosztás | impulzus σ68 (relatív), befagyasztva | medián, befagyasztva | impulzus σ68, finomhangolva | medián, finomhangolva |
|---|---|---|---|---|
| 60 réteg (referencia) | 0,104 | +0,002 | 0,105 | +0,006 |
| DP, legszélesebb csatorna ≤ 6 | 0,803 | +0,509 | **0,115** | +0,004 |
| közel egyenletes | 0,803 | +0,495 | 0,115 | −0,000 |
| DP, legszélesebb csatorna ≤ 10 | 1,086 | +0,631 | 0,117 | +0,004 |
| hw best #1 (2/3/8) | 0,959 | +0,576 | 0,117 | +0,005 |
| DP-optimum (orákulum) | 1,273 | +0,686 | 0,120 | −0,003 |
| hw front fine (issue) | 0,938 | +0,570 | 0,116 | −0,002 |

- **Befagyasztva az impulzusbecslő szétesik a kiolvasáson:** a medián +50 … +81% (front coarse +64%, a 33 rétegű hátsó
  csatornás DP +81%). Sosem látott visszavetített találatokat; ez ugyanaz az eloszláson kívüli hatás, mint a
  szegmentálónál, csak sokkal erősebben.
- **Ugyanazzal a rövid finomhangolással, mint a szegmentáló** (1 epoch, 20 000 tanító pár, kontrollként a 60 réteg) a
  torzítás eltűnik, a σ68 pedig 10,5%-ról 11,5 … 12,0%-ra nő.
- **Itt is a DP ≤ 6 a legjobb 13 csatornás felosztás, és az orákulum-optimum a legrosszabb.** Az orákulum-optimum utolsó
  csatornája 23 rétegű.
- **A polárszög-becslő** (θ hibája, mrad):

| felosztás | σ68, befagyasztva | medián, befagyasztva | σ68, finomhangolva | medián, finomhangolva |
|---|---|---|---|---|
| 60 réteg (referencia) | 1,006 | +0,011 | 1,003 | +0,010 |
| DP, legszélesebb csatorna ≤ 6 | 1,353 | +0,567 | 1,154 | +0,048 |
| hw front fine (issue) | – | – | 1,128 | +0,049 |
| DP-optimum (orákulum) | – | – | 1,129 | +0,037 |
| DP, legszélesebb csatorna ≤ 10 | – | – | 1,131 | +0,041 |
| hw best #1 (2/3/8) | – | – | 1,143 | +0,032 |
| közel egyenletes | – | – | 1,296 | +0,047 |

  - Befagyasztva a szög +0,57 mrad torzítást kap.
  - Finomhangolva a σ68 1,00-ről 1,13 … 1,30 mrad-ra nő.
  - Itt azok a felosztások a legjobbak, amelyeknek az első csatornái 2 rétegűek, a közel egyenletes (5 rétegű első
    csatornák) pedig egyértelműen a legrosszabb. A szögnél az első rétegek számítanak, az impulzusnál a DP ≤ 6 a legjobb.
  - A befagyasztott szögmodellt csak ezen a két felosztáson mértük: a lib 8-szoros teszt-idejű augmentációja miatt egy
    kiértékelés 23 percig tartott; azóta ez a kiértékelőben ki van kapcsolva.

## Orákulum és jelöltlista (tanító párok, `lib/scripts/readout13_oracle.py`)

- O60 = 0,0260 és O1 = 0,0720 (az összekevert energia aránya 60 réteggel és egyetlen csatornával).
- A tanító események 22,9 %-ában A és B nem oszt tornyot. Ezek a kontrollminta.
- Az issue két további additív költségét is számolom intervallumonként (definíciók a szkriptben):
  - W_var-f: az A-arány energiával súlyozott szórása a csatornán belül;
  - W_shape: mennyire tér el az egyenletes visszavetítés a valódi mélységi profiltól.
- Az O + l_var W_var-f + l_shape W_shape optimumai (DP egy súlyrácson) mind a Pareto-fronton vannak: 9 felosztás. Az issue három analitikus alapfelosztásával együtt ezek adják a jelöltlistát:

| felosztás | szélességek, elölről hátra | η | W_var-f | W_shape |
|---|---|---|---|---|
| DP, l_var=0 l_shape=0 | 3 2 2 2 2 2 2 2 3 4 5 8 23 | 0,192 | 0,00634 | 0,00435 |
| DP, l_var=0 l_shape=0.1 | 2 2 2 2 2 2 2 2 3 4 5 8 24 | 0,193 | 0,00635 | 0,00400 |
| DP, l_var=0 l_shape=0.5 | 1 2 2 2 2 2 2 2 3 3 5 8 26 | 0,198 | 0,00655 | 0,00380 |
| DP, l_var=0.25 l_shape=1 | 1 1 2 2 2 2 2 2 3 3 5 8 27 | 0,205 | 0,00675 | 0,00362 |
| DP, l_var=0 l_shape=1 | 1 1 1 2 2 2 2 2 3 3 5 8 28 | 0,212 | 0,00699 | 0,00350 |
| DP, l_var=0 l_shape=2 | 1 1 1 1 2 2 2 2 3 3 5 8 29 | 0,220 | 0,00723 | 0,00341 |
| DP, l_var=0.5 l_shape=4 | 1 1 1 1 1 2 2 2 3 3 5 8 30 | 0,228 | 0,00750 | 0,00335 |
| DP, l_var=0.1 l_shape=4 | 1 1 1 1 1 2 2 2 3 3 4 7 32 | 0,229 | 0,00754 | 0,00335 |
| DP, l_var=0 l_shape=4 | 1 1 1 1 1 2 2 2 2 3 4 7 33 | 0,233 | 0,00765 | 0,00333 |
| közel egyenletes | 5 4 5 4 5 5 4 5 5 4 5 4 5 | 0,305 | 0,01000 | 0,00677 |
| elöl sűrűbb geometriai (arány 1,25) | 1 1 1 2 2 3 3 4 5 7 8 10 13 | 0,234 | 0,00770 | 0,00392 |
| egyenlő energiakvantilisek | 3 3 1 2 2 2 2 3 3 4 5 9 21 | 0,198 | 0,00655 | 0,00455 |

**Az optimum függ az eseménykeveréktől** (`lib/scripts/readout13_oracle_groups.py`). Átfedési osztályonként és a pár
nagyobbik impulzusa szerint, minden csoport a saját O60-jával és O1-ével:

| csoport | események | optimum, szélességek | az optimum η-ja | az összesített optimum η-ja | nincs közös torony |
|---|---|---|---|---|---|
| mind | 70000 | 3 2 2 2 2 2 2 2 3 4 5 8 23 | 0,192 | 0,192 | 0,229 |
| osztály 0 % | 17544 | 5 2 4 3 3 4 2 4 5 6 8 6 8 | 0,019 | 0,046 | 0,914 |
| osztály 10 % | 17563 | 3 4 3 3 3 3 3 4 4 5 5 7 13 | 0,110 | 0,136 | 0,000 |
| osztály 20 % | 17086 | 2 3 2 2 2 2 3 3 3 4 5 8 21 | 0,187 | 0,190 | 0,000 |
| osztály 30 % | 13648 | 3 2 2 2 2 2 2 2 3 3 4 7 26 | 0,192 | 0,194 | 0,000 |
| osztály 40 % | 4159 | 2 2 2 1 1 1 2 2 2 2 3 5 35 | 0,187 | 0,203 | 0,000 |
| nagyobb p 0-20 GeV/c | 4544 | 1 1 1 1 1 1 1 2 2 2 3 5 39 | 0,132 | 0,188 | 0,279 |
| nagyobb p 20-40 GeV/c | 13169 | 2 2 2 2 2 2 2 2 2 3 4 7 28 | 0,170 | 0,175 | 0,250 |
| nagyobb p 40-80.01 GeV/c | 52287 | 3 2 2 2 2 2 2 3 3 4 5 8 22 | 0,196 | 0,197 | 0,220 |

- Kis impulzusnál (a záporok rövidek) finom eleje és hosszú hátsó csatorna (39 réteg) az optimális, nagy impulzusnál rövidebb hátsó csatorna (22).
- A kiegyensúlyozott párok kétharmadában a nagyobbik impulzus 40 GeV/c fölött van, így az összesített optimum ezt a csoportot követi.

## 4. lépés: új architektúra a detektor saját felbontásán (`lib/readout/xyclsz.py`, `lib/scripts/arch_pairs.py`)

A felhasználó ötlete: rétegenként (szeletenként) x–y konvolúció, szeletenként egy CLS-token, majd egy modell a z
mentén. Adatból számolt normalizálás vagy standardizálás nincs:
- a bemenetek fizikai egységben vannak: cellaenergia és rétegenkénti energia MeV-ben, a csatorna átlagos mélysége és
  szélessége (réteg / 60), a torony helye m-ben;
- a háló közvetlenül a kiolvasást látja: foglalt torony × csatorna cellánként egy token, a detektor felbontásán (nincs
  voxelrács és nincs visszavetítés).

**Tanítás és adat:**
- a záporok és párok a GPU-n vannak (`lib/readout/showers.PairStore`, DataLoader nélkül), ugyanazokon a kiegyensúlyozott
  tanító párokon, mint a régi modellek;
- energiával súlyozott bináris keresztentrópia, amely nem függ attól, melyik zápor az A;
- 8 epoch, one-cycle LR 3e-4;
- minden batch kiolvasása ugyanabból a felosztás-keverékből jön, mint a kiolvasásra felkészített régi modellé.

**Kiértékelés:** ugyanazok a val_opt események és mérőszámok, mint a régi modelleknél (MAE_w60, MAE_w, Ê_A). Az
eseményadatok a zápor-tárolóból jönnek, a régi modell kiértékelésével egyeztetve: ugyanazok a párok, átfedési
osztályok és kontrolljelzők, a D 1e-6 mm-en belül.

**Változatok:**
1. **xyclsz (v1):**
   - három 3×3-as x–y konvolúciós blokk a toronyrácson, ugyanazon csatorna cellái között, a csatorna mélységével és
     szélességével modulált súlyokkal;
   - minden szelet figyelmes összegzése egy CLS-tokenbe, plusz a szelet energiája, energiával súlyozott középpontja és
     szórása;
   - 4 rétegű transformer egy esemény CLS-tokenjei fölött (a z mentén);
   - a szelet-kontextus vissza a cellákhoz, tornyonkénti mélységi figyelem, még egy x–y lépés és cellánkénti fej.
   - 1,06 millió paraméter.
   - A cellák nem ismerték az abszolút helyüket, így nem tudták eldönteni, két különálló zápor közül melyikhez tartoznak.
2. **xyclsz2:** a v1, plusz a torony helye (x, y m-ben) bemenetként, és visszafelé minden cella eltolása a szelet és az
   egész esemény energia-középpontjától.
3. **xyclsz3:** a v2, a cellánkénti fej helyett eseményenként két „slottal” (slot attention): két tanult kezdő slot három
   körben verseng a cellákért (súly log(1 + E/MeV)), és egy cella A-részesedése a végső A-slotra és B-slotra irányuló
   figyelmének aránya. A cél, hogy egy zápor egyben kerüljön az egyik slotba.

**Eredmények (val_opt, seed 0, egyenként 8 epoch, ~1–1,5 óra a megosztott GPU-n).** MAE_w60 60 rétegen és kiolvasáson,
a betanított régi modell mellett:

| modell | paraméter | MAE_w60, 60 réteg | MAE_w60, 13 csatornás kiolvasások | medián abs(Ê_A/E_A − 1), 60 réteg |
|---|---|---|---|---|
| régi FractionResUNet3D (befagyasztva, seed 0) | 5,66 M | 0,1610 | 0,1725 … 0,1839 | 0,0456 |
| xyclsz v1 | 1,06 M | 0,1612 | 0,1555 … 0,1595 | 0,0702 |
| xyclsz2 | 1,06 M | 0,1427 | 0,1395 … 0,1428 (front coarse 0,1452) | 0,0452 |
| xyclsz3 | 1,17 M | **0,1092** | 0,1094 … 0,1116 (front coarse 0,1184) | **0,0228** |

Átfedési osztályonként, 60 rétegen (régi modell / xyclsz3):

| osztály | esemény | MAE_w60 | medián abs(Ê_A/E_A − 1) |
|---|---|---|---|
| 0% | 4074 | 0,0025 / 0,0051 | 0,0001 / 0,0006 |
| 10% | 4076 | 0,0419 / 0,0394 | 0,0091 / 0,0108 |
| 20% | 3676 | 0,3017 / 0,1916 | 0,3133 / 0,0755 |
| 30% | 2783 | 0,3472 / 0,2362 | 0,6054 / 0,0951 |
| 40% | 391 | 0,4076 / 0,2440 | 0,8252 / 0,0770 |

- **v1:** 60 rétegen nem volt jobb a régi modellnél (0,1612), és a 60 rétegű értéke a kiolvasási értékei fölött volt,
  vagyis nem használta ki a teljes bemenetet.
- **v2:** a cellák helye segített (0,1427), de a közös cellát nem vagy alig tartalmazó párokon még elmaradt a régi
  modelltől (0. és 10. osztály: 0,019 és 0,079).
- **v3:** a két slot rendbe tette a 0. és 10. osztályt, és minden átfedő osztályban javított.
- **A kiolvasás ára a v3-nál:** a v3-nak a 60 réteg a legjobb bemenet. Egy 13 csatornás kiolvasás +0,0002 … +0,002-be
  kerül neki, kivéve az issue „front coarse” sorrendjét (+0,009).

**Energiamegosztás átfedő pároknál** (20., 30., 40. osztály, 60 réteg), a medián Ê_A/E_A − 1, ha A a nagyobb, illetve a
kisebb zápor:
- a régi modell: +0,10/−0,34, +0,30/−0,69, +0,51/−0,86 (a nagyobb zápor energiát visz el a kisebbtől);
- az xyclsz3: −0,03/+0,06, −0,03/+0,05, −0,05/+0,10.

A határozottság, ⟨|2f̂ − 1|⟩, az igazsághoz (0,95, 0,88, 0,78) képest:
- a régi modell: 0,71, 0,80, 0,88;
- az xyclsz3: 0,71, 0,59, 0,45. Erős átfedésnél az xyclsz3 egyenletesebben osztja meg a cellákat, mint az igazság.

**A kiolvasás ára egy dedikált modellnél.** Az xyclsz3 egyetlen felosztáson tanítva, egyenként 8 epoch, val_opt, seed 0:

| amin tanítva | amin mérve | MAE_w60 | medián abs(Ê_A/E_A − 1) |
|---|---|---|---|
| csak 60 réteg | 60 réteg | **0,1052** | 0,0201 |
| csak DP ≤ 6 | DP ≤ 6 | 0,1101 | 0,0212 |
| vegyes felosztások | DP ≤ 6 | 0,1097 | 0,0211 |
| csak hw best #1 | hw best #1 | 0,1096 | 0,0213 |
| csak DP ≤ 6, csatornánként saját x–y szűrők (xyclsz4) | DP ≤ 6 | 0,1259 | 0,0308 |

- Ennél a modellnél a 13 csatorna ára kb. +0,0045 … +0,005 MAE_w60 (4–5%) a dedikált 60 rétegű modellhez képest. A régi
  modell finomhangolva +0,0023-at (1,4%) fizet; ő eleve kevesebbet használ a mélységből.
- A vegyes felosztásokon tanított modell DP ≤ 6-on ugyanolyan jó, mint a csak DP ≤ 6-on tanított (0,1097 vs 0,1101).
  60 rétegen a dedikált modell a jobb (0,1052 vs 0,1092).
- Dedikált modellel a hw best #1 2/3/8 sorrend ugyanolyan jó, mint a DP ≤ 6: 0,1096 vs 0,1101, mindkettő egy tanítási
  seeddel.
- A csatornánként saját x–y szűrők (xyclsz4, 5,1 M paraméter, a felhasználó változata) rosszabbul szerepeltek, mint a
  csatorna mélységével és szélességével hangolt közös szűrők: 0,1259 vs 0,1101, ugyanannyi, 8 epoch után. A tanítási
  vesztesége is magasabb maradt. Ezzel a kerettel a közös szűrő előnyösebb.

**Mennyire használják a modellek a mélységet** (csak diagnosztika, nem jelöltek). Kevesebb csatornát kiolvasva, az
xyclsz v1-gyel:
- MAE_w60: 0,244 1 csatornával, 0,219 2-vel, 0,198 3-mal, 0,171 6-tal, 0,157 13-mal;
- a padló (tökéletes csatornajóslat): 0,068, 0,062, 0,054, 0,040, 0,026.

A befagyasztott régi modellnél, ha a saját 60 rétegű jóslatait egyetlen, mind a 60 réteget összefogó csatornára
átlagoljuk, a MAE_w60 csak 0,0009-cel változik (lásd fent). Az új architektúra használja a hosszirányú információt, a
régi alig.

## A zárt teszt (`lib/scripts/readout13_test.sh`, egyszer lefuttatva 2026-12-02-án)

A végső listát a teszt előtt, kizárólag a val_opt alapján rögzítettük:
- a P*_I, az issue ±1-es eredménye;
- a DP ≤ 6, a modellek közötti választás;
- a DP ≤ 10, az orákulum optimuma a II. fázis A korlátjával (maga a P*_I is teljesíti az A-t);
- a hw best #3 (II. fázis B) és a hw best #1;
- az issue alapvonalai: közel egyenletes, front fine, front coarse;
- az orákulum-optimum, az egyenlő energia-kvantilisek és a front-dense geometric.

Mindegyiket egyszer értékeltük ki a 15 000 teszt páron, a vizsgálat összes modelljével; az új architektúrákat fp32-ben.

**A régi modell befagyasztva, 3 seed** (`frozen_test_final_seeds/summary.md`):

| felosztás | MAE_w60, seed 0 / 1 / 2 | Δ a 60 réteghez [95 %] | Δ a D > 1000 mm kontrollon |
|---|---|---|---|
| 60 réteg (referencia) | 0,1614 / 0,1600 / 0,1622 | – | – |
| **P*_I = 3 4 2 3 3 4 6 5 6 6 5 7 6** | 0,1726 / 0,1723 / 0,1726 | +0,0113 [+0,0107, +0,0118] | +0,0035 |
| DP ≤ 6 | 0,1727 / 0,1725 / 0,1731 | +0,0115 [+0,0110, +0,0121] | +0,0034 |
| egyenlő energia-kvantilisek | 0,1726 / 0,1736 / 0,1732 | +0,0119 | +0,0046 |
| hw best #3 (P*_2/3/8) | 0,1738 / 0,1731 / 0,1733 | +0,0121 | +0,0041 |
| hw best #1 | 0,1738 / 0,1733 / 0,1734 | +0,0123 | +0,0044 |
| DP ≤ 10 (az orákulum optimuma az A korláttal) | 0,1736 / 0,1735 / 0,1739 | +0,0124 | +0,0046 |
| közel egyenletes | 0,1735 / 0,1735 / 0,1745 | +0,0126 | +0,0037 |
| hw front fine (issue) | 0,1740 / 0,1736 / 0,1739 | +0,0126 | +0,0047 |
| DP-optimum (orákulum) | 0,1733 / 0,1748 / 0,1738 | +0,0127 | +0,0058 |
| front-dense geometric | 0,1752 / 0,1756 / 0,1754 | +0,0142 | +0,0054 |
| hw front coarse (issue) | 0,1807 / 0,1822 / 0,1815 | +0,0203 | +0,0088 |

**A régi modell finomhangolva, 3 seed** (`ft_test_final_seeds/summary.md`):
- Δ a finomhangolt 60 réteghez (0,1606) képest: DP ≤ 10 +0,0018, kvantilisek +0,0019, hw best #1 +0,0023, front fine
  +0,0026, közel egyenletes +0,0026, DP ≤ 6 +0,0028, az orákulum-optimum +0,0031.
- A kontrollon minden Δ 0 ±0,0005-ön belül.

**Az energiaszétosztás** (ellenőrizve 2026-12-02; teszt, a 11 244 közös tornyú esemény; a kisebb és a nagyobb impulzusú
zápor előjeles Ê/E − 1 mediánja; a statisztika seedenként, majd a seedek átlaga; a befagyasztott és a finomhangolt régi
modellnél a val 0,01-en belül egyezik):

| modell | felosztás | kisebb zápor | nagyobb zápor | határozottság | medián abs rel E_A |
|---|---|---|---|---|---|
| régi, befagyasztva (3 seed) | 60 réteg / hw best #1 / DP ≤ 6 | −0,040 / −0,005 / −0,006 | +0,013 / +0,002 / +0,003 | 0,84 / 0,78 / 0,78 | 0,214 / 0,196 / 0,200 |
| régi, finomhangolva (3 seed) | 60 réteg / hw best #1 / DP ≤ 6 | −0,034 / −0,392 / −0,465 | +0,011 / +0,065 / +0,073 | 0,84 / 0,92 / 0,92 | 0,208 / 0,368 / 0,381 |
| régi, kiolvasásra felkészített (seed 0) | 60 réteg / hw best #1 / DP ≤ 6 | −0,087 / −0,517 / −0,552 | +0,027 / +0,089 / +0,094 | 0,85 / 0,92 / 0,92 | 0,280 / 0,408 / 0,411 |
| xyclsz3, vegyes kiolvasások (3 seed)¹ | 60 réteg / hw best #1 / DP ≤ 6 | +0,010 / +0,013 / +0,013 | −0,004 / −0,006 / −0,006 | 0,75 | 0,050 / 0,049 / 0,049 |
| xyclsz3, dedikált (seed 0)¹ | 60 réteg / hw best #1 / DP ≤ 6 | +0,007 / +0,008 / +0,010 | −0,003 / −0,003 / −0,004 | 0,77 / 0,76 / 0,76 | 0,042 / 0,045 / 0,045 |

¹ Csak E_A-ból, azokon az eseményeken, ahol A a kisebb (nagyobb) zápor; A és B címkéje véletlen.

- 13 csatornás bemeneten tanítva a régi háló az összevont cellákat a nagyobb zápornak adja: a MAE_w60-a csökken, de a
  kisebb zápor energiájának nagy részét elveszíti. A fenti finomhangolt MAE_w60-árak ezt nem mutatják.
- A 13 csatornán befagyasztott régi hálónál és az új architektúránál, bármely kiolvasáson, nincs ilyen torzítás.
- Valószínű ok, nem teszteltük: a régi veszteség főleg energiával és átfedéssel súlyozott abszolút hibákból áll. Azokon a
  voxeleken, amelyeket az összevont bemenet nem különböztet meg, az abszolút hiba a medián aránynál a legkisebb, azaz
  mindent egy zápornak adva. Az új háló energiával súlyozott keresztentrópiája az átlagos aránynál a legkisebb.

**A hardverár** (az issue 5.4 pontja; befagyasztva, 3 seed, teszt; `frozen_test_final_s0/hwprice.md`):

| szint | szélességek | η | MAE_w | MAE_w60 | ár MAE_w60-ban a P*_I-hoz [95 %] | medián abs rel E_A | ár [95 %] |
|---|---|---|---|---|---|---|---|
| 60 réteg | 60 × 1 | 0 | 0,1612 | 0,1612 | −0,0113 [−0,0118, −0,0107] | 0,0457 | −0,0128 |
| P*_I | 3 4 2 3 3 4 6 5 6 6 5 7 6 | 0,251 | 0,1666 | 0,1725 | – | 0,0585 | – |
| az orákulum optimuma az A korláttal (P*_≤10 = P*_I, ár 0) | 3 2 2 2 2 2 3 3 4 7 10 10 10 | 0,208 | 0,1684 | 0,1737 | +0,0012 [+0,0009, +0,0015] | 0,0633 | +0,0048 [+0,0021, +0,0078] |
| P*_2/3/8 (B) | 3 2 2 2 3 2 3 3 8 8 8 8 8 | 0,225 | 0,1677 | 0,1734 | +0,0009 [+0,0006, +0,0011] | 0,0610 | +0,0025 [−0,0004, +0,0055] |
| egyenletes 13 | 5 4 5 4 5 5 4 5 5 4 5 4 5 | 0,305 | 0,1670 | 0,1738 | +0,0013 [+0,0011, +0,0016] | 0,0625 | +0,0040 [+0,0011, +0,0070] |

**Az összes modellen a teszten** (`consensus_frozen3_aware_v2_v3s0_v3s1_v3s2_test.md`; 11 felosztás; befagyasztott régi
modell 3 seed, kiolvasásra felkészített, xyclsz2, xyclsz3 × 3 seed): **a DP ≤ 6 legnagyobb lemaradása a legkisebb,
0,0003, és 6 futásból 5-ben holtverseny a legjobbal.**
- P*_I 0,0006; a legjobb 2/3/8 sorrendek 0,0012; DP ≤ 10 0,0013; front fine 0,0013; kvantilisek 0,0014;
  az orákulum-optimum 0,0017; közel egyenletes 0,0022; front-dense 0,0029; front coarse 0,0090.
- A finomhangolt régi modellel hetedik futásként (7 felosztás): DP ≤ 6 0,0009, 7-ből 6-ban holtverseny.

**Az új architektúra a teszten** (fp32):
- xyclsz3 vegyes kiolvasásokon, 3 seed: 60 réteg 0,1139; DP ≤ 6 0,1139; front-dense 0,1139; P*_I 0,1142; hw best #3/#1
  0,1146; közel egyenletes 0,1154; front coarse 0,1218.
- Dedikált modellek: csak 60 réteg 0,1053; csak DP ≤ 6 0,1100; csak hw best #1 0,1093; xyclsz4 (csatornánkénti
  szűrők) 0,1266.
- xyclsz2: 0,1423. A befagyasztott régi modell 60 rétegen: 0,1612.

**Az impulzus- és a szögbecslő a teszten** (finomhangolva, seed 0):
- Impulzus σ68: 60 réteg 0,104; DP ≤ 6 0,115; front fine 0,115; közel egyenletes 0,116; hw best #1 0,117; DP ≤ 10 0,117;
  az orákulum-optimum 0,120.
- Szög σ68: 60 réteg 1,00 mrad; front fine 1,12; az orákulum-optimum 1,13; DP ≤ 10 1,14; hw best #1 1,14; DP ≤ 6 1,15;
  közel egyenletes 1,28.
- Befagyasztva a teszten az impulzus mediánja ismét +50% (P*_I +0,515, DP ≤ 6 +0,511), a szögé +0,4 … +0,95 mrad.

A teszt egyezik a val_opt-tal:
- ugyanazok a felosztások vezetnek, és ugyanazok maradnak le;
- a különbségek intervallumai átfednek. Például a befagyasztott DP ≤ 6 a val-on +0,0119 [+0,0114, +0,0125], a teszten
  +0,0115 [+0,0110, +0,0121]; a 2/3/8 ára +0,0012 [+0,0009, +0,0014], illetve +0,0009 [+0,0006, +0,0011].

## Korlátok

- **Adat:** csak proton–proton párok, a 20%-os zápor-tárolóból (1 GeV/c-s binenként kb. 5000 zápor), 0–40%-os átfedési
  osztályok. A vegyes részecskéjű párok (e–p, π–p) az issue 3. fázisa (a párkészleteik elkészültek: `lib/pairgen`).
- **Seedek:** a régi szegmentáló modellnek 3 seedje van, az impulzus- és a szögmodellnek egy-egy. Az xyclsz3-nak vegyes
  kiolvasásokon 3 seedje van (60 rétegen a teszten 0,1095–0,1177, nagy szórással). A dedikált xyclsz3/xyclsz4 modellek
  egy-egy seeddel futottak.
- **A ±1-es finomítás:** a DP ≤ 8 kezdőpontot két elfogadott lépés után leállítottuk (0,17259, a P*_I 0,17213-ja mögött),
  hogy a lista a teszt előtt rögzüljön; a DP ≤ 9 nem futott.
- **A finomhangolási protokoll:** 1 epoch, LR 1e-4. Más keret a csúcscsoportot másképp rendezheti; a seedek közötti
  szórása akkora, mint a csoporton belüli különbségek.
- **Fizikai következtetést itt nem vonunk le.** A táblázatok azt mutatják, mit mért az egyes modell a megadott adaton.

## Fájlok (mindegyik a repó gyökeréből fut)

| mi | szkript | eredmények a `lib/readout/results/readout13/pp_k0.2/` alatt |
|---|---|---|
| befagyasztott / profil / finomhangolt kiértékelés | `lib/scripts/readout13_frozen.py`, `readout13_finetune.py` (`--task segmentation/energy/angle`) | `frozen_val*`, `frozen_test_final*` |
| seedek, páros összevetés, konszenzus, szélességtábla | `readout13_seeds.py`, `readout13_pairwise.py`, `readout13_consensus.py`, `readout13_width_table.py` | `*_seeds/summary.md`, `consensus_*.md`, `width_table.md` |
| az issue ±1-es és cserés finomítása | `readout13_search.py` | `search_issue_pm1*/`, `search_issue_swap/` (`path.csv`) |
| evolúciós keresés | `readout13_evolve.py` | `evolve_*/final.csv`, `lineage.csv` |
| ΔO szerinti felbontás, impulzus- és távolságbinek | `readout13_decompose.py`, `readout13_bins.py` | `*_seeds/decomposition_mae_w60.md`, `bins.md` |
| hardverár | `readout13_hwprice.py` | `frozen_val_pstar_val/hwprice.md`, `frozen_test_final_s0/hwprice.md` |
| új architektúra | `lib/readout/xyclsz.py`, `lib/scripts/arch_pairs.py`, `arch_compare.py` | `arch_*_val/`, `arch_*_final_test/` |
| a régi modellek újratanítása | `retrain_old_models.py` (`--readout-aug`, `--test-only`) | `lib/cache/retrained/` (nincs verziózva) |
| zárt teszt | `readout13_test.sh` | `*test_final*`, `*final_test*` |
| párkapacitás-számlálás | `lib/pairgen/balanced_pairs.cu --count-only` | `lib/cache/pairgen_out/pp_k0.2_count/` |

Az eseményenkénti fájlok (`per_event.npz`) és a checkpointok helyben maradnak; az összesítők (`.md`, `.csv`) verziózva
vannak.

---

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
