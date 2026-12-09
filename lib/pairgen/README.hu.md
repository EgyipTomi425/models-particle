# Az #5-ös issue 2M-os párkészletei (`plan_pairs`, 2026-12-06)

A v3-tól használt hat párkészlet (p–p, π–π, e–e, p–π, p–e, π–e; egyenként 2 000 000 pár, 0–80 GeV/c) a
[`plan_pairs.cu`](plan_pairs.cu) kimenete, amely az issue szabályait valósítja meg; a fejléce sorolja fel őket a saját
választásainkkal együtt.
- Eseményszintű felosztás 1 GeV/c-s binenként, 70 / 15 / 15 %, véletlenszerűen (rögzített hash-sorrend); pár csak egy
  halmazon belül.
- Az osztályok sorrendje 40+, 30, 20, 10, 0: a 0 / 10 / 20 %-os osztályban impulzuskombinációnként q pár, a 30 és 40+
  %-osban körforgó kiosztás, a legkevésbé használt párok elöl, a pontos összeg a 0-s osztályból.
- Az átfedés a cellák Jaccard-indexe, a cellákat pozíció (torony, réteg) szerint párosítva, nem cellID szerint: két
  szimulációs futás ugyanazt a cellát más cellID-vel kódolja.

Futtatás: `sh lib/pairgen/run_pairs2m.sh`. Szükség esetén becsomagolja a CSV-ket (`lib/scripts/pack_showers.py`),
megírja a generátor bemeneteit, lefuttatja a `plan_pairs`-et, és megírja a Parquet-táblákat az issue ellenőrzéseivel
(`lib/scripts/pairs2m_tables.py`): `lib/cache/pairs2m/pairs_<adathalmaz>/`, `events_<részecske>/` (minden zápor
halmaza), `checks.json` (minden ellenőrzés nulla), `generator.log`. A `v3_2026_12` release-ben: `pairs2m_tables.zip`.

Párok átfedési osztályonként, tanító / validációs / teszt (a Parquet-táblákból újraszámolva):

| adathalmaz | 0 % | 10 % | 20 % | 30 % | 40+ % |
|---|---|---|---|---|---|
| p–p | 274 944 / 60 768 / 60 768 | 278 640 / 61 560 / 61 560 | 278 640 / 61 560 / 61 560 | 280 000 / 60 000 / 60 000 | 360 015 / 18 783 / 21 202 |
| π–π | 286 745 / 63 759 / 63 759 | 291 600 / 64 800 / 64 800 | 291 600 / 64 800 / 64 800 | 293 221 / 62 833 / 62 833 | 297 071 / 14 063 / 13 316 |
| e–e | 274 944 / 60 768 / 60 768 | 278 640 / 61 560 / 61 560 | 278 640 / 61 560 / 61 560 | 280 000 / 60 000 / 60 000 | 280 000 / 60 000 / 60 000 |
| p–π | 281 280 / 56 160 / 56 160 | 288 000 / 57 600 / 57 600 | 288 000 / 57 600 / 57 600 | 280 000 / 60 000 / 60 000 | 337 627 / 30 640 / 31 733 |
| p–e | 300 163 / 67 520 / 67 520 | 313 600 / 70 400 / 70 400 | 313 600 / 70 400 / 70 400 | 313 600 / 67 200 / 67 200 | 190 821 / 8 183 / 8 993 |
| π–e | 281 280 / 56 160 / 56 160 | 288 000 / 57 600 / 57 600 | 288 000 / 57 600 / 57 600 | 280 000 / 60 000 / 60 000 | 280 000 / 60 000 / 60 000 |

A 40+ osztály kevés záporra zsúfolódik; véletlen felosztásnál egy 40+ pár csak akkor kerül a validációs vagy a teszt
halmazba, ha mindkét zápora ott van, ezért ott kevesebb van belőlük, és a tanító halmaz kapja az osztálycél maradékát.

# Kiegyensúlyozott A+B párok GPU-n (`balanced_pairs`)

C++/CUDA generátor a szegmentációs hálózatok A+B zápor-párjaihoz (particle #3-as issue). A párokat a kiegyensúlyozott
0–80 GeV/c-s egyrészecskés fájlokból készíti: részecskénként 2M esemény, 1 GeV/c-s binenként 25 ezer. A korábbi
párosítás (Róbert `robi/preprocess/create-combined-dataset.ipynb` notebookja és ennek libcudf-es portja a `lib/cpp`-ben)
kiterjesztése egyenletes impulzusráccsal. A korábbi párosítás egy 100 ezer eseményes fájl minden párját végigszámolta,
az impulzusokat nem nézte.

## Definíciók

- **Záporok:**
  - a kiegyensúlyozott fájlok egyedi záporai;
  - egy determinisztikus részüket tartja meg a `lib/scripts/readout_single_cells.py --keep 0.2` (20 %, binenként kb. 5000);
  - a `lib/scripts/pairs_export_store.py` `.npy` tömbökbe írja őket (eseményszám, impulzus, cellakulcsok).
- **Felosztás:**
  - a záporok 70 / 15 / 15 %-a tanító / val / teszt, az eseményszám splitmix64 hash-e szerint (ugyanaz a felosztás, mint a `lib/scripts/readout_energy.py`-ban);
  - pár csak egy halmazon belül készül, így egy zápor sosem kerül két halmazba;
  - egy proton a p–p és a p–π készletben is ugyanabba a halmazba esik.
- **Impulzuscellák:**
  - a bejövő impulzus 1 GeV/c-s binjei: [0,1), [1,2), …, [79,80] (`--pmin 1` elhagyja az elsőt);
  - p–p: 3240 rendezetlen cella (bin A ≤ bin B);
  - p–π: 6400 rendezett cella (proton bin × pion bin).
- **Átfedés:**
  - J = |A cellái ∩ B cellái| / |A cellái ∪ B cellái| a találatos cellákon (torony × réteg, bármely energia), mint a korábbi párosításban;
  - osztály = 0, ha J = 0, különben ceil(10 J) · 10 % (egész aritmetikával);
  - a cél-osztályok a 0, 10, 20, 30 és 40 % (`--max-class 40`).

## Algoritmus

1. **1. menet (GPU), pontos számlálás.**
   - Minden halmazban minden zápor-pár besorolódik (bin A, bin B, osztály) szerint; semmi sincs mintavételezve.
   - Soronként egy CUDA-blokk számolja a közös cellákat az oszlop-záporok egy szeletével, osztott memóriában.
   - A szelet záporait fordított index adja: cella → a szelet azon záporai, amelyek érintik.
   - Ellenőrzés: az összeg n(n − 1)/2 (p–p), illetve n_A · n_B (p–π).
2. **2. menet (GPU), jelöltek.** Minden (impulzuscella, osztály) csoportból kb. `--k-store` (256) reprodukálható véletlen pár marad meg.
3. **Kiosztás (host).**
   - Minden impulzuscella ugyanannyi párt kap: N_halmaz / cellák száma, a maradékot véletlenszerűen osztja szét.
   - Alapértelmezés (`--class-weight-max 1`): minden cellán belül az ott előforduló osztályok egyenlő részt kapnak. Ha egy osztálynak kevesebb jelöltje van a részénél, mindet megkapja, a többi osztály pedig egyenlően osztozik a maradékon. Így minden osztály lefed minden impulzus-párosítást, ahol egyáltalán létezik.
   - Választható (`--class-weight-max` > 1): az osztálysúlyokat iteratív illesztés közelíti az egyenlő osztályösszegek felé, a súlyarányt a megadott érték korlátozza. Ekkor a nagy osztályok kiszorítják a kicsiket azokban a cellákban, ahol mindkettő létezik.
   - Egész számok: szisztematikus mintavétel, így minden szám várható értéke az illesztett tört.
4. **Húzás (host).**
   - A szűkös (cella, osztály) csoportok jönnek először.
   - Egy zápor legfeljebb `--reuse` (2) párban szerepel; ha egy csoport másképp nem tölthető fel, a korlát legfeljebb 3-mal nő.
   - Lefedettség: ha egy (cella, osztály) csoport üres maradna, egy párt kap, 8-cal megemelt korláttal.
   - Ha egy impulzuscella még mindig hiányos, a cella többi osztályából töltődik fel, mindig a céljától leginkább elmaradó osztályból. Az impulzus-egyenletesség az első.
   - Az azonos részecskés párok A/B sorrendje véletlen.
5. **Ellenőrzések.**
   - 20 ezer tárolt jelölt közös celláinak számát a CPU újraszámolja (halmazmetszettel).
   - A `tests/check_counts.py` egy részmintán ritka mátrixszorzással újraszámolja az összes párt, és összeveti a teljes (bin, bin, osztály) táblát és minden kiválasztott párt.

A futás az H200-on másodpercekig tart; az 1. menet a p–p 3,9 · 10¹⁰ tanító párjára (20 %-os tároló) kb. 1 s.

A `--count-only` kapcsolóval csak az 1. menet fut le. Ilyenkor a program azt is megszámolja, hogy binenként hány zápornak van párja egy adott osztályban és partnerbinben (`participation.csv`, `participation_any.csv`). Párt nem választ, és pár sem készül. Ebből becsülhető, legfeljebb hány, különböző záporokból álló pár lehet egy tervben (például egyetlen átfedési osztály az impulzuscellákon egyenletesen).

A fordítás, a futtatás, a kapcsolók és a kimenetek leírása a `README.md`-ben van.

## Eredmények (2026-12-01, a kiegyensúlyozott fájlok 20 %-a; alapértelmezett kiosztás)

- **Zápor-tárolók:**
  - 400 134 proton, 399 884 pion és 400 533 elektron; 1 GeV/c-s binenként 4811–5165 zápor.
  - Az elektron a proton toronyrácsát használja, és minden elektron-találat ráesik.
- **A párhuzamos olvasó** (`lib/scripts/readout_single_cells.py`):
  - fájlonként kb. 7 perc 40 helyett, 64 bájttartománnyal;
  - a numpy huge-page tanácsa kikapcsolva: vele a rendezési lépés elakadt a kernel memória-tömörítésében;
  - az 5 %-os tárolója bitre azonos volt a korábbi soros olvasóéval, és minden 20 %-os tároló 5 %-os részhalmaza egyenlő volt az 5 %-os tárolóval. Ezután az 5 %-os tárolókat töröltem.
- **Hat készlet, egyenként 100 000 pár** (70 000 / 15 000 / 15 000). Minden impulzuscella megtelt:
  - azonos részecske: 3240 cella, cellánként 21–22 tanító pár;
  - két részecske: 6400 cella, cellánként 10–11.
- **Lefedettség:** a 0, 10 és 20 %-os osztálynak mind a hat készletben van párja minden impulzuscellában, ahol létezik. A 30 és 40 %-os lefedettség a táblázat utolsó oszlopában van.

Tanító párok átfedési osztályonként (`results/summary_k0.2.csv`, minden halmazzal; a val és a teszt ugyanilyen alakú):

| készlet | végigszámolt tanító pár | 0 % | 10 % | 20 % | 30 % | 40 % | cellák párral / cellák, ahol az osztály létezik: 30 %; 40 % |
|---|---|---|---|---|---|---|---|
| p–p | 39 133 807 966 | 17 544 | 17 563 | 17 086 | 13 648 | 4 159 | 2892 / 2892; 1442 / 1445 |
| p–π | 78 295 312 568 | 16 803 | 16 758 | 16 758 | 14 321 | 5 360 | 5948 / 5950; 3025 / 3025 |
| p–e | 78 344 551 032 | 17 098 | 17 098 | 17 097 | 15 582 | 3 125 | 6045 / 6050; 2338 / 2551 |
| π–π | 39 161 229 591 | 16 916 | 16 948 | 16 916 | 14 796 | 4 424 | 3122 / 3122; 1732 / 1733 |
| π–e | 78 371 994 756 | 14 760 | 14 760 | 14 759 | 14 759 | 10 962 | 6362 / 6365; 5491 / 5502 |
| e–e | 39 210 500 703 | 14 196 | 14 196 | 14 195 | 13 911 | 13 502 | 3237 / 3238; 3174 / 3175 |

**Honnan jönnek a nagy osztályok (p–p, tanító; ábrák: `results/pp_k0.2/`):**
- A 30 %-os osztály főleg akkor fordul elő, ha mindkét impulzus nagyjából 10 GeV/c fölött van, a 40 %-os főleg akkor, ha mindkettő 45 GeV/c fölött van.
- Kis és nagy impulzus nem érhet el nagy J-t: J ≤ n_kicsi / n_nagy, és egy 1 GeV/c-s proton medián 53 cellás, szemben a 79 GeV/c-s 2758 cellájával.
- A teljes tanító halmazban 16 399 pár tartozik a 40 %-os osztályba, de osztoznak a záporokon. A kiválasztott 4159 pár 4759 különböző záporból áll.
- A 30 és 40 %-os osztály záporai nagyobb polárszögnél vannak: θ medián 0,58–0,59 rad, szemben az összes zápor 0,45 rad-jával.
- A kiegyensúlyozott proton fájlban kevert régi és új produkciók azonos impulzuson egyeznek (cellák, látható energia, átfedési arányok 14–20 GeV/c-n), tehát az impulzusfüggés nem produkciós lépcső.

**A másik kiosztás (`--class-weight-max 10⁹`, egyenlő osztályösszegek), p–p tanító:**
- osztályok 15 601 / 15 600 / 15 600 / 15 600 / 7599;
- de 36 cellából (a 3240-ből) hiányzott a 0 és a 10 %-os osztály, mert a nagy impulzusú cellák szinte minden párját a 40 %-os osztály vitte el.

**Összehasonlításul a régi kombinált proton készlet** (20 325 esemény; a régi baseline-ok tanító adata) összekeveri az átfedést és az impulzust:
- 0. osztály: a kisebb impulzus mediánja 5,8 GeV/c;
- 20/30. osztály: az események 70–80 %-ában mindkét impulzus 10 GeV/c fölött van;
- a ≥ 40 %-os osztályok (597 esemény) főleg 1 GeV/c alatti, néhány cellás záporokból állnak (medián 0,8 GeV/c).
