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
   - Egy cellán belül a párok osztálysúlyokkal oszlanak meg az osztályok között. A súlyokat iteratív illesztés állítja be úgy, hogy az osztályok összegei egyenlők legyenek.
   - Ha egy osztály nem érheti el az egyenlő részt (kevés a jelöltje a celláiban), az összes beférő jelöltjét megkapja, a többi osztály pedig egyenlően osztozik a maradékon.
   - Egész számok: szisztematikus mintavétel, így minden szám várható értéke az illesztett tört.
4. **Húzás (host).**
   - A szűkös (cella, osztály) csoportok jönnek először.
   - Egy zápor legfeljebb `--reuse` (2) párban szerepel; ha egy csoport másképp nem tölthető fel, a korlát legfeljebb 3-mal nő.
   - Ha egy impulzuscella még mindig hiányos, a cella többi osztályából töltődik fel, mindig a céljától leginkább elmaradó osztályból. Az impulzus-egyenletesség az első.
   - Az azonos részecskés párok A/B sorrendje véletlen.
5. **Ellenőrzések.**
   - 20 ezer tárolt jelölt közös celláinak számát a CPU újraszámolja (halmazmetszettel).
   - A `tests/check_counts.py` egy részmintán ritka mátrixszorzással újraszámolja az összes párt, és összeveti a teljes (bin, bin, osztály) táblát és minden kiválasztott párt.

A futás az H200-on másodpercekig tart; az 1. menet 2,46 · 10⁹ tanító párra (5 %-os tároló) kb. 0,1 s.

A fordítás, a futtatás, a kapcsolók és a kimenetek leírása a `README.md`-ben van.

## Eredmények (2026-12-01, a kiegyensúlyozott fájlok 20 %-a)

- **Zápor-tárolók:**
  - 400 134 proton, 399 884 pion és 400 533 elektron; 1 GeV/c-s binenként 4811–5165 zápor.
  - Az elektron a proton toronyrácsát használja, és minden elektron-találat ráesik.
- **A párhuzamos olvasó** (`lib/scripts/readout_single_cells.py`):
  - fájlonként kb. 7 perc 40 helyett, 64 bájttartománnyal;
  - a numpy huge-page tanácsa kikapcsolva: vele a rendezési lépés elakadt a kernel memória-tömörítésében;
  - az 5 %-os tárolója bitre azonos a korábbi soros olvasóéval, és minden 20 %-os tároló 5 %-os részhalmaza egyenlő az 5 %-os tárolóval.
- **Hat készlet, egyenként 100 000 pár** (70 000 / 15 000 / 15 000). Minden impulzuscella megtelt:
  - azonos részecske: 3240 cella, cellánként 21–22 tanító pár;
  - két részecske: 6400 cella, cellánként 10–11.

Tanító párok átfedési osztályonként (`results/summary_k0.2.csv`; a val és a teszt ugyanilyen alakú):

| készlet | végigszámolt tanító pár | 0 % | 10 % | 20 % | 30 % | 40 % |
|---|---|---|---|---|---|---|
| p–p | 39 133 807 966 | 15 601 | 15 600 | 15 600 | 15 600 | 7 599 |
| p–π | 78 295 312 568 | 14 599 | 14 599 | 14 599 | 14 598 | 11 605 |
| p–e | 78 344 551 032 | 16 787 | 16 787 | 16 786 | 16 785 | 2 855 |
| π–π | 39 161 229 591 | 15 863 | 15 863 | 15 862 | 15 862 | 6 550 |
| π–e | 78 371 994 756 | 14 384 | 14 384 | 14 384 | 14 384 | 12 464 |
| e–e | 39 210 500 703 | 14 051 | 14 051 | 14 050 | 13 890 | 13 958 |

**Honnan jönnek a nagy osztályok (p–p, tanító; ábrák: `results/pp_k0.2/`):**
- A 30 %-os osztály főleg akkor fordul elő, ha mindkét impulzus nagyjából 10 GeV/c fölött van. A 40 %-os főleg akkor, ha mindkettő 45 GeV/c fölött van, és ott a cella párjainak nagy részét adja.
- Kis és nagy impulzus nem érhet el nagy J-t: J ≤ n_kicsi / n_nagy, és egy 1 GeV/c-s proton medián 53 cellás, szemben a 79 GeV/c-s 2758 cellájával.
- A 40 %-os osztály 7599 párja 6151 különböző záporból áll. Összesen 16 399 ilyen pár létezik, de osztoznak a záporokon, és az ismétlési korlát kb. 7,6 ezernél megállítja az osztályt. Nagyobb jelöltkészlettel (`--k-store 2048`) pontosan ugyanez jön ki.
- A 30 és 40 %-os osztály záporai nagyobb polárszögnél vannak: θ medián 0,58–0,59 rad, szemben az összes zápor 0,45 rad-jával.
- A kiegyensúlyozott proton fájlban kevert régi és új produkciók azonos impulzuson egyeznek (cellák, látható energia, átfedési arányok 14–20 GeV/c-n), tehát az impulzusfüggés nem produkciós lépcső.

**Osztálysúlyok (p–p, tanító; `--k-store 2048`-cal futtatva):**

| beállítás | 0 % | 10 % | 20 % | 30 % | 40 % | a leggyakoribb osztály aránya egy cellán belül: medián / 90 % |
|---|---|---|---|---|---|---|
| egyenlő osztályösszegek (alapértelmezés) | 15 601 | 15 600 | 15 600 | 15 600 | 7 599 | 0,32 / 0,45 |
| súlyarány ≤ 10 | 15 797 | 15 797 | 15 797 | 15 796 | 6 813 | 0,32 / 0,45 |
| egyenlő részek minden cellán belül (`--class-weight-max 1`) | 17 544 | 17 563 | 17 109 | 13 667 | 4 117 | 0,27 / 0,36 |

**Összehasonlításul a régi kombinált proton készlet** (20 325 esemény; a régi baseline-ok tanító adata) összekeveri az átfedést és az impulzust:
- 0. osztály: a kisebb impulzus mediánja 5,8 GeV/c;
- 20/30. osztály: az események 70–80 %-ában mindkét impulzus 10 GeV/c fölött van;
- a ≥ 40 %-os osztályok (597 esemény) főleg 1 GeV/c alatti, néhány cellás záporokból állnak (medián 0,8 GeV/c).
