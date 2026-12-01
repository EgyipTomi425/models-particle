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
