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
