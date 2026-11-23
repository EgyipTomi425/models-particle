[English](README.md) | **Magyar**

# UI-szerződés (lib → vizualizációs felület)

A felület mindent a `scripts/csv/manifest.json`-ből olvas, így semmit nem kell kódba égetni.
Újragenerálás: `python -m lib.ui.manifest` (a `lib` csomagot tartalmazó mappából, azaz a repó gyökeréből), vagy automatikusan a
`scripts/run_all.py --csv` / `--export-from` futás végén.

## Adatok

- `csv.path`: a hitenkénti CSV (`scripts/csv/hits_with_model_outputs.csv`). Soronként egy hit az
  alapértelmezett adathalmazból, az eredeti oszlopokkal együtt: `x/y/z`, `x/y/z_trans`,
  `x/y/z_local`, `energy`, `particle_origin` stb.
- `coordinate_systems[]`: a három koordináta-rendszer, `columns` (x/y/z → CSV-oszlop) és
  `centroid_columns` (az A és B zápor energiasúlyozott középpontja az adott rendszerben).
  A `real_data.available` értéke `yes` / `uncertain` / `no`. Ez mutatja meg, hogy a rendszer
  valós mérésből is előállítható-e (a lokális rendszerhez a valódi beesési szög kell).

## Modellek

`models[]`: 3 feladat × 3 koordináta-rendszer, összesen 9 modell. A kulcs például
`segmentation_trans` vagy `energy_local`.

- `columns`: a modell CSV-oszlopai: `pred`, `true`, `gradcam`, `gradcam_energy`, `shapcam`,
  `shapcam_energy`.
- **Bármelyik modell bármelyik koordináta-rendszerben megjeleníthető:** a hitenkénti
  értékeket a választott rendszer `columns` oszlopaira kell rajzolni, függetlenül attól,
  melyik rendszeren tanult a modell.
- `value_meaning`: mit jelent a `pred` és a `true` (szegmentáció: a voxel A-frakciója;
  szög: θ radiánban; energia: impulzus GeV-ben, a hitet leadó részecskéé).
- `metrics`, `surrogate`: a validációs főszámok és a szurrogát fa hűsége (R²).
- `columns_in_csv`: bekerültek-e a modell oszlopai a CSV-be (a checkpointok nem részei a
  kimenetnek).
- `detector_views[<rendszer>][<magyarázat>]`: kész PNG (az összes esemény, hat
  mélységszelet 3D-ben, a teljes detektordobozban) bármely modellhez bármely
  koordináta-rendszerben; `null`, ha még nincs megrajzolva.

## Magyarázatok (SHAP-CAM választó)

`explanations[]`: `gradcam`, `gradcam_energy`, `shapcam`, `shapcam_energy`, mindegyik
`column_suffix`-szel. A Grad-CAM nem előjeles, a [0, 1] tartományban van (javasolt
színskála: `turbo`). A Shap-CAM előjeles, a [−1, 1] tartományban van (divergáló skála,
`RdBu_r`: piros = növeli a kimenetet, kék = csökkenti).

## Alapértelmezések (admin)

A `defaults` blokk forrása a `lib/ui/defaults.json`. Ha a fájl nem létezik, a gyári
értékek érvényesek:

| kulcs | gyári érték |
|---|---|
| `default_dataset` | `combined_20k_v3_coords` (20 ezer kombinált esemény) |
| `default_model` | `segmentation_absolute` |
| `default_coordinate_system` | `trans` |
| `default_explanation` | `gradcam` |

Írás validációval (egy admin oldal ezt hívja, vagy parancssorból):

```
python -m lib.ui.settings show
python -m lib.ui.settings set default_model segmentation_trans --user martin
python -m lib.ui.settings reset
```

Pythonból: `lib.ui.settings.set_default(key, value, user)`. Érvénytelen értékre
`ValueError`-t dob, például ha az adathalmazban nincs meg a kért koordináta-rendszer. Az
írás után a manifestet újra kell generálni, vagy a felület közvetlenül a `defaults.json`-t
olvassa.

## „Tamás vizualizációi” fül

`tabs.tamas`:

- `coordinate_views`: a három koordináta-rendszer összehasonlító ábrái (összesített és
  eseményenkénti).
- `energy_maps[<rendszer>]`: a leadott energia összege ugyanabban a 3D szeletnézetben.
- `groups[]`: modellenként az összes ábra (PNG), a `metrics.json` és a `distill/` mappa
  (szurrogát fa, PySR-képlet).
- `evaluation`: átfedési binenkénti validáció és a lepárlás összefoglalója.
- `summary_table`: az összes modell egy táblázatban (`vizualizations/summary.md`).

Az útvonalak a `lib` mappához képest relatívak.
