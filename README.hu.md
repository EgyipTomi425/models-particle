[English](README.md) | **Magyar**

# models-particle

[![kiadás v4_2026_12](https://img.shields.io/badge/kiad%C3%A1s-v4__2026__12-2e7d32?logo=github)](https://github.com/EgyipTomi425/models-particle/releases/tag/v4_2026_12)
[![AI4EIC 2026 talk](https://img.shields.io/badge/AI4EIC_2026-talk_recording-c0392b)](https://github.com/EgyipTomi425/models-particle/releases/download/v4_2026_12/AI4EIC_2026_talk_recording_2026-12-16.mp4)
[![slides](https://img.shields.io/badge/slides-PPTX-d35400)](https://github.com/EgyipTomi425/models-particle/releases/download/v4_2026_12/CalorimeterAIDukeNovitzky_v6.pptx)
[![Python](https://img.shields.io/badge/Python-3.10-3776ab?logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.10-ee4c2c?logo=pytorch&logoColor=white)](requirements.txt)
[![CUDA](https://img.shields.io/badge/CUDA-12.6-76b900?logo=nvidia&logoColor=white)](requirements.txt)

> **AI4EIC 2026 előadás** (Duke University, 2026. december 16.): *AI-Enhanced Readout and Real-Time Calorimeter
> Reconstruction for the EIC*. A végleges konferenciaanyag a [`v4_2026_12`](https://github.com/EgyipTomi425/models-particle/releases/tag/v4_2026_12) kiadás: az
> [előadás felvétele](https://github.com/EgyipTomi425/models-particle/releases/download/v4_2026_12/AI4EIC_2026_talk_recording_2026-12-16.mp4), a diák ([statikus](https://github.com/EgyipTomi425/models-particle/releases/download/v4_2026_12/CalorimeterAIDukeNovitzky_v6.pptx), [animált](https://github.com/EgyipTomi425/models-particle/releases/download/v4_2026_12/CalorimeterAIDukeNovitzky_v6_animated.pptx)), ábrák és táblázatok. Az előadás és az
> eredményei röviden: [particle / articles / AI4EIC_2026](https://github.com/EgyipTomi425/particle/tree/db3f1a4a8d09a93e4f1e4ea9907af1d1cf75dc99/articles/01_ePIC_LFHCal_AI_Reconstruction/2026/AI4EIC_2026).

Kaloriméteres neurális modellek az ePIC LFHCal szimulációjára (a `particle` projekt része): 3 feladat × 3 koordináta-rendszer.

| feladat | modell | kimenet |
|---|---|---|
| szegmentáció | FractionResUNet3D + hit-kódoló | voxelenként az A részecske energiafrakciója egy kombinált A+B eseményben |
| szög | AngleCNN3D | részecskénként a beesési szög θ |
| impulzus | ParticleCNNTransformer + hit-kódoló | részecskénként a beeső impulzus (GeV/c) |

Koordináta-rendszerek: abszolút, transzlált (a zápor kezdőpontja az origóban), lokális (z' a beesés irányában). Mind a 9 modellhez
tartozik lepárlás (szurrogát döntési fa és PySR-képlet fizikai jellemzőkkel) és magyarázat (Grad-CAM, Shap-CAM). A kód a `lib`
Python-csomag; a teljes leírás, a táblák és az értelmezés: [lib/README.hu.md](lib/README.hu.md) (angolul: [lib/README.md](lib/README.md)).

## Tartalom

| hely | mi van benne |
|---|---|
| `lib/registry.py`, `runner.py`, `evaluation.py` | a 9 modell katalógusa, tanítás/betöltés, kiértékelés átfedési binenként |
| `lib/common/`, `lib/models/<feladat>/` | koordináták, adathalmazok, split, rétegek; feladatonként modell, veszteség, tanítás, metrikák, magyarázatok |
| `lib/distill/` | szurrogát fák és PySR, fizikai jellemzők |
| `lib/ui/` | UI-szerződés (manifest, admin-alapértelmezések) |
| `lib/scripts/` | futtatás: `run_all.py`, `run_models.ipynb`, `smoke_test.py`, `ablations.py`, `build_combined_coords.py` |
| `lib/cpp/` | a kombinált adathalmaz C++20/libcudf építője |
| `lib/docs/` | irodalom; a magyarázatok ellenőrzése (`audit-2026-11-08/`) |
| `lib/report_hu.pdf` | a csapat záporalak-reportja; folytatása: [shape-form-particle](https://github.com/EgyipTomi425/shape-form-particle) |

## Eredmények

Részecskénként egy eredménymappa, mindegyikben `summary.md` (összefoglaló táblák), modellenként `metrics.json`, a lepárlás
(`distill/surrogate.json`, a döntési fa ábrája), az átfedési bontás (`evaluation/`) és az összefoglaló ábrák:

| részecske | eredmények |
|---|---|
| proton | [lib/scripts/vizualizations/](lib/scripts/vizualizations/summary.md) |
| elektron | [lib/scripts/vizualizations_electron/](lib/scripts/vizualizations_electron/summary.md) |
| müon | [lib/scripts/vizualizations_muon/](lib/scripts/vizualizations_muon/summary.md) |
| pion | [lib/scripts/vizualizations_pion/](lib/scripts/vizualizations_pion/summary.md) |

A fő táblák és az értelmezés a [lib/README.hu.md](lib/README.hu.md) „Eredmények” és „Új részecske-adathalmazok és eredmények”
fejezetében vannak, a magyarázatok ellenőrzése a `lib/docs/audit-2026-11-08/` mappában.

## Kiolvasási vizsgálat, x–y hálók és konferenciaanyag (v2–v4)

A repó második része, a [`lib/readout/`](lib/readout/README.hu.md) mappában: melyik 13 (vagy 7) kiolvasási csatornát
érdemes az LFHCal 60 rétegéből összeállítani, x–y hálók a két zápor szegmentációjára, a lendületre és a szögre minden
kiolvasással, és az AI4EIC-diák anyaga (particle issue #3 és #6). Leírás és minden szám: [lib/readout/README.hu.md](lib/readout/README.hu.md)
(a legújabb elöl).

| release | tartalom |
|---|---|
| [v4_2026_12](https://github.com/EgyipTomi425/models-particle/releases/tag/v4_2026_12) | az AI4EIC 2026 előadás végleges anyaga (#6): az előadás felvétele és a diák (v6, statikus és animált); a hálók a kalibrált energiaösszegen, a becslők egymás mellett, hová néznek a hálók, a pontos orákulum-optimum, a hálók sebessége (négy inferencia-változtatás, torch.compile, C++, TensorRT) |
| [v3_2026_12](https://github.com/EgyipTomi425/models-particle/releases/tag/v3_2026_12) | négy kiolvasás (60 réteg, hw#1, ePIC 7, 5/10/15) a 2M-os adatokon, nulláról tanított x–y hálók: checkpointok és eseményenkénti eredmények |
| [v2_2026_12](https://github.com/EgyipTomi425/models-particle/releases/tag/v2_2026_12) | a #3-as kiolvasási vizsgálat (orákulum, felosztások) és az első x–y hálók |
| [v1_2026_11](https://github.com/EgyipTomi425/models-particle/releases/tag/v1_2026_11) | a fenti 9 kaloriméter-modell (3 feladat × 3 koordináta-rendszer) |

## Nagy fájlok: GitHub Release

A betanított modellek (elektron, müon, pion: 9–9 checkpoint, egyenként ~20 MB) és a nagy magyarázó ábrák (Grad-CAM- és
Shap-CAM-detektornézetek, 3D-térképek) a [v1_2026_11 release](https://github.com/EgyipTomi425/models-particle/releases/tag/v1_2026_11)
mellékletei, nem a git-történet részei. Az első, protonos futás (`lib/scripts/vizualizations/`) súlyai nem maradtak meg: az eredményei a
repóban vannak, az újrafuttatáshoz `--train` kell.

- `checkpoints_<részecske>.zip` → a `lib/` mappába kicsomagolva (a zip a `checkpoints_<részecske>/` mappát tartalmazza), pl.
  `unzip checkpoints_muon.zip -d lib/`;
- `vizualizations_<részecske>.zip` → a `lib/scripts/` mappába kicsomagolva (a zip az eredménymappát tartalmazza; a proton mappája
  `vizualizations/`), pl. `unzip vizualizations_muon.zip -d lib/scripts/`; a repóban lévő fájlokkal együtt a teljes eredménymappa.

A szimulációs adat (CSV) nincs a repóban; helye: `lib/common/datasets.py`.

**Ellenőrzőösszegek (reprodukálhatóság).** `lib/docs/data.sha256`: a tanításhoz és kiértékeléshez használt szimulációs fájlok SHA-256-ja
(egy helyi másolat ellenőrzése: `cd <szimulációs mappa> && sha256sum -c <repó>/lib/docs/data.sha256`); `lib/checkpoints.sha256`: a 27
kiadott checkpointé (kicsomagolás után: `cd lib && sha256sum -c checkpoints.sha256`); a release `SHA256SUMS.txt` fájlja: a zipeké.
Csomagverziók: `requirements.txt` (Python 3.10).

## Futtatás

A repó gyökeréből (itt van a `lib` csomag), a szimulációs adattal és – a második parancshoz – a release müon-checkpointjaival
(`lib/checkpoints_muon/`):

```
python lib/scripts/smoke_test.py                                       # gyors végpontok közti teszt
python lib/scripts/run_all.py --dataset combined_20k_v3_coords_muon --checkpoint-dir lib/checkpoints_muon \
       --out-dir /tmp/vizualizations_muon --models segmentation_trans --explain     # egy kiadott modell, ábrák a /tmp-be
python -m lib.ui.settings show                                         # admin-alapértelmezések
```

Minden parancs és kapcsoló: [lib/README.hu.md](lib/README.hu.md) („Parancsok”).
