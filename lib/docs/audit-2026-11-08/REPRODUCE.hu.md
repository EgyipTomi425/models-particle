[English](REPRODUCE.md) | **Magyar**

# Az audit reprodukciója

Az értelmezés és a javítások a [README XAI-fejezetében](../../README.hu.md) szerepelnek. A részletes eredményeket a `results/` tartalmazza; a vizsgált modellek változatlanok. Az auditkód kizárólag `/tmp/lib_audit_*` fájlokat ír, az eredeti modellkódot és súlyokat nem módosítja. A kis diagnosztikai regresszorok illesztése része az ellenőrzésnek, neurális háló nem tanul újra.

A szkriptek a vizsgált gép eredeti abszolút útvonalait tartalmazzák. Más gépen ezeket át kell állítani. Szükségesek az eredeti szimulációs hitfájlok a `/home/user/data/simulations/regression-{particle}/` könyvtárakban, a projekt `scripts/csv*` exportjai, a `scripts/vizualizations*` metrikái, valamint a már meglévő müon/elektron közös-hit energiafelbontási cache-ek. Ezek a nagy adatfájlok és cache-ek szándékosan nincsenek a repóban. A verziókat az [environment.json](results/environment.json) rögzíti.

A teljes reprodukció több tíz gigabájtnyi CSV-t olvas, és a proton/pion voxelrekonstrukció nagy memóriát igényel. A szkriptek részben újrahasználják a `/tmp` eredményeit; eltérő bemenethez új munkakörnyezet vagy az adott auditfájlok félretétele szükséges. A futtatás a `lib/` mappából:

```bash
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
python docs/audit-2026-11-08/scripts/lib_audit_load_electron.py
python docs/audit-2026-11-08/scripts/lib_audit_electron.py
python docs/audit-2026-11-08/scripts/lib_audit_electron_followup.py
python docs/audit-2026-11-08/scripts/lib_audit_muon.py
python docs/audit-2026-11-08/scripts/lib_audit_muon_shape.py
python docs/audit-2026-11-08/scripts/lib_audit_cell_overlap.py
python docs/audit-2026-11-08/scripts/lib_audit_source_aggregate.py proton
python docs/audit-2026-11-08/scripts/lib_audit_source_aggregate.py pion
python docs/audit-2026-11-08/scripts/lib_audit_proton_pion_recover.py
python docs/audit-2026-11-08/scripts/lib_audit_segmentation_extended.py --particle electron --input-cache /tmp/lib_audit_electron_source.parquet --output-cache /tmp/lib_audit_electron_output.parquet --out /tmp/lib_audit_electron_segmentation_baseline.json
python docs/audit-2026-11-08/scripts/lib_audit_segmentation_extended.py --particle muon --input-cache /tmp/lib_audit_muon_combined.pkl --out /tmp/lib_audit_muon_segmentation_baseline.json
python docs/audit-2026-11-08/scripts/lib_audit_segmentation_extended.py --particle proton --input-cache /tmp/lib_audit_proton_segchunks --event-meta /tmp/lib_audit_proton_events.csv --out /tmp/lib_audit_proton_segmentation_baseline.json
python docs/audit-2026-11-08/scripts/lib_audit_segmentation_extended.py --particle pion --input-cache /tmp/lib_audit_pion_segchunks --event-meta /tmp/lib_audit_pion_events.csv --out /tmp/lib_audit_pion_segmentation_baseline.json
python docs/audit-2026-11-08/scripts/lib_audit_checks.py
python docs/audit-2026-11-08/scripts/lib_audit_momentum_windows.py
```

A proton/pion forrásillesztést a teljes eredeti hitadatból képzett 100 000–100 000 soros részecske-aggregátum biztosítja. A tárolt proton eredmény még egyedi, nyolc tizedesre kerekített `(p, θ)` kulccsal készült; a pion esetében a két CSV eltérő kerekítése miatt a végleges szkript a kerekítési pontossággal egyező közelségi illesztést használja. A második legközelebbi jelölt távolságát, minden hitszámot és az energiamegmaradást is ellenőrzi. Ez mindkét részecskére ugyanazt a forrásazonosítást adja. Az illesztésekhez a háló előfeldolgozásával egyező, hitenként float32-re alakított energiát összegezzük float64-ben.

A `lib_audit_proton_pion_recover.py` megőrzött változata az eredeti audit közös definícióit önállóan tartalmazza, és friss környezetben mindkét részecske szegmentációs cache-ét is előállítja; nem függ a korai, sikertelen köztes szkripttől. A végleges statisztikai eljárás nem változott. Az eltérő matematikailag egyenértékű súlyozottátlag-kiértékelés miatt gépi pontosságú eltérés előfordulhat.

A szegmentációs igazságot elektron/proton/pion esetén az exportált voxelfrakciókból, müonnál az eredeti energiákból és a meglévő közös-hit korrekcióból rekonstruáljuk. A mentett lepárlás `n_train`/`n_val` voxel-darabszámai kötelező egyezési ellenőrzések. A konstans mediánját kizárólag a lepárlás eredeti 4000 tanítóeseményéből vesszük.

A `results/protected_files_sha256.json` a 114 ellenőrzött eredeti fájl lenyomatát tartalmazza. A riportált kismértékű export/lepárlás numerikus eltérések és a hiányzó exportált részecskék a jelentésben szerepelnek. Az audit nem állítja, hogy új, független tesztadatot használt, vagy hogy az összes fizikai oksági kérdést eldöntötte.
