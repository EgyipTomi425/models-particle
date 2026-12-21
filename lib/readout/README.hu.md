[English](README.md) | **Magyar**

# v4 (2026-12-14, végleges 2026-12-21): az AI4EIC 2026 előadás (particle issue #6)

Az *AI-Enhanced Readout and Real-Time Calorimeter Reconstruction for the EIC* előadás (AI4EIC 2026, Duke University,
2026. december 16.): a [felvétel](https://github.com/EgyipTomi425/models-particle/releases/download/v4_2026_12/AI4EIC_2026_talk_recording_2026-12-16.mp4) és a diák
([statikus](https://github.com/EgyipTomi425/models-particle/releases/download/v4_2026_12/CalorimeterAIDukeNovitzky_v6.pptx), [animált](https://github.com/EgyipTomi425/models-particle/releases/download/v4_2026_12/CalorimeterAIDukeNovitzky_v6_animated.pptx)) a
`v4_2026_12` kiadás assetjei; az előadás és az eredményei röviden a `particle` repóban:
[`articles/01_ePIC_LFHCal_AI_Reconstruction/2026/AI4EIC_2026/`](https://github.com/EgyipTomi425/particle/tree/db3f1a4a8d09a93e4f1e4ea9907af1d1cf75dc99/articles/01_ePIC_LFHCal_AI_Reconstruction/2026/AI4EIC_2026).

Új háló nincs: minden alább a v3 hálókat és azok tesztzáporait használja, amelyek a tanításban sosem szerepeltek:
részecskénként mind a 300 000-et (0–80 GeV/c), ha a fejezet mást nem mond; a kalibrációs összevetés a notebook
tartományát, az 1 és 80 GeV/c közötti 296 250 záport (1 GeV/c-s binenként 3 750). Szkriptek: [`v3_calib_overlay.py`](../scripts/v3_calib_overlay.py),
[`v3_cam_60.py`](../scripts/v3_cam_60.py), [`v3_classic.py`](../scripts/v3_classic.py) `--with-position`.

## A hálók a kalibrált energiaösszegen

Robi `calibration-v3.ipynb` notebookjának kalibrációja (a szerveren: `/home/user/robi/analysis/`), a notebook saját
függvényeivel, változatlanul: 1 GeV/c-s binenként core-Gauss illesztés az E_vis / E_true-ra, lineáris kalibráció
E_reco = (E_vis − b) / a (pion a = 0,02948, b = −0,0128 GeV; elektron a = 0,03363, b = −0,0098 GeV). Protonra a notebook
a lineáris illesztést nem tartja használhatónak, és a valódi impulzus binjének core-válaszával oszt; ez a valódi
impulzust felhasználja, így az összegnek kedvez. A notebook a kalibrációt az összes eseményen illeszti, a tesztzáporokat
is beleértve; ez is csak az összegnek kedvezhet. Erre kerül a 60 rétegű és a hw#1 háló p̂/p-je ugyanazokon a záporokon.

![proton](results/v3/figures/calib_overlay_proton.png)
![pion](results/v3/figures/calib_overlay_pion.png)
![elektron](results/v3/figures/calib_overlay_electron.png)
![farkak](results/v3/figures/calib_tails.png)

Az összeg core-Gaussának ±3σ ablakán kívüli záporok, az összes binre együtt (alatta / fölötte; minden becslőre ugyanaz
az ablak):

| részecske | összeg | háló, 60 réteg | háló, hw#1 |
|---|---|---|---|
| proton | 17,8 % / 0,2 % | 4,1 % / 2,9 % | 4,6 % / 2,9 % |
| pion | 18,7 % / 0,1 % | 4,6 % / 4,1 % | 4,9 % / 4,3 % |
| elektron | 9,1 % / 0,0 % | 1,2 % / 1,1 % | 1,4 % / 1,2 % |

- Az összeg alsó farka az impulzussal nő; a hálók ennek nagy részét eltüntetik. Van viszont egy felső farkuk, amely az
  összegnek alig van, főleg 40 GeV/c alatt.
- A hálók core-szélessége minden binben kisebb; 70 GeV/c felett ez részben a tanítási tartomány szélének hatása.
- Binenként: [`calib_tails.csv`](results/v3/calib_tails.csv).

## Honnan jön az alsó farok, és mi tünteti el

Egyre több információt kapó gradiens-boosted fák a 60 rétegű hálóval szemben (tesztzáporok): az összeg core-Gaussa
alatt 3σ-nál távolabbi záporok aránya, az összes záporon és azokon, amelyek energiája 5 tornyon belül van a detektor
szélétől (a zápor celláinak energiával súlyozott rácstávolsága a legközelebbi torony nélküli helytől, mint a v3 4.2-ben; a
cellákból számolva, igazság nélkül).

| részecske | záporok | összeg | fák, hosszanti profil | fák, profil + hely | háló | az összeg alsó farkából |
|---|---|---|---|---|---|---|
| proton | összes | 17,8 % | 9,1 % | 5,0 % | 4,1 % | |
| proton | 5 tornyon belül a széltől | 60,8 % | 31,4 % | 15,4 % | 12,4 % | 85 % |
| pion | összes | 18,7 % | 9,8 % | 5,5 % | 4,6 % | |
| pion | 5 tornyon belül a széltől | 60,7 % | 32,8 % | 16,0 % | 13,2 % | 83 % |
| elektron | összes | 9,1 % | 3,1 % | 1,7 % | 1,2 % | |
| elektron | 5 tornyon belül a széltől | 32,6 % | 10,0 % | 7,0 % | 6,2 % | 68 % |

A p̂/p − 1 σ68-a (teszt): összeg 19,39 / 19,05 / 7,90 %, fák 12,93 / 13,34 / 5,88 %, fák a hellyel 8,83 / 9,27 /
4,85 %, háló 7,68 / 8,10 / 4,41 % (proton / pion / elektron).

- **Fák, hosszanti profil:** a 2. fejezet gbdt_60 becslője, x–y információ nélkül.
- **Fák, profil + hely:** ugyanezek a jellemzők, és mellettük az energiával súlyozott x, y és sugár, a keresztirányú
  szélesség, a szél távolsága és θ_geo (`gbdtxy_60`); cellaszintű x–y alak nincs benne.
- **Értelmezés:** a hosszanti profil kb. a felére csökkenti az alsó farkat. A maradék nagyobb része akkor tűnik el, ha a
  becslő tudja, hol van a zápor és milyen közel a széléhez; a háló ezt a cellák tornyhelyéből tanulja meg, külön „szél”
  bemenet nélkül. A háló további javulása (proton: 5,0 % → 4,1 %, σ68 8,83 → 7,68 %) jöhet a konvolúciókkal látott x–y
  alakból; mivel a fák és a háló modelltípusban is különböznek, ez erre csak felső becslés.
- Számok: [`calib_tails_edge.csv`](results/v3/calib_tails_edge.csv).

## A hálók felső farka

- p̂/p > 1,5: a protonzáporok 2,0 %-a, a pionzáporok 2,7 %-a; ezek 91 %-a, illetve 84 %-a 5 tornyon belül van a széltől,
  és az összeg mediánban az impulzusuk 11 %-át, illetve 17 %-át látta.
- A p ≥ 20 GeV/c záporok közül azoknál, amelyeknél az összeg 30 %-nál kevesebbet látott (mediánban kb. 5 %-ot), a háló
  medián p̂/p-je 0,87 (proton), illetve 0,86 (pion), a 10–90 %-os tartomány kb. 0,45–1,42, és 18 %-uk 1,2 fölött van.
  Ahol az összeg 60–80 %-ot látott, ott a tartomány kb. 0,78–1,15.
- A felső farok tehát főleg erősen szivárgó záporokból áll, amelyek elveszett energiáját a háló átlagban visszaadja, de
  egyenként széles szórással. A hálókat ln p-n Huber-veszteséggel tanítottuk.
- Számok: [`calib_overcomp.csv`](results/v3/calib_overcomp.csv).

## A becslők egymás mellett

![becslők](results/v3/figures/methods_test.png)

σ68 részecskénként az összes tesztzáporon (az ábrán 5 GeV/c-nként); a képlet a v3 6. fejezetének desztillált hw#1
korrekciója az energiaösszegre, illetve θ_geo-ra; a fák a hw#1 hosszanti profilját használják, x–y információ nélkül.

| | proton | pion | elektron |
|---|---|---|---|
| impulzus: energiaösszeg (kalibrált) | 19,39 % | 19,05 % | 7,90 % |
| impulzus: energiaösszeg + képlet (hw#1) | 13,15 % | 14,37 % | 7,00 % |
| impulzus: fák, hw#1 profil | 13,13 % | 13,55 % | 6,04 % |
| impulzus: háló, hw#1 | 8,36 % | 8,71 % | 4,84 % |
| impulzus: háló, 60 réteg | 7,68 % | 8,10 % | 4,41 % |
| szög: θ_geo (energiaközéppont, háló nélkül) | 4,024 mrad | 3,448 mrad | 0,557 mrad |
| szög: θ_geo + képlet (hw#1) | 2,299 mrad | 2,053 mrad | 0,481 mrad |
| szög: háló, hw#1 | 1,197 mrad | 1,025 mrad | 0,331 mrad |
| szög: háló, 60 réteg | 1,021 mrad | 0,861 mrad | 0,306 mrad |

- A sorrend minden részecskénél és feladatnál ugyanaz: háló nélküli becslés, képlet, fák (impulzus), hw#1 háló,
  60 rétegű háló. Protonimpulzusnál a képlet és a fák egyformák (13,15 és 13,13 %).
- Szkript: [`v3_methods_fig.py`](../scripts/v3_methods_fig.py); 5 GeV/c-nként: [`methods_test.csv`](results/v3/methods_test.csv).

## Hová néznek a 60 rétegű hálók a zápor saját keretében

![pion](results/v3/figures/cam60_pion.png)

A tesztpárok bent maradó (a széltől ≥ 5 torony) záporai, p 40–50 GeV/c, θ 20,5–21,5°, mindegyik zápor egyedül: 2 194
proton-, 2 431 pion- és 2 614 elektronzápor. Keret: az origó az első réteg energiaközéppontja, w a valódi irány. A
Grad-CAM a leadott energiához viszonyítva látszik (piros: az energiarészénél több súly). A regressziós Shap-CAM-ben a
rétegek a játékosok, és egy rétegen belül definíció szerint az energiát követi, ezért rétegenként szerepel.

| részecske | rétegen belül a Grad-CAM átlagos tengelytávolsága − az energiáé: impulzus / szög | a zápor első rétegétől számított 0–9. réteg: energia / impulzus Grad-CAM / szög Grad-CAM / szög Shap-CAM | ugyanígy az 50–59. réteg: energia / impulzus Grad-CAM / impulzus Shap-CAM |
|---|---|---|---|
| proton | −6,8 mm / +18,2 mm | 22,0 % / 23,0 % / 38,7 % / 38,0 % | 5,8 % / 10,8 % / 7,3 % |
| pion | −2,0 mm / +18,9 mm | 20,7 % / 22,3 % / 37,6 % / 37,8 % | 5,6 % / 10,6 % / 9,3 % |
| elektron | +10,6 mm / +2,5 mm | 78,8 % / 79,0 % / 76,1 % / 52,7 % | – (az elektronzáporok korábban véget érnek) |

- **Hadronok:** az impulzusháló rétegen belül az energiát követi, kicsit közelebb a tengelyhez; a Grad-CAM-je az 50–59.
  rétegnek az energiarészük kb. kétszeresét adja (a Shap-CAM 1,3–1,7-szeresét). A szögháló a tengelytől távolabb
  (kb. +18 mm) és a zápor első tíz rétegére néz.
- **Elektronok:** a kompakt elektronzáporoknál más a kép: az impulzusháló az energiánál kijjebb néz (+10,6 mm), a
  szögháló alig tér el tőle (+2,5 mm).
- A Grad-CAM azt mutatja, mire érzékeny a kimenet, nem oksági felbontás.
- Proton és elektron: [`cam60_proton.png`](results/v3/figures/cam60_proton.png),
  [`cam60_electron.png`](results/v3/figures/cam60_electron.png); számok: `cam60_<részecske>.csv`.

## Az orákulum optimuma a v3 párokon

Az átfedési orákulum pontos 13 csatornás optimuma a 269 508 pion tesztpáron ([`v3_oracle_dp.py`](../scripts/v3_oracle_dp.py), [`oracle_dp_pion_test.json`](results/v3/oracle_dp_pion_test.json)): optimum 3 2 2 2 2 2 3 3 3 4 6 8 20 η 0,218, hw#1 0,242, közel egyenletes 5 4 5 4 5 5 4 5 5 4 5 4 5 0,298, ePIC 7 0,453. Az orákulum azt méri, mennyire keveri egy felosztás a két zápor energiáját egy cellába; nem a hálók hibája (az a MAE_w60).

## A hálók sebessége: mi korlátozza, és meddig gyorsítható

**Mit mérünk:** a GPU memóriájában már ott lévő cellákból a háló kimenetéig: a tokenek felépítése a cellákból, a
szomszédkeresés és a háló. A fájlolvasás és a host → GPU másolás nincs benne. Egy H200, bf16 autocast (ahogy a hálók
futnak), a tesztzáporok egy rögzített véletlen mintája, 32 768 zápor (szegmentációnál 8 192 pár), 3 menet mediánja
bemelegítés után. A hálók minden lenti sebességét egyébként üres GPU-n mértük (2026-12-20): a H200-at más munkák is
használják, ezért minden mérés megvárta, hogy a GPU 30 s-ig üres legyen (átlagosan legfeljebb 5 %-os kihasználtság, vagy
100 W alatti fogyasztás), és megismételtük, ha a három menete 3 %-nál jobban eltért (a szegmentáció batch-méret szerinti
méréseinél 5 %), ha a GPU a mérés utáni 10 s-ban foglalt volt, vagy ha közben egy ismert másik GPU-munka indult; a
menetek minden sebesség mellett ott vannak (`runs`). A tesztzáporok részben lendület szerint rendezve vannak tárolva,
ezért az elsők kicsik; a korábbi [`speed.json`](results/v3/speed.json) ezeket mérte, ezért a számai legfeljebb 22 %-kal
nagyobbak, mint a v3 kódé a véletlen mintán (lendület és szög +1 és +22 % között, szegmentáció −4 és +12 % között; a 60
rétegű pion és proton lendületháló: 13 356 és 12 660 kontra 11 872 és 10 548 zápor/s). A pontosságot a teljes
tesztmintán mérjük.

**Hová megy a GPU-idő** ([`v3_stage_time.py`](../scripts/v3_stage_time.py),
[`stage_time_pion.json`](results/v3/stage_time_pion.json); pion lendületháló, 2 048 záporos batchek):

| lépés | 60 réteg | 13 (hw#1) | 7 (ePIC 7) | 60 réteg, a változtatásokkal |
|---|---|---|---|---|
| x–y konvolúciók (3 blokk) | 79,7 % | 81,3 % | 80,8 % | 71,3 % |
| szelet-tokenek: összegzés, szeletösszegek | 8,4 % | 8,0 % | 8,1 % | 12,2 % |
| cella-token MLP | 4,4 % | 4,5 % | 4,6 % | 6,4 % |
| szomszédkeresés | 3,2 % | 2,2 % | 2,0 % | 3,9 % |
| z transformer (4 réteg) | 2,9 % | 1,7 % | 1,8 % | 4,2 % |
| tokenépítés a cellákból | 1,4 % | 2,1 % | 2,6 % | 1,9 % |
| fej | 0,0 % | 0,1 % | 0,1 % | 0,0 % |
| összesen záporonként: v3 kód → a változtatásokkal | 80,1 → 55,1 µs | 41,6 → 28,8 µs | 31,6 → 22,7 µs | 55,1 µs |

Az x–y konvolúciók viszik az idő 80–81 %-át, a z transformer 2–3 %-ot: az szeletenként egy tokennel dolgozik, a
konvolúció viszont minden cellához 9 szomszéd × 96 számot gyűjt össze. A munka memóriakorlátos: a PyTorch profilerben a
v3 kóddal a gyűjtések, a LayerNormok, az elemenkénti lépések és a típuskonverziók a GPU-idő 93 %-át, a mátrixszorzások
6 %-át adják (záporonként 824 MFLOP, a H200 bf16 csúcsteljesítményének 1,0 %-a); a lenti változtatások és a
`torch.compile` után a mátrixszorzások, részben a gyűjtéssel összevonva, a csúcs 6 %-át érik el
([`v3_profile.py`](../scripts/v3_profile.py), [`profile_pion.json`](results/v3/profile_pion.json)). Több számítási
teljesítmény kevesebb sávszélességgel nem segít: egy RTX 5090 1,8 TB/s, a H200 4,8 TB/s, így ezekhez a hálókhoz kb.
2,5–3 RTX 5090 kellene egy H200 helyett (becslés a sávszélességből, nem mérés). Egy 2 048 pionzáporos batch a v3 kóddal
21,3 GB GPU-memóriát kér, a lenti változtatásokkal 8,6 GB-ot, lefordítva 7,4 GB-ot, tehát elfér egy 32 GB-os kártyán.

**Mit változtattunk** (`FAST_INFERENCE` és `PACKED_DEPTH_ATTENTION` a [`net3.py`](../readout/net3.py)-ban; a 2–4. csak
gradiens nélkül, az 1. ugyanazokat a szomszédlistákat adja, így a tanítás változatlan):
1. a 3×3 szomszédok a cellák kulcsainak rendezésével és eltolásonként bináris kereséssel, batchenként sűrű rács helyett
   (ugyanazok a szomszédlisták);
2. a szomszédok összegyűjtése bf16-ban, egy hozzáfűzött nullsorral, fp32-es gyűjtés és maszkkal szorzás helyett;
3. az x–y szűrők mélység/szélesség szerinti modulációja (z és w MLP-je) csatornánként egyszer, nem cellánként;
4. a szegmentációs hálókban a mélységi figyelem (figyelem minden torony csatornái mentén) csak a foglalt csatornákon:
   egy torony cellái egyetlen, változó hosszú sorozat a PyTorch memóriatakarékos figyelemkernelének, ahelyett hogy
   minden tornyot a kiolvasás összes csatornájára kiegészítenénk egy kitöltési maszkkal; a query, key és value csak a
   cellákra készül, ugyanazokkal a súlyokkal. Ugyanazt számolja: szigorú fp32-ben egyetlen cella A-aránya sem mozdul
   többet, mint 0,009, és 2 048 tesztpár átlagos MAE_w60-ának eltérése legfeljebb 0,000002, mind a 12 szegmentációs
   hálóra; bf16-ban az egyes cellákat annyira mozdítja, amennyire a bf16 kerekítése a kitöltéssel is: az fp32-höz képest
   a cellák 0,9–5,5 %-át mozdítja 0,01-nél többel, kitöltve 0,9–5,4 %-át
   ([`v3_depth_check.py`](../scripts/v3_depth_check.py),
   [`depth_check_<részecske>.json`](results/v3/depth_check_pion.json));

aztán 512 (64) helyett 2 048 záporos (256 páros) batchek, és `torch.compile` (`mode="max-autotune-no-cudagraphs"`,
`dynamic=True`): a PyTorch fordítója, amely végigköveti a hálót, és a sok apró, memóriakorlátos GPU-kernelt néhány
generált (Triton) kernellé vonja össze. Más formátumba nem alakítunk semmit; a lefordított háló ugyanabban a Python
folyamatban fut. [`v3_speed_opt.py`](../scripts/v3_speed_opt.py),
[`speed_opt_<részecske>.json`](results/v3/speed_opt_pion.json).

**A leggyorsabb változat** (a változtatások és `torch.compile`, bf16): zápor (pár) másodpercenként, idő záporonként
(páronként), és a szorzó a v3 kódhoz (512-es / 64-es batch) képest:

| | 60 réteg | 13 (hw#1) | 7 (ePIC 7) | 7 (5/10/15) |
|---|---|---|---|---|
| proton, lendület | 68 839 (14,5 µs, 6,5×) | 126 013 (7,9 µs, 6,5×) | 159 693 (6,3 µs, 6,3×) | 156 262 (6,4 µs, 6,3×) |
| proton, szög | 68 826 (14,5 µs, 6,5×) | 125 979 (7,9 µs, 6,5×) | 160 103 (6,2 µs, 6,3×) | 156 117 (6,4 µs, 6,3×) |
| proton, szegmentáció (pár) | 8 100 (123 µs, 3,7×) | 13 064 (76,5 µs, 3,2×) | 15 542 (64,3 µs, 3,1×) | 15 278 (65,5 µs, 3,1×) |
| pion, lendület | 76 722 (13,0 µs, 6,5×) | 141 996 (7,0 µs, 6,4×) | 178 750 (5,6 µs, 6,3×) | 175 031 (5,7 µs, 6,3×) |
| pion, szög | 76 931 (13,0 µs, 6,5×) | 142 083 (7,0 µs, 6,4×) | 179 051 (5,6 µs, 6,3×) | 175 597 (5,7 µs, 6,3×) |
| pion, szegmentáció (pár) | 9 033 (111 µs, 3,7×) | 14 473 (69,1 µs, 3,2×) | 17 036 (58,7 µs, 3,2×) | 16 797 (59,5 µs, 3,2×) |
| elektron, lendület | 233 010 (4,3 µs, 5,4×) | 376 467 (2,7 µs, 5,5×) | 474 198 (2,1 µs, 6,1×) | 451 186 (2,2 µs, 6,0×) |
| elektron, szög | 233 783 (4,3 µs, 5,4×) | 374 218 (2,7 µs, 5,5×) | 477 607 (2,1 µs, 6,1×) | 456 304 (2,2 µs, 5,7×) |
| elektron, szegmentáció (pár) | 30 663 (32,6 µs, 4,7×) | 36 224 (27,6 µs, 5,9×) | 38 142 (26,2 µs, 6,2×) | 39 523 (25,3 µs, 6,2×) |

**Mindhárom változat** ([`v3_speed_fig.py`](../scripts/v3_speed_fig.py)): mind a 36 háló becslése másodpercenként,
logaritmikus skálán, alatta az idő záporonként (páronként); a felirat a `torch.compile` sebessége a v3 kódéhoz képest.

![sebesség változatonként](results/v3/figures/speed_methods.png)

Ugyanez számokkal, zápor (pár) másodpercenként: v3 kód (512-es / 64-es batch) / a változtatásokkal (2 048 / 256) /
`torch.compile` (2 048 / 256):

| | 60 réteg | 13 (hw#1) | 7 (ePIC 7) | 7 (5/10/15) |
|---|---|---|---|---|
| proton, lendület | 10 548 / 16 049 / 68 839 | 19 483 / 30 482 / 126 013 | 25 377 / 40 160 / 159 693 | 24 719 / 39 041 / 156 262 |
| proton, szög | 10 548 / 16 047 / 68 826 | 19 493 / 30 456 / 125 979 | 25 409 / 40 160 / 160 103 | 24 697 / 39 035 / 156 117 |
| proton, szegmentáció (pár) | 2 179 / 3 611 / 8 100 | 4 043 / 6 467 / 13 064 | 4 994 / 8 196 / 15 542 | 4 916 / 8 007 / 15 278 |
| pion, lendület | 11 872 / 18 223 / 76 722 | 22 147 / 34 857 / 141 996 | 28 461 / 45 580 / 178 750 | 27 778 / 44 263 / 175 031 |
| pion, szög | 11 872 / 18 220 / 76 931 | 22 120 / 34 855 / 142 083 | 28 500 / 45 631 / 179 051 | 27 863 / 44 322 / 175 597 |
| pion, szegmentáció (pár) | 2 421 / 4 075 / 9 033 | 4 467 / 7 263 / 14 473 | 5 358 / 9 093 / 17 036 | 5 296 / 8 921 / 16 797 |
| elektron, lendület | 43 373 / 72 201 / 233 010 | 68 252 / 122 218 / 376 467 | 78 331 / 179 124 / 474 198 | 74 845 / 163 846 / 451 186 |
| elektron, szög | 43 411 / 72 244 / 233 783 | 67 851 / 121 987 / 374 218 | 78 613 / 180 074 / 477 607 | 80 558 / 164 406 / 456 304 |
| elektron, szegmentáció (pár) | 6 479 / 16 519 / 30 663 | 6 102 / 20 513 / 36 224 | 6 185 / 22 693 / 38 142 | 6 396 / 23 278 / 39 523 |

**A pontosság nem változik:** a teljes tesztmintán, mind a 36 hálóra és mindkét gyorsabb változatra a σ68 legfeljebb
0,02 százalékponttal mozdul a lendületnél (pion, 5/10/15, lefordítva: 9,177 → 9,191 %) és 0,004 mrad-dal a szögnél
(pion, 5/10/15, a változtatásokkal: 1,1365 → 1,1401 mrad), a MAE_w60 eltérése legfeljebb 0,00002 (proton, hw#1,
lefordítva: 0,128895 → 0,128877) (`accuracy` a [`speed_opt_<részecske>.json`](results/v3/speed_opt_pion.json)-ban). Ezek
a σ68-ak bf16-tal készültek, ahogy mértük, és a változatokat vetik össze egymással; a v3 táblái fp32-vel
(**Kiértékelés**, v3), és azokhoz képest már maga a bf16 −2,1 és +2,0 % között mozdítja a v3 kód σ68-át (pion, 5/10/15:
9,177 % kontra 9,067 %; a [`precision_test.md`](results/v3/precision_test.md) bf16-os futásában −1,8 és +1,8 % között: a
bf16-os futások kicsit eltérnek egymástól). A változatok között egyes záporok becslése a bf16 kerekítése miatt mozdul, a
σ68 és a MAE_w60 nem. Pion, 60 réteg ([`v3_speed_precision.py`](../scripts/v3_speed_precision.py),
[`speed_precision_pion.json`](results/v3/speed_precision_pion.json)): a változatlan v3 kód két futása között a záporok
0,04 %-a mozdul 1 %-nál többet, a lefordított háló és a v3 kód között 0,9 %-a. Ezek jellemzően rosszul mért záporok (a
hibájuk mediánja a v3 kóddal 43 %, lefordítva 44 %), és 48 %-uknál a lefordított van közelebb az igazsághoz. Hadronoknál
a 13 és 7 csatornás lendülethálók bf16-ban eleve zajosabbak (a v3 kód bf16–fp32 különbsége záporonként σ68 1,1–1,9 %, 60
réteggel 0,3 %; [`precision_test.md`](results/v3/precision_test.md)): ott a hadronzáporok 8,5–20,9 %-a mozdul 1 %-nál és
0,03–0,19 %-a 5 %-nál többet. A szöghálók a hadronzáporok 47–63 %-át mozdítják 0,1 mrad-nál és 1,5–5,9 %-át 0,5 mrad-nál
többel; a változatlan v3 kód két futása is a pionzáporok 27 %-át mozdítja 0,1 mrad-nál többel (60 réteg), és a v3 kód
bf16–fp32 különbsége záporonként σ68 0,17–0,34 mrad. Az elektronok és a szegmentáció jóval kevésbé mozdulnak
(`share_differing` a `speed_opt_<részecske>.json`-ban). Szigorú fp32-ben (TF32 nélkül) a lefordított háló minden záporra
ugyanazt a lendületet adja, mint a v3 kód (a legnagyobb eltérés 0,004 %, σ68 mindkettőben 8,096 %); egymás után mérve a
lendület- és a szögháló fp32-ben a bf16-os sebessége 29 %-ával fut, TF32 mátrixszorzással 67 %-ával (σ68 8,07 %; a TF32
a záporok 3,7 %-át mozdítja 1 %-nál többel a szigorú fp32-höz képest).

**Miért lassabb a szegmentáció, és mit hozott a negyedik változtatás** ([`v3_seg_time.py`](../scripts/v3_seg_time.py),
[`seg_time_<részecske>.json`](results/v3/seg_time_pion.json),
[`profile_pion_seg.json`](results/v3/profile_pion_seg.json),
[`profile_pion_seg_padded.json`](results/v3/profile_pion_seg_padded.json)): lefordítva egy pionpár 60 réteggel 111 µs,
8× annyi, mint egy pionzápor a lendülethálóban (13,0 µs); minden részecskére és kiolvasásra 8–12× annyi, `torch.compile`
nélkül 4–8× annyi. A v3 kód szerint kitöltött mélységi figyelemmel 11–15× annyi volt (pion, 60 réteg: 193 µs, kitöltés
nélkül ugyanabban a `v3_seg_time.py`-futásban 111 µs). A szegmentációs háló GPU-ideje lépésenként, a változtatásokkal,
`torch.compile` nélkül, 256 pionpáros batchekkel:

| lépés, µs/pár | 60 réteg | 13 (hw#1) | 7 (ePIC 7) | 7 (5/10/15) |
|---|---|---|---|---|
| x–y konvolúciók (3 blokk) | 74,3 | 38,0 | 28,5 | 29,3 |
| két slot (3 kör figyelem) | 50,2 | 26,0 | 19,5 | 20,1 |
| mélységi figyelem tornyonként | 47,8 (kitöltve: 107,4) | 32,2 (kitöltve: 46,7) | 28,1 (kitöltve: 37,9) | 28,4 (kitöltve: 38,1) |
| 4. x–y blokk | 24,7 | 12,7 | 9,5 | 9,8 |
| a többi: szelet-tokenek, szeletösszegek, indexelés | 18,7 | 10,1 | 7,8 | 8,0 |
| tokenépítés (a pár celláinak egyesítése) | 7,4 | 6,9 | 7,1 | 7,1 |
| vissza a cellákhoz (MLP) | 7,4 | 3,8 | 2,9 | 2,9 |
| cella-token MLP | 6,9 | 3,9 | 3,1 | 3,1 |
| szomszédkeresés | 4,7 | 3,0 | 2,5 | 2,6 |
| z transformer (4 réteg) | 3,3 | 1,8 | 1,6 | 1,6 |
| összesen | 245,4 (kitöltve: 305,6) | 138,4 (kitöltve: 153,7) | 110,4 (kitöltve: 122,0) | 112,9 (kitöltve: 123,8) |
| cellák páronként (egy zápor) | 2 481 (1 331) | 1 250 (702) | 923 (530) | 950 (545) |
| kitöltött mélységi figyelem: helyek cellával | 11,0 % | 25,5 % | 35,0 % | 36,0 % |

- **Több cella:** egy párban 1,7–1,9× annyi cella van, mint egy záporban (a két zápor cellái, ahol közös cellába esnek,
  összevonva), és a háló mindegyiket címkézi.
- **Több lépés cellánként:** a lendülethálóval közös lépések (tokenépítés, cella-token MLP, szomszédkeresés, a három x–y
  blokk, szelet-tokenek, z transformer) a pionpárok idejének 46–47 %-át viszik; a tornyonkénti mélységi figyelem, a
  negyedik x–y blokk, a két slot (három kör figyelem a pár összes cellájára) és az MLP vissza a cellákhoz 53–54 %-át.
- **Kitöltés, amit a negyedik változtatás megszüntetett:** a v3 kód a mélységi figyelemhez minden tornyot a kiolvasás
  összes csatornájára kiegészített; 60 réteggel ezeknek a helyeknek csak 10–11 %-ában van cella (hw#1: 26–27 %, 7
  csatorna: 30–37 %). Kitöltve a mélységi figyelem volt a pionpárok legnagyobb lépése (30–35 % `torch.compile` nélkül);
  lefordítva egyetlen generált kernel, amely a figyelemkernelnek előkészíti a kitöltési maszkot, a GPU-idő 34 %-át
  vitte, maga a figyelemkernel 12 %-ot (pion, 60 réteg, PyTorch profiler). Csak a foglalt csatornákon a mélységi
  figyelem 60 réteggel 2,2–2,3× gyorsabb (hw#1-gyel 1,4–1,7×, 7 csatornával, ahol a kitöltés kevesebbet pazarolt,
  1,3–1,4×), és a lefordított háló 60 réteggel 1,52–1,74× olyan gyors (hw#1-gyel 1,12–1,21×, 7 csatornával 1,03–1,14×;
  `torch.compile` nélkül 1,04–1,24×; 256 páros batchek).
- **A `torch.compile`** a változtatásokhoz képest 1,7–2,2× gyorsít (kitöltött mélységi figyelemmel 1,5–1,8×), a
  lendület- és a szöghálóknál 2,6–4,3×; mindkét háló egyetlen gráfba fordul, törés nélkül.
- **Batch-méret:** hadronpároknál nem ez a korlát (256 → 512 pár lefordítva: +5 és +13 % között). Az elektronpárok
  kicsik (173–471 cella), ott 512 pár 26–61 %-kal gyorsabb, mint 256; a fenti sebességtábla és az ábra 256 páros
  batch-csel készült (a v3 kód 64-gyel).

**C++ és TensorRT** (pion lendület, 60 réteg; [`cpp_runs_pion.txt`](results/v3/cpp_runs_pion.txt)): mindhárom lassabb,
mint a `torch.compile` Pythonban (76 722 zápor/s), ugyanazzal a pontossággal.
- Ugyanaz a fordító előre, C++-hoz (AOTInductor): a [`v3_export_aoti.py`](../scripts/v3_export_aoti.py) egy `.pt2`
  csomagot ír a tokenépítéssel, a szomszédkereséssel és a hálóval, a [`cpp/v3_infer`](../cpp/v3_infer) libtorch-csal
  tölti be: fp32/TF32-ben 24 448 zápor/s (2 048–8 192 záporos batchekkel: 24 188–24 448), σ68 7,98 % 16 384 mintazáporon
  (PyTorch fp32: 7,99 %). bf16-ban a csomag lefordul, de futáskor hibát ad a PyTorch 2.10 futtatójában
  (`aoti_torch_get_data_ptr`).
- TensorRT 10.16 ([`v3_export_trt.py`](../scripts/v3_export_trt.py), [`cpp/v3_trt`](../cpp/v3_trt)): a háló törzse ONNX
  → engine; a tokenépítés és a szomszédkeresés PyTorchban marad (a TensorRT 10-ben nincs searchsorted és unique réteg, a
  TopK legfeljebb 3 840 értéket rendez), a szórásos összegzések TensorRT pluginként futnak. fp32 (TF32 mátrixszorzással,
  ahogy a PyTorch-os összevetésben is): σ68 8,10 % a teljes tesztmintán (PyTorch fp32 8,10 %), csak az engine 39 245
  zápor/s Pythonban (39 298 C++-ban), a tokenépítéssel 32 967/s. bf16 (strongly typed, az összegek fp32-ben): σ68
  8,12 %, 28 571/s (C++-ban 28 690/s). Ha a TensorRT rétegenként maga választ bf16-ot vagy fp16-ot, lassabb és rossz
  (σ68 9,4 %; fp16-ban NaN). 512-es batchek: 2 048-cal az fp32-es engine-nek nem volt elég a GPU-memória.

A fák sebességét ([Echter_XGBoost](https://github.com/EgyipTomi425/Echter_XGBoost), 75–85 M sor/s a H200-on) egy
benchmark modellen mérték (500 fa, 19 jellemző), és már közel van a memória-sávszélességhez; a mi fizikai fáinkat
([`v3_classic.py`](../scripts/v3_classic.py)) nem mértük.

## Reprodukálás

```
python lib/scripts/v3_classic.py --with-position
python lib/scripts/v3_calib_overlay.py                 # Robi notebookja és eseménytáblája kell hozzá (csak olvasás)
python lib/scripts/v3_cam_60.py --species pion         # és proton, electron; a v3 dashboard-táblái kellenek hozzá
python lib/scripts/v3_methods_fig.py
python lib/scripts/v3_speed_opt.py --species pion          # és proton, electron: v3 kód, a változtatások, torch.compile
python lib/scripts/v3_stage_time.py --species pion        # GPU-idő lépésenként
python lib/scripts/v3_profile.py --species pion           # kerneltípusok, a bf16 csúcs hányada, batch-memória
python lib/scripts/v3_speed_precision.py --species pion   # záporonként: v3 kód és lefordított, bf16 / fp32 / TF32
python lib/scripts/v3_seg_time.py --species pion          # és proton, electron: miért lassabb a szegmentáció
python lib/scripts/v3_profile.py --species pion --task seg   # a szegmentációs háló kerneltípusai
python lib/scripts/v3_profile.py --species pion --task seg --padded   # ugyanez kitöltött mélységi figyelemmel (v3 kód)
python lib/scripts/v3_depth_check.py --species pion      # és proton, electron: mélységi figyelem, csak foglalt és kitöltött
python lib/scripts/v3_speed_fig.py                        # a három változat ábrája
python lib/scripts/v3_export_aoti.py --species pion --task energy --readout 60 --max-autotune --test-showers 16384
lib/cpp/v3_infer/build.sh && lib/cpp/v3_infer/v3_infer lib/cache/v3/aoti/pion_energy_60.pt2 lib/cache/v3/aoti/test_pion_60 2048
python lib/scripts/v3_export_trt.py --species pion --readout 60 --precision fp32 --dump   # TensorRT 10 kell hozzá, lásd a szkriptet
```

---

# v3 (2026-12-09): négy kiolvasás a 2M-os adathalmazokon, nulláról tanított x–y hálókkal

Minden szám a zárolt teszthalmazon van, egyszer kiértékelve; 193 független ellenőrzés fut le hibátlanul
([`checks_val_test.txt`](results/v3/checks_val_test.txt)). A modellek, az eseményenkénti eredmények és az összes ábra a
`v3_2026_12` release-ben vannak. Teljes táblázatok: [`final_test_hu.md`](results/v3/final_test_hu.md).

## Beállítás

- **Adat.** Részecskénként 2 000 000 zápor (proton, pion, elektron), 0–80 GeV/c, 1 GeV/c-s binenként egyenletesen. A
  záporokat binenként véletlenszerűen osztottuk fel: 1,4 M / 300 k / 300 k (tanító / validációs / teszt). A
  szegmentációs párok az #5-ös issue szabályait követik (p–p, π–π, e–e; 0 / 10 / 20 / 30 / 40+ %-os átfedési osztályok;
  egy pár sosem lép át halmazhatárt). Tanító párok: 1 472 239 / 1 460 237 / 1 392 224; tesztpárok: 265 090 / 269 508 /
  303 888.
- **Kiolvasások.**
  - 60 réteg;
  - hw#1 = 3 2 2 2 2 3 3 3 8 8 8 8 8: 13 csatorna, a 2/3/8 rétegű összeadók orákulum-optimuma (II/B fázis), a #3-as
    issue célja;
  - ePIC 7 = 5 5 10 10 10 10 10: az ePIC LFHCal-geometria (`lfhcal.xml` a 26.08.0-s tagig) 7 hosszanti kiolvasási
    szegmense, elöl az 5 rétegű szegmensekkel; a 2025-ös tervjelentés a 60 réteget 7, 5 vagy 10 rétegű szegmensbe vonja
    össze ([eRD107, 2025. április](https://indico.bnl.gov/event/27200/contributions/104725/attachments/61256/105228/erd107_ProgressRep_Apr2025.pdf)). A 26.09.0-s tagtól (2026. szeptember) az `lfhcal.xml` 8 szegmensű,
    5 5 5 5 10 10 10 10; ez a kiolvasás nem része az összevetésnek;
  - 5/10/15 = 5 5 5 5 10 15 15: bónusz, mennyibe kerül egy finomabb elejű 7 csatornás összevonás.
- **Hálók.** Részecskénként, feladatonként és kiolvasásonként egy x–y háló, a csatornák által közösen használt x–y
  szűrőkkel.
  - Szegmentáció: XYClsZNet két slottal, 1,17 M paraméter.
  - Impulzus (ln p) és polárszög: XYClsZReg, 0,83 M paraméter.
  - Nulláról tanítva: 5 epoch, batch 256, AdamW, bf16, csúcs-tanulási ráta 3·10⁻⁴ (szegmentáció) és 4·10⁻⁴ (impulzus,
    szög). A csúcs az 1. epoch végéig tart, utána koszinusszal 10 %-ra esik a 3. epoch végéig, az utolsó két epochban
    lineárisan 1 %-ra. Egy seed.
  - Tanítási zaj: a protonimpulzus második seeddel σ68 7,69 %-ot ad a 7,68 % mellett (+0,0 % [−0,3; +0,3]).
- **Koordináták: csak abszolút.** A `local` keret a valódi beesési szöggel forgat, ez csak szimulációban létezik, és a
  szög ott a rétegek dőléséből leolvasható. A `trans` keret minden részecskét a saját első rétegébe tol; két zápornál
  ehhez tudni kellene, melyik találat melyik részecskéé (ez épp a szegmentáció célja), és elveszíti a becsapódási
  pontot (a régi modelleknél a szög `trans`-ban 63 mrad, abszolútban 1,9 mrad, [`lib/README.hu.md`](../README.hu.md)).
- **Mérőszámok.**
  - Szegmentáció: MAE_w60, az energiával súlyozott |p̂ − f| a 60 rétegű cellákon.
  - Impulzus: a p̂/p − 1 σ68-a = (q84 − q16) / 2, mellette a medián |p̂/p − 1| (MdAPE).
  - Szög: a θ̂ − θ σ68-a.
  - Romlás = mérőszám / mérőszám(60 réteg) − 1 ugyanazokon az eseményeken, páros bootstrap 95 %-os intervallummal.
  - Orákulum η (tanító párok): 0 = olyan jó, mint 60 réteg, 1 = olyan rossz, mint egyetlen csatorna.
- **Kiértékelés:** fp32-ben, determinisztikus GPU-algoritmusokkal: két új futás a proton hw#1 teszthalmazon
  (szegmentáció és impulzus) bitre visszaadja a tárolt eseményenkénti eredményeket
  ([`determinism_test.md`](results/v3/determinism_test.md)). bf16-os kiértékeléssel és az alapértelmezett
  GPU-algoritmusokkal két futás páronként eltér (a 265 090 pár 45 %-ánál több mint 10⁻⁴-nel a MAE_w60, egyes pároknál
  legfeljebb 0,475-tel), az átlagos MAE_w60 viszont csak 1,5·10⁻⁵-nel mozdul. A hálók bf16-tal tanultak, és bf16-os
  kiértékeléssel a kimenetek kissé eltérnek: protonzáporonként a polárszög σ68 = 0,20–0,34 mrad-dal tér el az
  fp32-től, az összesített teszteredmények −1,8 és +1,8 % között, a kiolvasások romlása legfeljebb 3,8 százalékponttal
  (polárszög). A kiolvasások sorrendje mindkettőben ugyanaz ([`precision_test.md`](results/v3/precision_test.md)).

## 1. A négy kiolvasás

![impulzus: romlás a 60 réteghez 5 GeV/c-nként](results/v3/figures/bins_energy_loss_test.png)

Impulzus: a romlás a 60 réteghez 5 GeV/c-nként, a medián abszolút hiba (MdAPE) szerint; az alábbi táblázat a σ68-at
és a medián abszolút hibát adja. Satírozva: a tanítási tartomány széle (4.1).

| részecske | kiolvasás | orákulum η | szegmentáció MAE_w60 | impulzus σ68 | impulzus medián \|p̂/p − 1\| | polárszög σ68 |
|---|---|---|---|---|---|---|
| proton | 60 réteg | 0 | 0,1232 | 7,68 % | 4,61 % | 1,021 mrad |
| proton | hw#1 (13) | 0,240 | 0,1288 (+4,5 %) | 8,36 % (+8,8 %) | 5,12 % (+10,9 %) | 1,197 mrad (+17,2 %) |
| proton | 5/10/15 (7) | 0,411 | 0,1342 (+8,9 %) | 8,66 % (+12,7 %) | 5,47 % (+18,6 %) | 1,335 mrad (+30,8 %) |
| proton | ePIC 7 | 0,476 | 0,1364 (+10,7 %) | 8,61 % (+12,1 %) | 5,58 % (+21,0 %) | 1,338 mrad (+31,1 %) |
| pion | 60 réteg | 0 | 0,1091 | 8,10 % | 4,79 % | 0,861 mrad |
| pion | hw#1 (13) | 0,251 | 0,1137 (+4,2 %) | 8,71 % (+7,5 %) | 5,23 % (+9,2 %) | 1,025 mrad (+19,0 %) |
| pion | 5/10/15 (7) | 0,424 | 0,1200 (+10,0 %) | 9,07 % (+12,0 %) | 5,75 % (+20,1 %) | 1,145 mrad (+32,9 %) |
| pion | ePIC 7 | 0,484 | 0,1280 (+17,4 %) | 8,92 % (+10,2 %) | 5,63 % (+17,5 %) | 1,163 mrad (+35,0 %) |
| elektron | 60 réteg | 0 | 0,0434 | 4,41 % | 2,85 % | 0,306 mrad |
| elektron | hw#1 (13) | 0,175 | 0,0462 (+6,4 %) | 4,84 % (+9,6 %) | 3,12 % (+9,6 %) | 0,331 mrad (+8,1 %) |
| elektron | 5/10/15 (7) | 0,406 | 0,0555 (+27,9 %) | 5,31 % (+20,3 %) | 3,42 % (+20,1 %) | 0,390 mrad (+27,7 %) |
| elektron | ePIC 7 | 0,443 | 0,0559 (+28,8 %) | 5,36 % (+21,4 %) | 3,50 % (+23,0 %) | 0,398 mrad (+30,2 %) |

A romlások 95 %-os intervallumainak legnagyobb félszélessége: ±0,6 százalékpont.

Zárójelben: a romlás a 60 réteghez képest. Az abszolút romlások, az intervallumok, az átfedési osztályok és az
impulzustartományok a [`final_test_hu.md`](results/v3/final_test_hu.md)-ben vannak.

- **Mindenhol ugyanaz a sorrend:** 60 réteg < hw#1 < a két 7 csatornás kiolvasás, mind a kilenc részecske × feladat
  esetben. Szegmentációnál a négy kiolvasás sorrendje az orákulum η sorrendje.
- **A hw#1 (13 csatorna)** szegmentációban 4–6 %-ot, impulzusban 8–10 %-ot, szögben 8–19 %-ot veszít; a 7 csatornás
  kiolvasások 9–29 %-ot, 10–21 %-ot és 28–35 %-ot.
- **A két 7 csatornás kiolvasás** (az arányuk páros bootstrappel, [`seven_test_hu.md`](results/v3/seven_test_hu.md)): az
  5/10/15 jobb szegmentációban (mindhárom részecskénél), szögben pionnál és elektronnál (protonnál az intervallumon belül
  egyenlő) és elektronimpulzusban; az ePIC 7 σ68 szerint jobb hadronimpulzusban (proton +12,1 kontra +12,7 %, pion
  +10,2 kontra +12,0 %).
- **Konzisztencia:** a teszt egyezik a validációval (azonos sorrend, 0,9 %-on belüli értékek). A medián abszolút hiba is
  60 réteg < hw#1 < 7 csatornás kiolvasás sorrendet ad, nagyobb romlásokkal (proton hw#1: +10,9 kontra +8,8 %), és
  protonnál fordított sorrendben állítja a két 7 csatornás kiolvasást.

## 2. Mit nyerünk a hálóval a kaloriméteres becslésekhez képest?

![kaloriméteres becslések és a háló](results/v3/figures/reference_test.png)

Impulzus σ68 a tesztzáporokon. Összeg: a látható energia összege kalibrációs görbével (nem függ a kiolvasástól). Fa:
gradiens-boosted fák a kiolvasás hosszanti profilján (csatornánként energia és cellaszám), x–y információ nélkül
([`v3_classic.py`](../scripts/v3_classic.py)). Nyereség = 1 − σ68(háló) / σ68(referencia).

| részecske | kiolvasás | összeg | fa | háló | nyereség az összeghez | nyereség a fához | kiolvasás romlása: fa | kiolvasás romlása: háló |
|---|---|---|---|---|---|---|---|---|
| proton | 60 réteg | 19,39 % | 12,93 % | 7,68 % | 60,4 % | 40,6 % | – | – |
| proton | hw#1 (13) | 19,39 % | 13,13 % | 8,36 % | 56,9 % | 36,3 % | +1,5 % | +8,8 % |
| proton | ePIC 7 | 19,39 % | 13,23 % | 8,61 % | 55,6 % | 34,9 % | +2,4 % | +12,1 % |
| proton | 5/10/15 (7) | 19,39 % | 13,34 % | 8,66 % | 55,3 % | 35,1 % | +3,2 % | +12,7 % |
| pion | 60 réteg | 19,05 % | 13,34 % | 8,10 % | 57,5 % | 39,3 % | – | – |
| pion | hw#1 (13) | 19,05 % | 13,55 % | 8,71 % | 54,3 % | 35,7 % | +1,6 % | +7,5 % |
| pion | ePIC 7 | 19,05 % | 13,71 % | 8,92 % | 53,2 % | 34,9 % | +2,8 % | +10,2 % |
| pion | 5/10/15 (7) | 19,05 % | 13,73 % | 9,07 % | 52,4 % | 33,9 % | +2,9 % | +12,0 % |
| elektron | 60 réteg | 7,90 % | 5,88 % | 4,41 % | 44,1 % | 25,0 % | – | – |
| elektron | hw#1 (13) | 7,90 % | 6,04 % | 4,84 % | 38,8 % | 19,8 % | +2,6 % | +9,6 % |
| elektron | ePIC 7 | 7,90 % | 6,36 % | 5,36 % | 32,1 % | 15,7 % | +8,0 % | +21,4 % |
| elektron | 5/10/15 (7) | 7,90 % | 6,35 % | 5,31 % | 32,8 % | 16,4 % | +8,0 % | +20,3 % |

- A háló σ68-a minden kiolvasással hadronoknál 34–41 %-kal, elektronnál 16–25 %-kal kisebb a fáénál, és 7 csatornás
  kiolvasással is kisebb, mint a fáé 60 rétegen (proton 8,66 kontra 12,93 %).
- A kiolvasások sorrendje a fánál ugyanaz, de a fa sokkal kevesebbet veszít a durvább kiolvasásokkal (hadronoknál
  1,5–3,2 %); a háló 7,5–12,7 %-ot. Intervallumok: [`reliability/reference_test.md`](results/v3/reliability/reference_test.md).

## 3. Hol van a Shap-CAM súlya a mélység mentén?

![szegmentáció](results/v3/figures/profiles_seg.png)
![impulzus](results/v3/figures/profiles_energy.png)
![polárszög](results/v3/figures/profiles_angle.png)

- **Szegmentáció:** a cellák a játékosok (egzakt, a slotok rögzítve), és a célmennyiség energiával súlyozott, ezért a
  rétegenkénti súly minden kiolvasásnál a rétegenkénti energiát követi.
- **Impulzus és szög:** a csatornák a játékosok. Egy hiányzó csatorna megtartja az energiáját és az egyszerű
  összegzőit; csak a tanult x–y jellemzői cserélődnek az esemény átlagára. A profilok tehát azt mutatják, mit ad hozzá
  egy réteg alakja az energiákon felül. A találat nélküli rétegek pontosan nullát kapnak (64 záporon, mindkét
  Shapley-módszerrel ellenőrizve).
- Eseményenkénti részesedések átlaga: regressziós modellenként 100 000 véletlen tesztzápor, szegmentációnál az összes
  tesztpár; a csupa nulla Shapley-értékű események (legfeljebb 0,6 %) kimaradnak.
  Előjeles profilok: [`signed_energy.png`](results/v3/figures/signed_energy.png) (az előjel az esemény-átlag
  alapállapothoz viszonyít).

Kiegészítő ábrák (a 3D detektornézetek, a slot attention, az előjeles profilok, a pion és az elektron ábrái):
[`results/v3/EXTENDED.hu.md`](results/v3/EXTENDED.hu.md).

## 4. Bontások

### 4.1 Impulzus GeV-enként

![medián abszolút hiba GeV-enként](results/v3/figures/bins_energy_error_test.png)

- A medián |p̂/p − 1| 1 GeV/c-s binenként; 5 GeV/c alatt külön panelen. Az átlagot (MAPE) itt nem használjuk: 10 GeV/c
  alatt a protonzáporok 1–7 %-a, a pionzáporok 7–12 %-a kap p̂ > 2p becslést (elektronnál 1 GeV/c alatt 5–6 %), és ezek
  adják az átlag 49–96 %-át.
- Satírozva: 70–80 GeV/c, a tanítási tartomány széle. A hálók kb. 81 GeV/c fölé nem becsülnek; a medián p̂/p 79–80
  GeV/c-n 0,96-ra esik (elektronnál 0,98-ra), és a hibák ott anélkül csökkennek, hogy jobb lenne a mérés.
- A 60 réteghez mért romlás 5 GeV/c-nként az 1. fejezet tetején lévő ábrán van.

### 4.2 A detektor széle

| részecske | záporok | arány | σ68, 60 réteg | több mint 2× hiba | romlás: hw#1 | romlás: ePIC 7 | romlás: 5/10/15 |
|---|---|---|---|---|---|---|---|
| proton | energia ≥ 5 toronyra a széltől | 75,2 % | 5,85 % | 0,42 % | +9,8 % | +13,7 % | +14,3 % |
| proton | energia < 5 toronyra a széltől | 24,8 % | 20,71 % | 6,99 % | +4,2 % | +5,6 % | +5,7 % |
| pion | energia ≥ 5 toronyra a széltől | 74,6 % | 6,06 % | 0,86 % | +8,1 % | +11,1 % | +13,1 % |
| pion | energia < 5 toronyra a széltől | 25,4 % | 22,84 % | 8,93 % | +5,3 % | +7,2 % | +7,8 % |
| elektron | energia ≥ 5 toronyra a széltől | 81,0 % | 4,06 % | 0,04 % | +9,7 % | +22,1 % | +20,7 % |
| elektron | energia < 5 toronyra a széltől | 19,0 % | 6,88 % | 1,80 % | +8,2 % | +19,4 % | +19,7 % |

Távolság: a zápor celláinak energiával súlyozott rácstávolsága a legközelebbi torony nélküli rácsponttól. A szél
közelében az impulzushiba hadronoknál három-négyszer, elektronnál 1,7-szer nagyobb. A jól tartalmazott záporoknál a
kiolvasások romlása 0,1–1,6 százalékponttal nagyobb, mint az összes záporon. Intervallumok és finomabb távolságbontás:
[`reliability/edge_test.md`](results/v3/reliability/edge_test.md).

### 4.3 5 GeV/c alatt

| részecske | p (GeV/c) | záporok | medián p̂/p | σ68 | több mint 2× hiba | medián \|p̂ − p\| (GeV/c) | a fa σ68-a |
|---|---|---|---|---|---|---|---|
| proton | 0–0,5 | 61 | 1,548 | 26,5 % | 9,8 % | 0,243 | 26,5 % |
| proton | 0,5–1 | 3 689 | 1,017 | 7,5 % | 1,1 % | 0,027 | 12,4 % |
| proton | 1–2 | 3 750 | 1,020 | 14,1 % | 3,0 % | 0,123 | 70,4 % |
| proton | 2–5 | 11 250 | 1,041 | 14,9 % | 5,3 % | 0,326 | 53,5 % |
| pion | 0–0,5 | 1 463 | 1,102 | 34,4 % | 10,0 % | 0,054 | 515,3 % |
| pion | 0,5–1 | 2 287 | 1,062 | 29,9 % | 11,0 % | 0,126 | 330,8 % |
| pion | 1–2 | 3 750 | 1,038 | 27,4 % | 10,9 % | 0,235 | 152,0 % |
| pion | 2–5 | 11 250 | 1,027 | 18,0 % | 9,5 % | 0,358 | 61,4 % |
| elektron | 0–0,5 | 1 753 | 1,090 | 38,4 % | 9,5 % | 0,055 | 105,3 % |
| elektron | 0,5–1 | 1 997 | 1,015 | 20,9 % | 2,3 % | 0,104 | 32,8 % |
| elektron | 1–2 | 3 750 | 1,016 | 15,8 % | 1,2 % | 0,156 | 21,1 % |
| elektron | 2–5 | 11 250 | 1,009 | 10,8 % | 1,0 % | 0,242 | 12,7 % |

A 60 rétegű háló; referencia: a fa a 60 réteges profilon. A proton 0–0,5 GeV/c-s binje 61 záport tartalmaz
([`reliability/lowp_test.md`](results/v3/reliability/lowp_test.md)).

### 4.4 Szegmentáció kiolvasásonként: mennyire használható a szétválasztás?

![a két zápor energiája a szétválasztás után](results/v3/figures/seg_usability_test.png)

| részecske | kiolvasás | MAE_w60 | a kiolvasás alsó korlátja | a háló a korlát fölött | medián \|Ê/E − 1\|, kisebb zápor | mindkét energia 10 %-on belül | 10 %-on belül, közös tornyú párok |
|---|---|---|---|---|---|---|---|
| proton | 60 réteg | 0,1232 | 0,0000 | 0,1232 | 4,1 % | 66,6 % | 59,1 % |
| proton | hw#1 (13) | 0,1288 | 0,0291 | 0,0996 | 4,3 % | 65,3 % | 57,7 % |
| proton | 5/10/15 (7) | 0,1342 | 0,0431 | 0,0912 | 4,5 % | 64,1 % | 56,1 % |
| proton | ePIC 7 | 0,1364 | 0,0477 | 0,0887 | 4,6 % | 63,8 % | 55,8 % |
| pion | 60 réteg | 0,1091 | 0,0000 | 0,1091 | 3,8 % | 67,6 % | 59,8 % |
| pion | hw#1 (13) | 0,1137 | 0,0275 | 0,0862 | 3,9 % | 66,6 % | 58,5 % |
| pion | 5/10/15 (7) | 0,1200 | 0,0399 | 0,0801 | 4,1 % | 65,3 % | 56,8 % |
| pion | ePIC 7 | 0,1280 | 0,0438 | 0,0843 | 4,5 % | 63,4 % | 54,3 % |
| elektron | 60 réteg | 0,0434 | 0,0000 | 0,0434 | 1,0 % | 79,6 % | 75,9 % |
| elektron | hw#1 (13) | 0,0462 | 0,0155 | 0,0307 | 0,8 % | 78,9 % | 74,4 % |
| elektron | 5/10/15 (7) | 0,0555 | 0,0264 | 0,0292 | 1,0 % | 75,9 % | 70,7 % |
| elektron | ePIC 7 | 0,0559 | 0,0278 | 0,0281 | 1,0 % | 76,0 % | 70,8 % |

- **Alsó korlát:** annak a válasznak a MAE_w60-a, amelyet a kiolvasás legjobb esetben enged (minden csatorna valódi
  aránya); 60 rétegnél 0.
- **A hálók minden kiolvasással az alsó korlát fölött vannak, 60 rétegen is:** hadronoknál 0,08–0,12-vel,
  elektronnál 0,03–0,04-gyel. A kiolvasások közötti MAE_w60-különbségeket (hadronoknál +0,005…+0,019) ezért főleg az
  szabja meg, mit tudnak a hálók feloldani; az alsó korlátok (hadronoknál 0,03–0,05) mutatják, mekkorára nőhetnének.
- **Energiák a szétválasztás után:** azoknak a pároknak az aránya, ahol mindkét zápor látható energiája 10 %-on belül
  van, a kiolvasások között 0,7–4,3 százalékponttal változik. Az átfedés dönt: átfedés nélkül a párok 94–97 %-a, 20–40+
  %-os átfedésnél a hadronpároknak csak 36–60 %-a ([`seg_usability_test.md`](results/v3/seg_usability_test.md)).
- A B zápor energiája az A-éból adódik, Ê_B = E_tot − Ê_A, mert egy cella arányai 1-re összegződnek.

### 4.5 Szegmentáció: példapárok és átfedési osztályok

![10 %-os átfedés](results/v3/figures/seg_example_proton_10.png)
![30 %-os átfedés](results/v3/figures/seg_example_proton_30.png)
![40+ %-os átfedés](results/v3/figures/seg_example_proton_40.png)

- **Kiválasztás:** átfedési osztályonként az a tesztpár, amelynek a MAE_w60-a 60 réteggel az osztály mediánja.
- **Oszlopok:** minden cella valódi A-aránya; a kiolvasás legjobb válasza (a cella csatornájának valódi aránya); a háló.
- Pion- és elektronpéldák: `seg_example_<részecske>_<osztály>.png` a [`figures`](results/v3/figures) mappában.

| proton tesztpárok | 0 % | 10 % | 20 % | 30 % | 40+ % |
|---|---|---|---|---|---|
| mindkét zápor ≥ 5 toronyra a széltől | 60,4 % | 75,9 % | 81,3 % | 38,2 % | 2,6 % |
| MAE_w60, 60 réteg | 0,0034 | 0,0308 | 0,1892 | 0,2392 | 0,2155 |
| MAE_w60, ha minden cellában p = 0,5 | 0,5000 | 0,4994 | 0,4731 | 0,4317 | 0,3817 |
| arány | 0,007 | 0,062 | 0,400 | 0,554 | 0,565 |
| döntöttség ⟨\|2p − 1\|⟩ | 0,994 | 0,955 | 0,696 | 0,553 | 0,497 |

- A 30 és 40+ %-os osztályban a protonpárok többségében az egyik zápor a detektor széle közelében van; a pionosztályok
  ugyanilyenek, az elektronosztályok nem ([`seg_classes_test.md`](results/v3/seg_classes_test.md)).
- Hadronoknál a 40+ osztály MAE_w60-a kisebb a 30 %-osénál (proton 0,216 a 0,239 mellett), mert ott a valódi arányok
  kevésbé szélsőségesek: a mindenhol p = 0,5 válasz MAE_w60-a 0,38 a 0,43 mellett. Ehhez a válaszhoz viszonyítva a hiba
  mindhárom részecskénél monoton nő az átfedéssel.

### 4.6 Shap-CAM impulzusonként

![impulzus, proton](results/v3/figures/momentum_energy_proton.png)
![szegmentáció, proton](results/v3/figures/momentum_seg_proton.png)
![a 40–59. réteg részesedése](results/v3/figures/back_energy.png)

- 10 GeV/c-s binenként, a 60 rétegű háló: rétegenként a |φ|-részesedés és az energiarészesedés.
- Az utolsó ábrán: a 40–59. réteg részesedése a |φ|-ben a négy kiolvasásra, valamint az energiában.
- Pion és elektron: `momentum_<feladat>_<részecske>.png`.

## 5. Bónusz: a detektor hátulja (protonimpulzus)

| kiolvasás | csatorna | σ68 | romlás a 60 réteghez [95 %] |
|---|---|---|---|
| 60 réteg, seed 0 | 60 | 7,68 % | – |
| 60 réteg, seed 1 (tanítási zaj) | 60 | 7,69 % | +0,0 % [−0,3; +0,3] |
| hw#1: 3 2 2 2 2 3 3 3 \| 8 8 8 8 8 | 13 | 8,36 % | +8,8 % [+8,4; +9,3] |
| finom első 20 × 1 \| hw#1 hátulja 8 8 8 8 8 | 25 | 8,07 % | +5,0 % [+4,7; +5,4] |
| hw#1 eleje 3 2 2 2 2 3 3 3 \| finom hátsó 40 × 1 | 48 | 7,99 % | +3,9 % [+3,6; +4,3] |
| csak a 0–39. réteg, a hátulja elhagyva | 40 | 10,80 % | +40,5 % [+39,9; +41,3] |

Tesztzáporok; minden modellt a főmodellekkel azonos módon tanítottunk ([`back/ablation_test.md`](results/v3/back/ablation_test.md)).

- **Eleje és hátulja.** A hw#1 romlása két részre bomlik: a hátulja 8 rétegű csatornákba vonva +5,0 %, az eleje 2–3
  rétegű csatornákba vonva +3,9 %. A kettő összege, kb. 9 %, közel van a hw#1 +8,8 %-ához. Mindkettő jóval a tanítási zaj
  fölött van.
- **Az elhagyás nem összevonás.** A 40–59. réteg nélkül az újratanított háló 40,5 %-ot veszít; ugyanezeket a rétegeket a
  hw#1 szerint összevonva 5,0 %-ot.
- **Kitakarás** (validáció): a betanított 60 rétegű hálóból elhagyva a rétegeket a σ68 7,66 %-ról 9,47 %-ra (40–49.
  réteg) vagy 9,30 %-ra (50–59. réteg) nő. A blokk energiarészével osztva a romlás a 0–9. rétegnél a legnagyobb, utána
  az 50–59. rétegnél; a Shap-CAM |φ|-részesedése az energiarésszel osztva ugyanezt a két blokkot teszi előre (1,44 és
  1,35; a többi tízrétegű blokk 0,68–0,88) ([`back/occlusion_val.csv`](results/v3/back/occlusion_val.csv),
  [`back/occupancy.txt`](results/v3/back/occupancy.txt)).
- **Az összevonás újratanítás nélkül nem emulálható.** Ha egy blokk energiáját egyenletesen szétosztjuk a rétegei között,
  és így adjuk a 60 rétegű hálónak, a protonok p̂/p − 1 mediánja +0,3 %-ról +6 % (50–59. réteg) és +75 % (minden réteg
  ePIC 7 szerint) közé kerül. A háló ilyen bemenetet sosem látott, ezért ez nem mérés; az összevonást csak újratanított
  hálókkal értékeltük ([`back/merge_val.csv`](results/v3/back/merge_val.csv)).

## 6. A hw#1 hálók korrekciói képletként (szimbolikus desztilláció)

Hogyan kaptuk a képleteket:
1. **A hálók kimenetei.** A hw#1 impulzus- és szöghálók végső pontozási kimenetei a validációs és a tesztzáporokon.
2. **Referencia.** Egy egyszerű, háló nélküli becslés: impulzusnál a 2. fejezet kalibrált látható energiaösszege,
   g(E_vis); polárszögnél θ_geo, a zápor energiaközéppontjának polárszöge a kölcsönhatási pontból nézve (ez a háló
   bemenete is). A cél a háló korrekciója ehhez képest: Δ = ln p̂ − ln g(E_vis), illetve Δθ = θ̂ − θ_geo mrad-ban.
   Egy meglévő becslés maradékára képletet illeszteni nem új (pl. Bartlett és mtsai., arXiv:2402.17492).
3. **Jellemzők** a 13 csatornás kiolvasásból, a cellákból úgy, ahogy a háló látja őket:
   - lgE: az E_vis tízes alapú logaritmusa GeV-ben;
   - depth: az energiával súlyozott átlagos csatornahelyzet, rétegekben;
   - t10: annak a csatornának a közepe, amelyben az összegzett energia eléri a 10 %-ot, rétegekben;
   - f_tail: a 44–59. réteg energiarésze;
   - lg_rho: a kiolvasási cellánkénti átlagos energia tízes alapú logaritmusa, MeV-ben;
   - r_rms: az energiával súlyozott keresztirányú szélesség az energiaközéppont körül, mm-ben;
   - d_edge: a cellák energiával súlyozott távolsága a legközelebbi torony nélküli helytől, toronyban;
   - slope: a cellák energiával súlyozott radiális meredeksége a mélység mentén, mrad-ban;
   - theta_geo: θ_geo mrad-ban.

   Impulzus: lgE, depth, t10, f_tail, lg_rho, r_rms, d_edge. Polárszög: theta_geo, slope, depth, t10, r_rms, lgE,
   d_edge.
4. **Keresés.** Szimbolikus regresszió PySR-rel (Cranmer, arXiv:2305.01582): + − × /, gyök, négyzet, log és exp, az
   abszolút eltérés mint veszteség, legfeljebb 25 csomópont, 20 000 validációs záporon illesztve.
   - A képletet 50 000 másik validációs záporon választottuk: a Pareto-front legegyszerűbb tagja, amely a hálótól mért
     legkisebb átlagos abszolút eltérés 2 %-án belül van.
   - Feladatonként hat változat közül (négyzetes vagy abszolút veszteség, keresési méret, további jellemzők, ritka
     könyvtári regresszió) ezek a beállítások tartják meg a legnagyobb részt további 50 000 validációs záporon, amelyre
     egyik változatot sem illesztettük ([`symbolic_variants_hw1.md`](results/v3/symbolic_variants_hw1.md)).
5. **Egyszer mérve a tesztzáporokon,** a kiírt képlettel:
   - R² a háló korrekciójához, az összes záporon és a legnagyobb eltérésű 1 % nélkül;
   - σ68 az igazsághoz képest: a referenciáé, a referencia és a képlet együttesé, valamint a hálóé;
   - a háló referenciához mért σ68-javulásából a képlet által megtartott rész, a tesztzáporokra vett 95 %-os bootstrap
     intervallummal;
   - összevetésként: egy második keresés (más seed, más illesztési minta), és boosted fák ugyanezeken a jellemzőkön,
     amelyek nem képletek, de megmutatják, mennyit tudnak kifejezni ezek a jellemzők.

| részecske | feladat | méret | R² a hálóhoz: összes / a legnagyobb eltérésű 1 % nélkül | σ68: referencia / képlet / háló | a háló nyereségéből megtartott rész: képlet [95 %] / második seed / boosted fa |
|---|---|---|---|---|---|
| proton | impulzus | 21 | 0,57 / 0,69 | 19,39 % / 13,15 % / 8,36 % | 57 % [56; 57] / 48 % / 78 % |
| proton | polárszög (mrad) | 21 | 0,69 / 0,83 | 4,024 / 2,299 / 1,197 | 61 % [61; 61] / 62 % / 66 % |
| pion | impulzus | 17 | 0,48 / 0,58 | 19,05 % / 14,37 % / 8,71 % | 45 % [44; 46] / 40 % / 79 % |
| pion | polárszög (mrad) | 23 | 0,23 / 0,82 | 3,448 / 2,053 / 1,025 | 58 % [57; 58] / 55 % / 66 % |
| elektron | impulzus | 18 | 0,39 / 0,79 | 7,90 % / 7,00 % / 4,84 % | 29 % [29; 30] / 31 % / 38 % |
| elektron | polárszög (mrad) | 19 | 0,58 / 0,71 | 0,557 / 0,481 / 0,331 | 33 % [32; 34] / 28 % / 45 % |

A képletek (méret = a csomópontok száma; a jellemzők a fenti listában):

- proton, impulzus (21 csomópont): ln p̂ − ln g(E_vis) = `0.250085*f_tail + 0.580999*(1.35616/d_edge**0.5 + 0.00124844*r_rms - 0.766621)/(0.153794*d_edge*exp(1.9285*lgE) + 0.156482)`
- proton, polárszög (21 csomópont): θ̂ − θ_geo (mrad) = `0.98214*depth*(0.00501386*slope - 0.00637481*theta_geo + 0.225711)*(0.303414*lgE - 0.157331*exp(1.9285*lgE) + 0.076812*log(t10) - 0.162374)`
- pion, impulzus (17 csomópont): ln p̂ − ln g(E_vis) = `-1.03379/(exp(1.91921*lgE + 0.0203439*r_rms + 8.02776/d_edge) + 0.206753) + 1.82562/d_edge**2`
- pion, polárszög (23 csomópont): θ̂ − θ_geo (mrad) = `8.88737*(0.00642556*slope - 0.00756675*theta_geo)*(1.03874e-5*depth*r_rms*(0.105531*t10 + 0.00756675*theta_geo*(1.91921*lgE - 1.81395)) - 0.109946)`
- elektron, impulzus (18 csomópont): ln p̂ − ln g(E_vis) = `-0.374188/(0.0845225*r_rms + 0.281789)**2 + 0.269339/(d_edge*depth*(0.151866*d_edge - 0.0739547))`
- elektron, polárszög (19 csomópont): θ̂ − θ_geo (mrad) = `1.8776*((d_edge**2*(0.0038044*d_edge + 1.051e-6*slope**2 - 0.03295) + 6.9803*lgE**2 + 1.0108)/d_edge**2)**0.5`

- **Megtartott rész.** A képletek a háló nyereségének 29–61 %-át tartják meg (hadronok 45–61 %, elektron 29–33 %). A
  tesztzáporokra vett intervallumok ±1 százalékponton belül vannak, de a második keresés 28–62 %-ot tart meg, és
  legfeljebb 9 ponttal tér el az elsőtől (protonimpulzus: 57 és 48 %). A két keresés jobban eltér egymástól, mint
  amennyit a tesztminta megenged.
- **Boosted fák** ugyanezeken a jellemzőkön 38–79 %-ot tartanak meg. Hadronimpulzusnál a képletek sokkal kevesebbet
  (45–57 % a 78–79 % mellett), a hadronok szögénél kevesebbet (58–61 % a 66 % mellett).
- **Kiugró esetek.** Abszolút eltéréssel illesztve a képletek a legtöbb záporon követik a hálót, de nem mindegyiken: a
  legnagyobb eltérésű 1 % hordozza a négyzetes eltérés 33–87 %-át, és a záporok legfeljebb 0,2 %-án egy képlet kilép a
  háló korrekcióinak tartományából, egyes záporokon messze (pion szög: legfeljebb 1,37 rad, a háló legfeljebb
  0,13 rad). Ezért az R² az összes záporon 0,23–0,69, az 1 % nélkül 0,58–0,83.
- **Alak.** A két keresés impulzusképletei alakban eltérnek, így egyetlen tagjuk sem egyértelmű leírása a hálónak. Mind
  a négy hadron-szögképletben (két részecske, két keresés) van egy a·slope − b·theta_geo + c alakú tényező, ahol
  b/a = 1,16–1,46 (kettőben c = 0), és háromban a korrekció arányos a depth-szel.

## 7. Dashboard-táblák

A tesztpárok a 60 rétegű, a hw#1 és az ePIC 7 hálók kimeneteivel, a #4-es issue csomagolt elrendezésében (Martin útmutatója:
`hits_all_models` 2-es sémaverzió a két időoszlop nélkül, 67 oszlop). Részecskénként és kiolvasásonként egy tábla, a
szerveren a `lib/cache/dashboard_v3/v3_<részecske>_<kiolvasás>/` mappában, `_manifest.json`-nal
([`v3_dashboard.py`](../scripts/v3_dashboard.py)).

| részecske | kiolvasás | párok | sorok | részfájlok | méret | bájt/sor |
|---|---|---|---|---|---|---|
| proton | 60 réteg | 265 090 | 826 213 513 | 2 | 21,6 GB | 26,1 |
| proton | hw#1 (13) | 265 090 | 826 213 513 | 2 | 17,9 GB | 21,6 |
| proton | ePIC 7 | 265 090 | 826 213 513 | 2 | 16,5 GB | 20,0 |
| pion | 60 réteg | 269 508 | 728 349 045 | 2 | 19,5 GB | 26,8 |
| pion | hw#1 (13) | 269 508 | 728 349 045 | 2 | 16,1 GB | 22,1 |
| pion | ePIC 7 | 269 508 | 728 349 045 | 2 | 15,0 GB | 20,5 |
| elektron | 60 réteg | 303 888 | 161 310 637 | 1 | 4,9 GB | 30,1 |
| elektron | hw#1 (13) | 303 888 | 161 310 637 | 1 | 4,0 GB | 24,7 |
| elektron | ePIC 7 | 303 888 | 161 310 637 | 1 | 3,3 GB | 20,7 |
| összesen | | | 5 147 619 585 | | 118,7 GB | 23,1 |

- **Sorok:** egy pár minden záporának minden találata egy sor; a mindkét zápor által eltalált cella egy A és egy B sor,
  mint a korábbi exportban. Az `event_number` a pár, az `overlap` az osztálya (#5).
- **cellID:** pozíciónként egy azonosító. A mintákban két kódolás van, és egy azonosító két pozíciót is jelölhet.
- **Hálók:** csak az abszolút keret oszlopaiban van kimenet; a local és trans hálóoszlopok nullák.
- **Térképek:** Grad-CAM és Shap-CAM kiolvasási cellánként (torony × csatorna), a detektor saját pozícióin, páronként
  (szegmentáció) vagy záporonként (impulzus, szög) normálva, 6 tizedesre kerekítve. Az impulzus és a szög Shap-CAM-je a
  hw#1-nél és az ePIC 7-nél pontos (a csatornák mind a 2^C koalíciója), 60 rétegnél 32 játékossorrenddel mintavételezett.
  A hw#1-nél 32 sorrend záporonként a térkép skálájának 12–14 %-ával térne el a pontostól (medián,
  [`shapley_sampling_proton_hw1.md`](results/v3/shapley_sampling_proton_hw1.md)).
- **Ellenőrzések:**
  - a sorok párról párra (MAE_w60, Ê_A/E_A − 1) és záporról záporra (becslések) visszaadják a végső pontozást;
  - táblánként 32 véletlen párt függetlenül újraépítettünk a nyers záportáblákból, a hálók értékeit más batch-ekben
    újraszámolva (`v3_dashboard.py spotcheck`);
  - az útmutató elrendezési szabályait a kiírt fájlokon újra ellenőrizzük.

## Reprodukálás

A [`lib/scripts/v3_run_all.sh`](../scripts/v3_run_all.sh) sorrendben felsorolja a lépéseket: a Parquet záportáblák és a
párkészletek (`lib/pairgen/run_pairs2m.sh`), a tanítási gyorsítótárak (`xy2m_data.py`, `xy2m_split.py`), az orákulum, a
36 háló (`v3_queue.sh`), a tesztkiértékelés, az ábrák és táblázatok (`v3_*.py`), a detektor hátuljának vizsgálata
(`v3_back.py`), a bf16/fp32 összevetés (`v3_precision.py`), az ellenőrzések (`v3_verify.py`), a dashboard-táblák a
független ellenőrzéseikkel (`v3_dashboard.py`) és a szimbolikus desztilláció (`v3_symbolic.py`). A checkpointok
ellenőrzőösszegei: [`lib/checkpoints_v3.sha256`](../checkpoints_v3.sha256).

---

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
predikciót adnak, mint a régi hálók, 4,8–6,0-szor kevesebb paraméterrel (közös szűrők). Ezek ennek az
összehasonlításnak a hálói, csak a háló futását mérve, a régi pipeline-ok batch-eivel; a v3 hálók mostani sebessége,
a cellától a kimenetig és a gyorsítás után, a v4 rész
[A hálók sebessége](#a-hálók-sebessége-mi-korlátozza-és-meddig-gyorsítható) fejezetében van.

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
