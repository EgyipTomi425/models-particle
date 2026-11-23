# Irodalom: mitől lehetnek pontosabbak a modellek (2026-09-23)

A gyűjtés célja: mely módszerek javíthatják a **szegmentációt** (A/B energiafrakció
voxelenként, egymást átfedő hadronzáporokban) és az **impulzus-regressziót**.

369 publikáció, témák szerint csoportosítva. A dokumentum végén a döntések összefoglalója és a
feltárt gondok állnak.

Minden tétel mellett egy mondatban szerepel, mit tanultunk belőle. A megjelölések jelentése:

- **[alkalmazva]**: bekerült a modellekbe;
- **[mérve]**: kipróbáltuk, és ablációval döntöttünk;
- **[ötlet]**: későbbi lépésnek jó jelölt;
- **[elvetve]**: mérlegeltük, most nem éri meg.

## 1. Zápor-szétválasztás, klaszterezés, szegmentáció kaloriméterben

1. Shower Separation in Five Dimensions for Highly Granular Calorimeters using ML — https://arxiv.org/abs/2407.00178 — hit-szintű (x, y, z, E, t) bemenet, cellánkénti energiafrakció-célérték; a töltött és semleges hadron szétválasztása a fő teszt. **[alkalmazva: hit-szintű kódoló]**
2. A novel layered reconstruction framework for longitudinally segmented EM calorimeter — https://arxiv.org/abs/2503.09163 — rétegenkénti rekonstrukció; a longitudinális szerkezet explicit kezelése.
3. Reconstruction of electromagnetic showers in calorimeters using Deep Learning — https://arxiv.org/abs/2311.17914 — CNN és GNN klaszterezés átfedő záporokra.
4. Point Cloud Deep Learning Methods for Particle Shower Reconstruction in the DHCAL — https://arxiv.org/abs/2412.11208 — DeepSets és gráf-transformer pontfelhőn; a hitek egyedi kezelése többet ad a hisztogramnál.
5. Shower Identification in Calorimeter using Deep Learning — https://arxiv.org/abs/2103.16247 — CNN zápor-azonosítás cellaenergiákon.
6. Reconstruction of overlapping electromagnetic showers in calorimeters using Transformers — https://arxiv.org/abs/2603.18172 — a jelöltablakok közti attention csökkenti a szétdarabolódást; globális kontextus kell az átfedéshez. **[alkalmazva: axiális és globális attention marad]**
7. Enhancing Photon Identification with Neural Network Methods — https://arxiv.org/abs/2511.10533 — BDT, DNN és ResNet-CNN összevetése cellaenergiákon.
8. Graph Clustering: a graph-based clustering algorithm for the LHCb ECAL — https://link.springer.com/article/10.1140/epjc/s10052-023-11332-1 — gráfalapú klaszterezés, energiamegosztás a közös cellákon.
9. AI-Assisted Object Condensation Clustering at CLAS12 — https://arxiv.org/abs/2503.11277 — GravNet pozíciókódolás és Transformer-kódoló hiteken, object condensation veszteséggel.
10. End-to-end multi-particle reconstruction in high occupancy imaging calorimeters with GNNs — https://arxiv.org/abs/2204.01681 — egylépéses, sok-részecskés rekonstrukció energiafrakciókkal.
11. Multi-particle reconstruction in the HGCAL using object condensation and GNNs — https://arxiv.org/abs/2106.01832 — object condensation; a „kondenzációs pont" analógiája a mi zápor-kezdőpontunknak.
12. Machine Learning Power Week 2023: Clustering in Hadronic Calorimeters — https://arxiv.org/abs/2508.09938 — hadronklaszterezési benchmark: a hadronzáporok hajlamosak a túldarabolásra.
13. Graph Neural Networks in Particle Physics: Implementations, Innovations, and Challenges — https://arxiv.org/abs/2203.12852 — áttekintés: a frakció-regresszió csomóponti feladatként jelenik meg.
14. Machine Learning for Event Reconstruction in the CMS Phase-2 HGCAL Endcap — https://arxiv.org/abs/2510.01851 — TICL; a nagy granularitás és az időzítés kiaknázása.
15. TIGER: A Topology-Agnostic, Hierarchical Graph Network for Event Reconstruction — https://arxiv.org/abs/2510.08162 — hierarchikus gráf; a többléptékű aggregáció segít.
16. Supervised Jet Clustering with GNNs for Lorentz Boosted Bosons — https://arxiv.org/abs/2008.06064 — felügyelt klaszterezés csomópont-hozzárendeléssel.
17. Machine Learning for Particle Flow Reconstruction at CMS — https://arxiv.org/abs/2203.00330 — ML particle flow.
18. Scalable Multi-Task Learning for Event Reconstruction with Heterogeneous GNNs — https://arxiv.org/abs/2504.21844 — a többfeladatos tanulás közös reprezentációja segít. **[ötlet: szegmentáció, energia és szög közös törzzsel]**
19. MLPF: Efficient machine-learned particle-flow reconstruction using GNNs — https://arxiv.org/abs/2101.08578 — közvetlenül fizikai mennyiségre optimalizált GNN.
20. Progress towards an improved particle flow algorithm at CMS with ML — https://arxiv.org/abs/2303.17657
21. Full event interpretation with ML-based particle-flow reconstruction in CMS — https://arxiv.org/abs/2601.17554
22. ML for the Cluster Reconstruction in the CALIFA Calorimeter at R3B — https://arxiv.org/abs/2506.09088
23. Denoising Graph Super-Resolution towards Improved Collider Event Reconstruction — https://arxiv.org/abs/2409.16052 — szuperfelbontás durva cellákból. **[ötlet: a cellánál finomabb szuperfelbontás]**
24. Antineutron reconstruction in EM calorimeters with mixed-representation learning (MrCAL) — https://arxiv.org/abs/2607.11139 — kép- és hit-token ág kombinálva. **[alkalmazva: voxel- és hit-ág]**
25. Learning representations of irregular particle-detector geometry with distance-weighted graph networks (GravNet/GarNet) — https://arxiv.org/abs/1902.07987 — cellánkénti energiafrakció-kimenet; √E-súlyozott veszteség; átfedési metrika 0,2–0,8 közti frakciókra. **[a mi veszteségünk és átfedés-metrikánk innen jön]**
26. Distance-Weighted GNNs on FPGAs for Real-Time — https://www.frontiersin.org/journals/big-data/articles/10.3389/fdata.2020.598927/pdf
27. Graph Neural Networks for Particle Tracking and Reconstruction — https://arxiv.org/abs/2012.01249
28. Graph Neural Networks in Particle Physics (review) — https://arxiv.org/abs/2007.13681
29. Graph neural networks at the Large Hadron Collider — https://www.nature.com/articles/s42254-023-00569-0
30. Using GNNs for hadronic clustering — https://arxiv.org/abs/2604.20518
31. Cluster Reconstruction in EM Calorimeters Using ML Methods — https://arxiv.org/abs/2505.24740 — 2D CNN klaszterek átfedésnél, energiamegosztás a közös cellákon.
32. Clustering of electromagnetic showers and particle interactions with GNNs (GrapPA) — https://osti.gov/pages/servlets/purl/1871542
33. Neural Network based Electron Identification in the ZEUS Calorimeter — https://arxiv.org/abs/hep-ex/9505004
34. Particle Flow Calorimetry and the PandoraPFA Algorithm — https://arxiv.org/abs/0907.3577 — a „confusion", vagyis a záporok szétválasztása a korlát, nem a kaloriméteres felbontás. **[motiváció]**
35. Tests of a particle flow algorithm with CALICE test beam data — https://arxiv.org/abs/1105.3417 — két zápor szétválasztása a távolság függvényében. **[a mi átfedési binjeink analógja]**
36. Software compensation in Particle Flow reconstruction — https://arxiv.org/abs/1705.10363
37. ECFA Higgs, electroweak, and top Factory Study — https://arxiv.org/abs/2506.15390
38. Scalable Deep CNNs for Sparse, Locally Dense LArTPC Data — https://arxiv.org/abs/1903.05663 — ritka konvolúció, U-Net és ResNet; a sűrű CNN a ritka adaton pazarló. **[ötlet]**
39. Semantic Segmentation with a Sparse CNN for Event Reconstruction in MicroBooNE — https://arxiv.org/abs/2012.08513
40. Scalable, Proposal-free Instance Segmentation Network for 3D Pixel Clustering (LArTPC) — https://arxiv.org/abs/2007.03083 — beágyazásos instance-szegmentáció.
41. Deep NN Uncertainty Quantification for LArTPC Reconstruction — https://arxiv.org/abs/2302.03787
42. Wire-Cell 3D Pattern Recognition Techniques for Neutrino Event Reconstruction — https://arxiv.org/abs/2110.13961
43. Sparse CNNs for particle … (Fermilab-CONF-23-250) — https://lss.fnal.gov/archive/2023/conf/fermilab-conf-23-250-v.pdf

## 2. Hadronenergia-rekonstrukció, software compensation

44. Software Compensation for Highly Granular Calorimeters using ML — https://arxiv.org/abs/2403.04632 — tér- és időinformáció hitenként; a háló mélységfüggő súlyozást és időfüggő küszöböt tanul (neutronok). **[alkalmazva: hit-szintű energiasűrűség és relatív idő az energiamodellben]**
45. 3D software compensation of hadronic showers in the CRILIN crystal calorimeter — https://arxiv.org/abs/2606.05111
46. Particle Showers in a Highly Granular Hadron Calorimeter — https://arxiv.org/abs/1008.2318
47. Hadronic energy resolution of a highly granular scintillator-steel HCAL using software compensation — https://arxiv.org/abs/1207.4210 — lokális energiasűrűség alapú hit-súlyozás; a hadronfelbontás jelentősen javul. **[alkalmazva]**
48. Exploring the limits of high-energy proton-pion separation in granular calorimeters — https://arxiv.org/abs/2608.19064
49. Optimising longitudinal and lateral granularity for software compensation using DNNs — https://arxiv.org/abs/2101.08150 — lokális energiasűrűségre szabott konvolúciós blokkok. **[alkalmazva: sűrűségcsatornák]**
50. Vertex Imaging Hadron Calorimetry Using AI/ML Tools — https://arxiv.org/abs/2408.15385 — CNN és GNN hadronenergia-regresszió, 13% → 4% felbontás.
51. Calorimetric Measurement of Multi-TeV Muons via Deep Regression — https://arxiv.org/abs/2107.02119
52. On the Use of Neural Networks for Energy Reconstruction in High-granularity Calorimeters — https://arxiv.org/abs/2107.10207 — CNN és GNN pionokra; az időzítés javít.
53. Machine-learning-based prediction of parameters of secondaries in hadronic showers — https://arxiv.org/abs/2205.12534
54. Using GNNs to reconstruct charged pion showers in the CMS HGCAL — https://iopscience.iop.org/article/10.1088/1748-0221/19/11/P11025 — DRN; részleges szivárgás-kompenzáció.
55. Dual-Readout Calorimetry for Future Experiments — https://arxiv.org/abs/2203.04312
56. Exploring DHCAL design and performance with GNNs — https://arxiv.org/abs/2501.00128
57. A Dynamic Reduction Network for Point Clouds — https://arxiv.org/abs/2003.08013 — hitenkénti MLP, majd dinamikus pooling, majd globális jellemzők a fejben. **[mérve: az összenergia-kontextus nem javított, lásd az ablációkat]**
58. Electron and photon reconstruction and identification with CMS — https://arxiv.org/abs/2012.06888 — korrekciós faktor regressziója a nyers energiához.
59. Correcting for Leakage Energy in the SiD Si-W ECal — https://arxiv.org/abs/2002.04100
60. Machine Learning Techniques for Calorimetry (review) — https://www.researchgate.net/publication/363781020_Machine_Learning_Techniques_for_Calorimetry
61. Vision Calorimeter for High-Energy Particle Detection — https://arxiv.org/abs/2601.22097
62. OmniJet-α_C: point cloud calorimeter simulations with generative transformers — https://arxiv.org/abs/2501.05534
63. Image and Point-cloud Classification for Jet Analysis in HEP: A survey — https://arxiv.org/abs/2403.11934
64. Bias and Priors in ML Calibrations for HEP — https://arxiv.org/abs/2205.05084 — a regressziós kalibráció a tanító eloszlás priorját örökli; a bias binenként ellenőrizendő. **[alkalmazva: bias- és binenkénti riport]**
65. Jet energy calibration with deep learning as a Kubeflow pipeline — https://arxiv.org/abs/2308.12724
66. Unifying simulation and inference with normalizing flows — https://journals.aps.org/prd/abstract/10.1103/PhysRevD.111.076004
67. Hadron showers in a highly granular calorimeter (thesis) — https://www.osti.gov/etdeweb/biblio/21397322
68. Shower Leakage Correction in a High Granularity Calorimeter — https://arxiv.org/abs/1201.6260
69. Beam Test Results with Highly Granular Hadron Calorimeters for the ILC — https://arxiv.org/abs/1002.1012
70. Testing Hadronic Interaction Models using a Highly Granular Si-W Calorimeter — https://arxiv.org/abs/1411.7215 — a zápor kezdőpontja (első kemény kölcsönhatás) energiaugrás-kritériummal azonosítható. **[javaslat Robinak: robusztusabb kezdőpont]**
71. Pion and proton showers in the CALICE scintillator-steel AHCAL — https://arxiv.org/abs/1412.2653
72. Track segments in hadronic showers in a highly granular HCAL — https://arxiv.org/abs/1305.7027
73. Testing Hadronic Interaction Models … (2015) — https://arxiv.org/abs/1511.07216
74. Hadron shower decomposition in a highly granular calorimeter — https://www.researchgate.net/publication/273960444
75. The (Un)reasonable Effectiveness of Neural Network in Cherenkov Calorimetry — https://doi.org/10.3390/instruments6040043
76. A Novel Hadronic Calorimeter With A Direct Neutron Readout — https://arxiv.org/abs/2607.08587
77. Precision timing for collider-experiment-based calorimetry — https://arxiv.org/abs/2203.07286 — a késői (neutron) energia ~20%; az időzítés javítja a felbontást. **[alkalmazva: relatív idő]**
78. GLD Detector Outline Document — https://arxiv.org/abs/physics/0607154
79. Performance of photon reconstruction and identification with CMS (8 TeV) — https://arxiv.org/abs/1502.02702
80. Reconstruction of physics objects in the CMS detector — https://arxiv.org/abs/1310.7408
81. Studies of the Response of the Prototype CMS HCAL — https://arxiv.org/abs/hep-ex/0007045
82. Calibration of the CMS hadron calorimeters at 13 TeV — https://arxiv.org/abs/1910.00079
83. Application of Neural Networks for Energy Reconstruction — https://arxiv.org/abs/hep-ex/0012003

## 3. Architektúrák: pontfelhő, ritka és sűrű 3D konvolúció, szimmetria

84. Point-Voxel CNN for Efficient 3D Deep Learning (PVCNN) — https://arxiv.org/abs/1907.03739 — alacsony felbontású voxelág és nagy felbontású pontág; a finom pont-jellemzők kiegészítik a durva voxeleket. **[alkalmazva: PointVoxelEncoder]**
85. 4D Spatio-Temporal ConvNets: Minkowski CNNs — https://arxiv.org/abs/1904.08755 — ritka konvolúció csak a foglalt helyeken. **[ötlet]**
86. Receding Moving Object Segmentation in 3D LiDAR Using Sparse 4D Convolutions — https://arxiv.org/abs/2206.04129
87. PointNet — https://arxiv.org/abs/1612.00593 — közös MLP pontonként, majd szimmetrikus (max) aggregálás. **[alkalmazva]**
88. PointNet++ — https://arxiv.org/abs/1706.02413 — hierarchikus, többléptékű csoportosítás.
89. Point Transformer V2 — https://arxiv.org/abs/2210.05666
90. GTNet: Graph Transformer Network for 3D Point Cloud — https://arxiv.org/abs/2305.15213
91. Improved DGCNN Based on Transformer for Point Cloud Segmentation — https://link.springer.com/chapter/10.1007/978-981-99-9109-9_27
92. PT-WNO: Point Transformer with Wavelet Neural Operator — https://arxiv.org/abs/2606.11466
93. A Survey on Deep Learning Architectures for Point Cloud Classification and Segmentation — https://arxiv.org/abs/2605.17131
94. Efficient point cloud segmentation with multiscale super-patch transformer — https://www.nature.com/articles/s41598-024-63451-8
95. Universal Approximation of Functions on Sets (Deep Sets) — https://arxiv.org/abs/2107.01959 — összeg/átlag aggregálás, univerzális, ha a rejtett dimenzió elég nagy. **[alkalmazva: átlag + max]**
96. ParticleNet: Jet Tagging via Particle Clouds — https://arxiv.org/abs/1902.08570
97. Particle Transformer for Jet Tagging — https://proceedings.mlr.press/v162/qu22b/qu22b.pdf — a páronkénti kölcsönhatás-jellemzők az attentionben sokat számítanak.
98. Patch Hierarchical Attention Transformer for Efficient Jet Tagging — https://arxiv.org/abs/2605.21789
99. Transformer networks for heavy flavor jet tagging — https://arxiv.org/abs/2411.11519
100. 3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation — https://arxiv.org/abs/1606.06650 — a szegmentációs törzsünk alapja.
101. An attempt at beating the 3D U-Net — https://arxiv.org/abs/1908.02182 — egy jól hangolt reziduális 3D U-Net nehezen verhető.
102. RAR-U-Net: residual encoder, attention decoder — https://arxiv.org/abs/2009.12873
103. nnU-Net Revisited: 3D segmentation validation — https://arxiv.org/abs/2404.09556 — a CNN-alapú U-Netek (MedNeXt, nnU-Net) a transformereket is verik; a nyereség inkább adatból és tanításból jön. **[alkalmazva: a törzs CNN marad, az adatút és a bemenet javul]**
104. Swin-Unet — https://arxiv.org/abs/2105.05537
105. Revisiting MAE pre-training for 3D medical image segmentation — https://arxiv.org/abs/2410.23132 — önfelügyelt előtanítás. **[ötlet: a ~100 ezer egyrészecskés záporon]**
106. Automatic segmentation of liver structures: nnU-Net vs Swin UNETR — https://www.nature.com/articles/s41598-025-07084-5
107. Encoder-Decoder with 3D Squeeze-and-Excitation and Deep Supervision — https://www.researchgate.net/publication/339243520 — SE és mély felügyelet. **[megvan: SE3D, aux fej]**
108. LATUP-Net: lightweight 3D attention U-Net with parallel convolutions — https://arxiv.org/abs/2404.05911
109. DADU: Dual Attention-based Deep Supervised UNet — https://arxiv.org/abs/2504.13415
110. w-Net: dual supervised, multi-dimensional attention — https://arxiv.org/abs/2012.03674
111. ISLA: U-Net with deep supervision and attention — https://arxiv.org/abs/2601.08732
112. A ConvNet for the 2020s (ConvNeXt) — https://arxiv.org/abs/2201.03545 — nagy kernelű depthwise konvolúció, inverted bottleneck. **[megvan részben: FactorizedCalorimeter3D 7×7 depthwise]**
113. InceptionNeXt — https://arxiv.org/abs/2303.16900
114. General E(2)-Equivariant Steerable CNNs — https://arxiv.org/abs/1911.08251 — pontos szimmetria a rácson. **[alkalmazva: koordináta-rendszerhez illesztett D4 / tükör-augmentáció és TTA]**
115. 3D Steerable CNNs — https://arxiv.org/abs/1807.02547
116. PDO-s3DCNNs: PDE-operator based steerable 3D CNNs — https://arxiv.org/abs/2208.03720
117. SO(3)-steerable convolutions for pose-robust 3D segmentation — https://arxiv.org/abs/2303.00351
118. SO(3)-Equivariant NNs on spheres — https://arxiv.org/abs/2503.09456
119. Learning Steerable Filters for Rotation Equivariant CNNs — https://openaccess.thecvf.com/content_cvpr_2018/papers/Weiler_Learning_Steerable_Filters_CVPR_2018_paper.pdf
120. FiLM: Visual Reasoning with a General Conditioning Layer — https://arxiv.org/abs/1709.07871 — csatornánkénti modulálás kontextussal. **[megvan: szögmodell]**

## 4. Tanítás, veszteség, bizonytalanság

121. Interrupted and cascaded permutation invariant training — https://arxiv.org/abs/1910.12706 — a PIT-hozzárendelés rögzítése stabilizál. **[megvan: orientációs cache margóval]**
122. Soft-minimum Permutation Invariant Training — https://arxiv.org/abs/2111.08635
123. Stabilizing Label Assignment for Speech Separation by Self-supervised Pre-training — https://arxiv.org/abs/2010.15366
124. On permutation invariant training for speech source separation — https://arxiv.org/abs/2102.04945
125. Probabilistic Permutation Invariant Training — https://www.researchgate.net/publication/335829332
126. Exponential Moving Average of Weights in Deep Learning — https://arxiv.org/abs/2411.18704 — az EMA jobban általánosít és kevesebb LR-csökkentést igényel. **[megvan]**
127. Averaging Weights Leads to Wider Optima (SWA) — https://arxiv.org/abs/1803.05407
128. Exponential weight averaging as damped harmonic motion — https://arxiv.org/abs/2310.13854
129. Experts Weights Averaging for ViTs — https://arxiv.org/abs/2308.06093
130. On Efficient Training of Large-Scale DL Models: A Literature Review — https://arxiv.org/abs/2304.03589 — a hatékony adatút a fő gyorsító. **[alkalmazva: GPU-rezidens adat]**
131. Super-Convergence: One-cycle LR — https://arxiv.org/abs/1708.07120 — rövid (8 epochos) tanításhoz ideális. **[megvan: OneCycle]**
132. ReZero is All You Need — https://arxiv.org/abs/2003.04887 — nullára inicializált reziduális ágak. **[alkalmazva: a hit-kódoló kimenete nulláról indul]**
133. Aleatoric uncertainty estimation with test-time augmentation — https://arxiv.org/abs/1807.07356 — a TTA javít és bizonytalanságot is ad. **[megvan]**
134. A Survey of Uncertainty in Deep Neural Networks — https://arxiv.org/abs/2107.03342
135. Faithful Heteroscedastic Regression with Neural Networks — https://arxiv.org/abs/2212.09184 — eseményenkénti bizonytalanság. **[ötlet: σ(p) az energiára]**
136. On the Pitfalls of Heteroscedastic Uncertainty Estimation (β-NLL) — https://arxiv.org/abs/2203.09168
137. Dice Semimetric Losses: Optimizing Dice with Soft Labels — https://arxiv.org/abs/2303.16296 — a soft label mellett a Dice torzít. **[marad a súlyozott L1/Huber]**
138. Incorporating Boundary Uncertainty into loss functions — https://arxiv.org/abs/2111.00533
139. Towards contrast-agnostic soft segmentation of the spinal cord — https://arxiv.org/abs/2310.15402 — a regressziós soft szegmentáció kalibráltabb. **[megvan: frakció-regresszió]**
140. Marginal Thresholding in Noisy Image Segmentation — https://arxiv.org/abs/2304.04116

## 5. Magyarázhatóság és lepárlás

141. Shap-CAM: Visual Explanations based on Shapley Value — https://arxiv.org/abs/2208.03608 — **[megvan]**
142. CAMs as Shapley Value-based Explainers — https://arxiv.org/abs/2501.06261 — a Grad-CAM a Shapley-játék elsőrendű közelítése.
143. Shapley value-based class activation mapping — https://link.springer.com/article/10.1007/s00371-025-03803-1
144. Discovering Symbolic Models from Deep Learning with Inductive Biases — https://arxiv.org/abs/2006.11287 — PySR-lepárlás; a képletek jobban általánosítanak. **[megvan: PySR, fizikai egységekben]**
145. End-to-end symbolic regression with transformers — https://arxiv.org/abs/2204.10532
146. Optimizing for Interpretability in DNNs with Tree Regularization — https://arxiv.org/abs/1908.05254 — a surrogate-fa hűsége a mérőszám; a tökéletes hűség nem cél. **[megvan: R²-hűség]**
147. Regional Tree Regularization — https://arxiv.org/abs/1908.04494
148. Leveraging Model-based Trees as Interpretable Surrogate Models — https://arxiv.org/abs/2310.03112 — a levelekben lineáris modell jobb hűséget ad. **[ötlet]**
149. Interpretable surrogate models to approximate CNN predictions — https://iopscience.iop.org/article/10.1088/2632-2153/ad0798
150. Distilling particle knowledge for fast reconstruction (DistillNet) — https://arxiv.org/abs/2311.12551 — KD a HEP-ben; a diák modellekre most nincs szükség.
151. Knowledge Distillation as Semiparametric Inference — https://arxiv.org/abs/2104.09732

## 6. Rácsfelbontás, szélesség, ritka adat, magyarázat-költség (32³)

152. Optimising longitudinal and lateral calorimeter granularity for software compensation in hadronic showers using DNNs — https://arxiv.org/abs/2101.08150 — a software compensationhöz ≤ 0,5 λ_I hosszanti és ≤ 1,3 λ_I oldalirányú szegmens kell. A 32³-as abszolút voxel oldalirányban ~250 mm, ez acélban ~1,5 λ_I. **[alkalmazva: 32³]**
153. On the Use of Neural Networks for Energy Reconstruction in High-granularity Calorimeters — https://arxiv.org/abs/2107.10207 — finom 3D szegmentáláson a CNN pionokra és jetekre is lényegesen jobb felbontást ad a hagyományos módszereknél; a GNN az időinformációt is használja.
154. The Optimal use of Segmentation for Sampling Calorimeters — https://arxiv.org/abs/2310.04442 — a hosszanti szeletek számát 1-ről 64-re növelve ~50 %-kal javul a felbontás, főleg 30 GeV alatt (ez a mi 0–20 GeV-es tartományunk); pontfelhőn a GNN 10 %-kal jobb a DeepSetsnél. **[alkalmazva: 32³-on a z-voxel ~53 mm]**
155. Software Compensation for Highly Granular Calorimeters using Machine Learning — https://arxiv.org/abs/2403.04632 — CALICE AHCAL: a háló magától megtanulja a mélységfüggő súlyozást, a neutron-időskálához illő időküszöböket és a szivárgás korrekcióját. **[megvan: relatív idő a hit-kódolóban]**
156. Understanding Energy Dependent Hadronic Calorimeter Response from a Machine Learning Perspective — https://arxiv.org/abs/2606.10960 — kis energián az EM-frakció ingadozása miatt erősödik a nemlinearitás; az ML a 3D topológiából részben visszanyeri. **[magyarázat: a lepárolt p ≈ a·√E_sum alak]**
157. Exploring the structure of hadronic showers and the hadronic energy reconstruction with highly granular calorimeters — https://arxiv.org/abs/2209.09611 — a zápor szerkezete (kezdőpont, MIP-szakasz) és az energiarekonstrukció kapcsolata. **[ötlet: a trans origó a zápor valódi kezdőpontjából]**
158. Exploring the limits of high-energy proton-pion separation in granular calorimeters — https://arxiv.org/abs/2608.19064 — a finomabb szegmentálás és az idő javítja a topológiai megkülönböztetést.
159. Revisiting model scaling with a U-net benchmark for 3D medical image segmentation — https://pmc.ncbi.nlm.nih.gov/articles/PMC12354671/ — a W64 szélesség a W32-höz képest csak marginálisan jobb; a szakaszonkénti mélység növelése viszont következetesen javít, a további felbontási szintek pedig finom rácson érnek a legtöbbet. **[alkalmazva: szerény szélesítés, a fő lépés a felbontás]**
160. Redefining the Down-Sampling Scheme of U-Net (Stair Pooling) — https://arxiv.org/abs/2602.19412 — a szelídebb mintavétel-csökkentés megőrzi a finom szerkezetet (átlagosan +3,8 % Dice). **[ötlet]**
161. Efficient KernelSHAP Explanations for Patch-based 3D Medical Image Segmentation — https://arxiv.org/abs/2604.11775 — szupervoxel-játékosokkal és a változatlan régiók gyorsítótárazásával lesz kezelhető a 3D Shapley-számítás. **[alkalmazva: 4×4×4-es blokkjátékosok az energia-Shap-CAM-ben]**
162. Shapley Value Approximation Based on k-Additive Games — https://arxiv.org/abs/2502.04763 — olcsóbb Shapley-közelítés alacsony rendű kölcsönhatásokkal. **[ötlet]**
163. ConDor: Self-Supervised Canonicalization of 3D Pose for Partial Shapes — https://ivl.cs.brown.edu/ConDor/ — a kanonikus keretet az adatból tanulja, nem a valódi címkékből. **[ötlet: eseményszintű keret a szegmentációhoz, lásd lent]**
164. CaloClouds3: Ultra-Fast Geometry-Independent Highly-Granular Calorimeter Simulation — https://arxiv.org/abs/2511.01460 — ritka kaloriméter-adatra a pontfelhő a hatékony ábrázolás. **[alkalmazva részben: CSR-sorok, sűrű rács csak batchenként]**

## 7. Skálázás, receptív mező, torzítás, idő, klaszterezés

### Ritka 3D konvolúció, pontfelhő-transzformerek

165. 3D Semantic Segmentation with Submanifold Sparse Convolutional Networks — https://arxiv.org/abs/1711.10275 — csak a foglalt helyeken számol; 1–3 %-os kitöltésnél (32³-on ilyen a mi rácsunk) sokszor olcsóbb a sűrű konvolúciónál. **[ötlet]**
166. Submanifold Sparse CNNs for 3D Segmentation of Kidneys and Kidney Tumours in CT — https://arxiv.org/abs/2511.04334 — a ritka U-Net 33–60 %-kal gyorsabb, és 2–4× kevesebb VRAM-ot használ.
167. TorchSparse: Efficient Point Cloud Inference Engine — https://arxiv.org/abs/2204.10319 — 1,5–1,6× gyorsabb a MinkowskiEngine-nél és a SpConv-nál. **[elvetve most: új külső függőség; 32³-on a sűrű H200-as futás még elfér]**
168. Point Transformer V3 — https://arxiv.org/abs/2312.10035 — térkitöltő görbés sorbarendezés, lineáris költségű figyelem. **[ötlet]**
169. OctFormer: Octree-based Transformers for 3D Point Clouds — https://arxiv.org/abs/2305.03045 — oktális fa szerinti ablakok; 17× gyorsabb, mint a PTv2 vagy a Stratified Transformer.
170. Efficient Point Cloud Processing with High-Dimensional Positional Encoding and Non-Local MLPs — https://arxiv.org/abs/2603.04099 — a pozíciókódolás többet számít, mint maga az operátor. **[ötlet: Fourier-kódolt koordináta-csatornák]**

### Receptív mező, kernelméret, figyelem

171. Understanding the Effective Receptive Field in Deep CNNs — https://arxiv.org/abs/1701.04128 — az effektív receptív mező Gauss-alakú, csak a mélység négyzetgyökével nő, és kisebb az elméletinél. 32³-on a zápor ugyanakkora fizikai kiterjedése kétszer annyi voxel. **[kulcs: receptív mező]**
172. Multi-Scale Context Aggregation by Dilated Convolutions — https://arxiv.org/abs/1511.07122 — a dilatált konvolúció felbontásvesztés nélkül növeli a kontextust. **[megvan: MultiScaleDilated3D; bővíthető]**
173. Scaling Up Your Kernels to 31x31 (RepLKNet) — https://arxiv.org/abs/2203.06717 — nagy depthwise kernelekkel olcsón nő a receptív mező. **[ötlet]**
174. 3D UX-Net: Large Kernel Volumetric ConvNet — https://arxiv.org/abs/2209.15076 — 7³-os volumetrikus depthwise kernelek Swin-szerű receptív mezővel; felülmúlja a SwinUNETR-t. **[ötlet: nagy kernel a 32³-as szinten]**
175. Attention U-Net: Learning Where to Look — https://arxiv.org/abs/1804.03999 — a figyelmi kapuk elnyomják az információt nem hordozó régiókat. **[megvan: GatedSkip3D]**
176. Recalibrating 3D ConvNets with Project & Excite — https://arxiv.org/abs/2002.10994 — tengelyenkénti vetítéses SE 3D-ben, kevés paraméterrel. **[ötlet: kaloriméter-rétegek szerinti kalibráció]**
177. CBAM: Convolutional Block Attention Module — https://arxiv.org/abs/1807.06521 — csatorna- és térbeli figyelem; a max-pooling kiegészíti az SE átlagát. **[megvan részben: SpatialAttention3D + SE3D]**

### Skálázás: szélesség, mélység, felbontás

178. EfficientNet: Rethinking Model Scaling for CNNs — https://arxiv.org/abs/1905.11946 — a mélységet, a szélességet és a felbontást együtt érdemes skálázni; nagyobb felbontáshoz mélyebb háló kell. **[alkalmazva részben: felbontás és szélesség; a mélység ötlet]**
179. Analysis of Dimensional Influence of CNNs — https://arxiv.org/abs/2011.04057 — a szélesség, a mélység és a felbontás hatása nem független egymástól.
180. Greedy Network Enlarging — https://arxiv.org/abs/2108.00177 — szakaszonként célzottan érdemes bővíteni, nem egyenletesen. **[alkalmazva: a szegmentáció a belső, fél és negyed felbontású szinten szélesebb (80/160), a teljes felbontású szint 32 csatornás]**
181. MedNeXt: Transformer-driven Scaling of ConvNets for Medical Image Segmentation — https://arxiv.org/abs/2303.09975 — ConvNeXt 3D-ben; együtt skálázza a mélységet, a szélességet és a kernelméretet. **[ötlet]**
182. MedNeXt-v2 — https://arxiv.org/abs/2512.17774 — a skálázás az adatmennyiséggel együtt éri meg.
183. UNETR++ — https://arxiv.org/abs/2212.04497 — páros térbeli és csatorna-figyelem, kevesebb paraméterrel. **[ötlet]**
184. SwinUNETR-V2 — https://link.springer.com/chapter/10.1007/978-3-031-43901-8_40 — a szakaszonkénti konvolúció erősíti a Swin-törzset.
185. Swin UNETR — https://arxiv.org/abs/2201.01266 — hibrid CNN–transformer U-Net.
186. Benchmarking CNN-based vs Transformer-based Models (RATIC) — https://arxiv.org/abs/2603.18616 — a CNN-ek versenyképesek maradnak. **[megerősítés: CNN-törzs]**
187. No More Sliding Window: Differentiable Top-k Patch Sampling — https://arxiv.org/abs/2501.10814 — a számítást az informatív régiókra kell koncentrálni. **[ötlet: csak a foglalt tartomány]**
188. Is the medical image segmentation problem solved? A survey — https://arxiv.org/abs/2508.20139 — a nyereség ma inkább az adatból, az augmentációból és a tanításból jön.

### Hiperparaméterek, rövid tanítás, optimalizáló

189. Tensor Programs V (µP) — https://arxiv.org/abs/2203.03466 — standard parametrizálásban Adam mellett az optimális LR a szélességgel csökken. **[mérlegelve: 1,25×-ös szélesítésnél elhanyagolható]**
190. Arithmetic-Mean µP for CNNs and ResNets — https://arxiv.org/abs/2510.04327 — µP-szabályok konvolúciós hálókra.
191. u-µP: The Unit-Scaled Maximal Update Parametrization — https://arxiv.org/abs/2407.17465
192. Completed Hyperparameter Transfer across Modules, Width, Depth, Batch & Duration — https://arxiv.org/abs/2512.22382 — a tanítás hossza is része a transzfernek.
193. Hyperparameter Transfer in Graph Neural Networks — https://arxiv.org/abs/2607.05017
194. Budgeted Training — https://arxiv.org/abs/1905.04753 — rövid tanításnál a nullára lecsengő lineáris ütemezés robusztus. **[megvan: OneCycle]**
195. REX: Revisiting Budgeted Training with an Improved Schedule — https://arxiv.org/abs/2107.04197 — kevés epochnál nem csökkenti túl korán az LR-t. **[ötlet]**
196. Optimal Linear Decay Learning Rate Schedules — https://arxiv.org/abs/2310.07831
197. Stepsize anything: unified LR schedule for budgeted-iteration training — https://arxiv.org/abs/2505.24452
198. BrachistoneLR — https://arxiv.org/abs/2609.08069 — ütemezések kontrollált összevetése.
199. Comparing Normalization Methods for Limited Batch Size Segmentation — https://arxiv.org/abs/2011.11559 — kis batchnél 3D res-U-Netben az InstanceNorm és a GroupNorm jobb a BatchNormnál. **[megvan: GroupNorm]**
200. An Empirical Analysis of the Shift and Scale Parameters in BatchNorm — https://arxiv.org/abs/2303.12818
201. Robust Semantic Segmentation of Brain Tumor Regions from 3D MRIs — https://arxiv.org/abs/2001.02040 — 16-os batchnél GN ≈ IN > BN.
202. Model soups — https://arxiv.org/abs/2203.05482 — súlyátlagolás extra futásidő nélkül. **[megvan: EMA]**
203. Sharpness-Aware Minimization — https://arxiv.org/abs/2010.01412 — szélesebb minimumok, de kétszeres költség. **[elvetve: 8 epochos keret]**
204. ASAM — https://arxiv.org/abs/2102.11600
205. SAM with Adaptive Regularization — https://arxiv.org/abs/2412.16854
206. X-SAM — https://arxiv.org/abs/2601.10251
207. Decoupled Weight Decay Regularization (AdamW) — https://arxiv.org/abs/1711.05101 — a súlycsökkentés leválasztva Adamről. **[megvan]**
208. Correction of Decoupled Weight Decay — https://arxiv.org/abs/2512.08217 — a súlycsökkentés és az LR-ütemezés kölcsönhatása.
209. Mixed Precision Training — https://arxiv.org/abs/1710.03740 — fp16/bf16 számítás fp32 mesterpéldánnyal. **[megvan: AMP; bf16 a Shap-CAM-ben is]**

### Többfeladatos tanulás, bizonytalanság

210. Multi-Task Learning Using Uncertainty to Weigh Losses — https://arxiv.org/abs/1705.07115 — a veszteségtagok súlyai tanulhatók. **[ötlet: a szegmentáció 8 veszteségtagja]**
211. Analytical Uncertainty-Based Loss Weighting in Multi-Task Learning — https://arxiv.org/abs/2408.07985
212. A Brief Review of Deep Multi-task Learning — https://arxiv.org/abs/2007.01126
213. Pitfalls of In-Domain Uncertainty Estimation and Ensembling — https://arxiv.org/abs/2002.06470 — a TTA erős alapvonal. **[megvan]**
214. Test Time Augmentation and Uncertainty Calibration — https://arxiv.org/abs/2304.05104
215. Test-time augmentation improves efficiency in conformal prediction — https://arxiv.org/abs/2505.22764
216. Mixture Density Networks for Neutrino Reconstruction at Hadron Colliders — https://arxiv.org/abs/2609.22979 — eseményenkénti eloszlás pontbecslés helyett. **[ötlet]**
217. Deep Learning Framework for Neutrino Reconstruction in ANTARES — https://arxiv.org/abs/2511.16614
218. Know What You Don't Flow — https://arxiv.org/abs/2608.21509
219. Energy Score-Guided Neural Gaussian Mixture Model — https://arxiv.org/abs/2603.27672
220. Learning Uncertainties the Frequentist Way: Calibration and Correlation in HEP — https://arxiv.org/abs/2205.03413 — frekventista, prior-független kalibráció és bizonytalanság. **[ötlet: a torzítás elleni energiakimenet]**

### Torzítás, prior-függés, kiegyensúlyozatlan regresszió

A kulcscikk, a *Bias and Priors in ML Calibrations for HEP* (arXiv:2205.05084), már a 64.
tételben szerepel. Eszerint az MSE- és a Huber-regresszió a tanítóhalmaz priorját tanulja
meg, ezért a tartomány szélein és a ritka régiókban torzít.

221. Uncovering Hidden Systematics in Neural Network Models for HEP — https://arxiv.org/abs/2605.07470
222. Delving into Deep Imbalanced Regression — https://arxiv.org/abs/2102.09554 — címke- és jellemzőeloszlás-simítás (LDS/FDS) súlyozással. **[ötlet]**
223. Balanced MSE for Imbalanced Visual Regression — https://arxiv.org/abs/2203.16427 — zárt alakú veszteség egyenletes célpriorhoz. **[ötlet]**
224. Local distribution-based adaptive oversampling for imbalanced regression — https://arxiv.org/abs/2504.14316

### Hadronenergia: kalibráció, szivárgás, idő

225. Sending GNNs back to the test bench — https://arxiv.org/abs/2402.17386
226. Precision calibration of calorimeter signals in ATLAS using an uncertainty-aware NN — https://arxiv.org/abs/2412.04370 — BNN/DNN akár 40 %-kal jobb felbontással, klaszterenkénti bizonytalansággal. **[ötlet: σ(p) kimenet]**
227. Energy Reconstruction of Non-fiducial Events in DAMPE with CNNs — https://arxiv.org/abs/2503.10521 — a CNN a széleken kiszivárgó energiát is visszanyeri.
228. Deep Learning for Pion Identification and Energy Calibration with ATLAS — https://osti.gov/servlets/purl/1661053 — a képként kezelt rétegek felülmúlják a lokális hadronkalibrációt.
229. Improving topological cluster reconstruction using calorimeter cell timing in ATLAS — https://link.springer.com/article/10.1140/epjc/s10052-024-12657-1
230. Calibrating for the Future: Enhancing Calorimeter Longevity with Deep Learning — https://arxiv.org/abs/2411.03891
231. Energy Correction in Reduced SiD Electromagnetic Calorimeter — https://arxiv.org/abs/2002.05871
232. Effect of Hadron Shower Leakage on the TILE Calorimeter — https://arxiv.org/abs/hep-ex/9903051 — 9 % szivárgás 31 %-kal rontja a felbontást.
233. Energy calibration and resolution of the CMS ECAL — https://arxiv.org/abs/1306.2016 — a szemiparametrikus BDT objektumonként teljes eloszlást ad. **[ötlet]**
234. Electron and photon energy calibration with ATLAS — https://arxiv.org/abs/1812.03848
235. Improved energy reconstruction in NOvA with regression CNNs — https://www.researchgate.net/publication/330604759
236. CNNs for energy and vertex reconstruction in DUNE — https://www.semanticscholar.org/paper/a089e2619c600967ea4dab21c34a7b3cd24ff727
237. A CNN based Cascade Reconstruction for IceCube — https://arxiv.org/abs/2101.11589 — hatszögletes kernelek; eseményenkénti bizonytalanság, 100–1000× gyorsabb.
238. CNNs for Shower Energy Prediction in LArTPCs — https://arxiv.org/abs/2110.10766
239. Clustering of EM Showers with GNNs in LArTPCs (GrapPA) — https://arxiv.org/abs/2007.01335 — 99,4 %-os tisztaság, (4,1 + 1,4/√E) %-os energia-bizonytalanság.
240. Time-assisted energy reconstruction in a highly-granular hadronic calorimeter — https://arxiv.org/abs/2203.01317 — az idő mint a software compensation újabb dimenziója. **[megvan az energiamodellben; ötlet a szögmodellhez]**
241. The T-SDHCAL Hadronic Calorimeter for a Future Higgs factory — https://arxiv.org/abs/2502.03555
242. Design of a SiPM-on-Tile ZDC for the EIC and its Performance with GNNs — https://arxiv.org/abs/2406.12877 — GNN-es hadronenergia-rekonstrukció nagy granularitású hadronkaloriméterben.
243. Calorimetry for the ePIC Experiment — https://arxiv.org/abs/2408.11075 — az EIC kaloriméterei és az energiafelbontási követelmények.
244. Report of the Topical Group on Calorimetry (Snowmass) — https://arxiv.org/abs/2208.12861

### Klaszterezés és particle flow

245. The Pandora Particle Flow Algorithm — https://arxiv.org/abs/1308.4537
246. CLUE: A Fast Parallel Clustering Algorithm for High Granularity Calorimeters — https://arxiv.org/abs/2001.09761 — sűrűségalapú, GPU-barát. **[ötlet: klasszikus szegmentációs alapvonal]**
247. HGPflow: Extending Hypergraph Particle Flow — https://arxiv.org/abs/2410.23236 — a hiperélek a részecskék, az illeszkedés az energiafrakció; a mi cellánkénti A-frakciónk közvetlen megfelelője.
248. The k4Clue package — https://www.sciencedirect.com/science/article/pii/S0168900224000263
249. Detector-aware target definitions for full-event particle reconstruction — https://arxiv.org/abs/2606.30485 — a célérték definíciója a detektor által látható részecskékhez igazodjon. **[megerősítés: látható energiára tanított frakció]**
250. Fine-tuning machine-learned particle-flow reconstruction for new detector geometries — https://arxiv.org/abs/2503.00131 — előtanított MLPF finomhangolása új geometriára.
251. Machine-learned particle flow as a foundation model for collider physics — https://arxiv.org/abs/2606.14373
252. Towards a Computer Vision Particle Flow — https://arxiv.org/abs/2003.08863 — képalapú hálók a particle flow energiamegosztására kaloriméter-képeken.

### Irány és szög

253. Deep learning shower axis reconstruction in a 3D imaging calorimeter (AMS-02 ECAL) — https://www.sciencedirect.com/science/article/abs/pii/S0168900224004972 — ResNet rekonstruálja a dőlésszöget és a becsapódási pontot. **[megerősítés]**
254. A deep learning method for trajectory reconstruction of cosmic rays with DAMPE — https://arxiv.org/abs/2206.04532
255. Three-dimensional fitting reconstruction for high-granularity calorimeters — https://link.springer.com/article/10.1007/s41605-025-00581-1 — klasszikus 3D illesztés alapvonalnak.
256. Photon Reconstruction in the Belle II Calorimeter Using GNNs — https://arxiv.org/abs/2306.04179
257. Real-time GNNs on FPGAs for the Belle II ECL — https://arxiv.org/abs/2602.15118
258. Equivariant Point Network for 3D Point Cloud Analysis — https://arxiv.org/abs/2103.14147
259. E2PN: Efficient SE(3)-Equivariant Point Network — https://arxiv.org/abs/2206.05398
260. Moving Frame Net: SE(3)-Equivariant Network for Volumes — https://arxiv.org/abs/2211.03420 — tanult lokális keret. **[ötlet: a valódi szöget nem igénylő lokális keret]**

### Ábrázolás: voxel, pontfelhő, patch

261. CaloChallenge 2022 — https://arxiv.org/abs/2410.21611 — négy, egyre finomabb voxelezésű adathalmaz és a metrikák.
262. CaloPointFlow II — https://arxiv.org/abs/2403.15782
263. AllShowers: One model for all calorimeter showers — https://arxiv.org/abs/2601.11716
264. A universal vision transformer for fast calorimeter simulations — https://arxiv.org/abs/2601.05289
265. Vision Calorimeter for Anti-neutron Reconstruction — https://arxiv.org/abs/2408.10599 — detektor-stílusú regresszió; a pozícióhiba 46 %-kal kisebb.
266. An Image is Worth More Than 16x16 Patches — https://arxiv.org/abs/2406.09415 — pixelenkénti tokenekkel is működik a transformer.
267. Particle Multi-Axis Transformer for Jet Tagging — https://arxiv.org/abs/2406.06638 — tengelyenkénti figyelem. **[megvan: axiális figyelem]**
268. HEPML Living Review — https://iml-wg.github.io/HEPML-LivingReview/ — folyamatosan frissülő HEP-ML irodalomjegyzék.

## 8. Lekérdezés-alapú fejek, normalizálás, idő és irány

### Lekérdezés-alapú maszkfejek, objektumközpontú tanulás, halmaz-predikció

269. Masked-attention Mask Transformer for Universal Image Segmentation (Mask2Former) — https://arxiv.org/abs/2112.01527 — N lekérdezés és egy pixelenkénti beágyazás skalárszorzata adja a maszkokat; a maszkolt figyelem gyorsabban konvergál. **[alkalmazva: részecske-lekérdezéses fej a szegmentációban]**
270. Per-Pixel Classification is Not All You Need for Semantic Segmentation (MaskFormer) — https://arxiv.org/abs/2107.06278 — a maszk-osztályozás a pixelenkénti osztályozás helyett globálisan konzisztens szegmentációt ad. **[alkalmazva]**
271. Object-Centric Learning with Slot Attention — https://arxiv.org/abs/2006.15055 — cserélhető slotok versengő figyelemmel kötnek egy-egy objektumhoz; két zápor két slot. **[alkalmazva: két, felcserélhető részecske-lekérdezés]**
272. End-to-End Object Detection with Transformers (DETR) — https://arxiv.org/abs/2005.12872 — halmaz-predikció tanult lekérdezésekkel, permutáció-invariáns párosítással. **[megvan: a PIT-orientáció a párosítás]**
273. Rethinking Transformer-based Set Prediction for Object Detection — https://arxiv.org/abs/2011.10881 — a keresztfigyelmes dekóder lassú konvergenciáját a kódoló oldali jó jellemzők gyorsítják.
274. Mask3D: Mask Transformer for 3D Semantic Instance Segmentation — https://arxiv.org/abs/2210.03105 — 3D példánylekérdezések többléptékű jellemzőkre figyelve; +6–12 mAP. **[alkalmazva: a lekérdezések két belső felbontási szintre figyelnek]**
275. OneFormer3D: One Transformer for Unified Point Cloud Segmentation — https://arxiv.org/abs/2311.14405 — szemantikus és példánylekérdezések egy dekóderben.
276. Superpoint Transformer for 3D Scene Instance Segmentation (SPFormer) — https://arxiv.org/abs/2211.15766 — egyszerű, gyors, kis memóriájú lekérdezéses 3D példányszegmentáció.
277. CompetitorFormer: Competitor Transformer for 3D Instance Segmentation — https://arxiv.org/abs/2411.14179 — a lekérdezések közti verseny javítja a szétválasztást.
278. Explicitly Disentangled Representations in Object-Centric Learning — https://arxiv.org/abs/2401.10148
279. ContextFusion and Bootstrap for Slot Attention-Based Object-Centric Learning — https://arxiv.org/abs/2509.02032
280. Perceiver IO: A General Architecture for Structured Inputs & Outputs — https://arxiv.org/abs/2107.14795 — olvasás–feldolgozás–írás kis látens tömbön keresztül; a nagy bemenet a látenseken át kommunikál.
281. Set Transformer: Attention-based Permutation-Invariant Neural Networks — https://arxiv.org/abs/1810.00825 — indukáló pontokon át futó halmaz-figyelem.
282. Semantic Segmentation using Vision Transformers: A survey — https://arxiv.org/abs/2305.03273

### Halmaz- és lekérdezés-modellek a HEP-ben

283. Reconstructing particles in jets using set transformer and hypergraph prediction networks — https://arxiv.org/abs/2212.01328 — object condensation, slot attentionös halmaztranszformer (TSPN-SA) és HGPflow összevetése; a részecske-slotok működnek kaloriméter-klaszterekre. **[megerősítés]**
284. Transformers for Charged Particle Track Reconstruction in High Energy Physics — https://arxiv.org/abs/2411.07149 — MaskFormer-fej: a lekérdezések hiteket rendelnek a pályákhoz; 97 % hatásfok, 0,6 % hamis. **[megerősítés: maszkfej hit-hozzárendelésre]**
285. TrackFormers Part 2: Enhanced Transformer-Based Models for Track Reconstruction — https://arxiv.org/abs/2509.26411
286. Trackformers: in search of transformer-based particle tracking for the HL-LHC era — https://link.springer.com/article/10.1140/epjc/s10052-025-14156-3
287. HEPTv2: End-to-End Efficient Point Transformer for Charged Particle Reconstruction — https://arxiv.org/abs/2606.20437
288. GLOW: A Unified Particle Flow Transformer — https://ml4physicalsciences.github.io/2025/files/NeurIPS_ML4PS_2025_65.pdf
289. Reconstruction of boosted and resolved multi-Higgs-boson events with symmetry-preserving attention networks — https://arxiv.org/abs/2412.03819 — permutációs szimmetriát megőrző figyelem.
290. Set-Conditional Set Generation for Particle Physics — https://arxiv.org/abs/2211.06406
291. Energy Flow Networks: Deep Sets for Particle Jets — https://arxiv.org/abs/1810.05165 — energiával súlyozott összegzés IRC-biztos halmazmodellhez. **[megvan: E-súlyozott pooling]**
292. Spatially Aware Linear Transformer (SAL-T) for Particle Jet Tagging — https://arxiv.org/abs/2510.23641
293. Transformer networks for constituent-based b-jet calibration with ATLAS — https://atlas.web.cern.ch/Atlas/GROUPS/PHYSICS/PUBNOTES/ATL-PHYS-PUB-2024-015/ — transzformeres energia-kalibráció összetevőkből.
294. Transforming jet flavour tagging at ATLAS (GN2) — https://www.nature.com/articles/s41467-025-65059-6
295. Machine Learning in HEP: A review of heavy-flavor jet tagging at the LHC — https://arxiv.org/abs/2404.01071
296. Machine learning in online and offline reconstruction and identification with CMS — https://arxiv.org/abs/2602.08010
297. CaloGraph: Graph-based diffusion model for fast shower generation — https://arxiv.org/abs/2402.11575

### Forrásszétválasztás: az arány-maszk analógiája

298. Deep clustering: Discriminative embeddings for segmentation and separation — https://arxiv.org/abs/1508.04306 — idő-frekvencia cellánkénti beágyazások, amelyek a forrás szerint csoportosulnak — a mi voxelenkénti A/B frakciónk pontos analógja. **[alkalmazva: voxel-beágyazás és lekérdezés skalárszorzata]**
299. Conv-TasNet: Surpassing Ideal Time-Frequency Magnitude Masking for Speech Separation — https://arxiv.org/abs/1809.07454 — tanult arány-maszkok PIT-tal; a maszkot a kontextus (dilatált konvolúció) teszi határozottá.
300. Attention is All You Need in Speech Separation (SepFormer) — https://arxiv.org/abs/2010.13154 — rövid és hosszú távú figyelem együtt; a hosszú távú a fontosabb a források szétválasztásához.
301. Supervised Speech Separation Based on Deep Learning: An Overview — https://arxiv.org/abs/1708.07524 — az arány-maszk (IRM) regressziója és a permutációs probléma áttekintése.
302. Exploring Self-Attention Mechanisms for Speech Separation — https://arxiv.org/abs/2202.02884
303. Sequence to Multi-Sequence Learning via Conditional Chain Mapping for Mixture Signals — https://arxiv.org/abs/2006.14150
304. LibriMix: An Open-Source Dataset for Generalizable Speech Separation — https://arxiv.org/abs/2005.11262
305. Separate Anything You Describe — https://arxiv.org/abs/2308.05037

### Normalizálás, EMA, optimalizálás, augmentáció

306. Rethinking "Batch" in BatchNorm — https://arxiv.org/abs/2105.07576 — a BatchNorm mozgóátlagos statisztikája pontatlan, ettől instabil a validáció, és súlyátlagoláskor (EMA) a statisztika nem illik a súlyokhoz. **[alkalmazva: az EMA-súlyok BatchNorm-statisztikájának újraszámolása]**
307. Group Normalization — https://arxiv.org/abs/1803.08494 — batchmérettől független normalizálás. **[mérve és elvetve: mintánként normalizál, így energia-regressziónál kiveszi az abszolút skálát]**
308. TaskNorm: Rethinking Batch Normalization for Meta-Learning — https://arxiv.org/abs/2003.03284
309. On the Variance of the Adaptive Learning Rate and Beyond (RAdam) — https://arxiv.org/abs/1908.03265 — az Adam korai instabilitása a második momentum varianciájából ered; a warmup ezt csillapítja.
310. On the Adequacy of Untuned Warmup for Adaptive Optimization — https://arxiv.org/abs/1910.04209 — egyszerű szabály: ~2/(1−β₂) lépés warmup. **[alkalmazva: alacsonyabb csúcs-LR a szögmodellnél]**
311. The Road Less Scheduled (Schedule-Free) — https://arxiv.org/abs/2405.15682 — ütemezés nélküli iteráció-átlagolás. **[elvetve: 8 epochra a OneCycle bevált]**
312. Symbolic Discovery of Optimization Algorithms (Lion) — https://arxiv.org/abs/2302.06675 — **[elvetve: nincs igazolt előnye rövid 3D-CNN tanításon]**
313. Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations — https://arxiv.org/abs/2405.18392 — a WSD-ütemezés (állandó, majd lecsengő LR) rövid tanításon is versenyképes.
314. C-Mixup: Improving Generalization in Regression — https://arxiv.org/abs/2210.05775 — címke-hasonlóság szerinti mixup regresszióhoz. **[elvetve: két zápor keverése fizikailag új eseményt adna]**
315. A Survey on Mixup Augmentations and Beyond — https://arxiv.org/abs/2409.05202

### Regressziós veszteségek és kalibráció

316. Effective Bayesian Heteroscedastic Regression with Deep Neural Networks — https://proceedings.neurips.cc/paper_files/paper/2023/hash/a901d5540789a086ee0881a82211b63d-Abstract-Conference.html — a Gauss-eloszlás természetes paraméterezése stabilabb heteroszkedasztikus tanítást ad. **[ötlet: σ(p)]**
317. Beyond Pinball Loss: Quantile Methods for Calibrated Uncertainty Quantification — https://arxiv.org/abs/2011.09588
318. Regularization Strategies for Quantile Regression — https://arxiv.org/abs/2102.05135
319. A Novel Smoothed Loss and Penalty Function for Noncrossing Composite Quantile Estimation — https://arxiv.org/abs/1909.12122
320. Tube Loss: A Novel Approach for Prediction Interval Estimation — https://arxiv.org/abs/2412.06853
321. QUTCC: Quantile Uncertainty Training and Conformal Calibration for Imaging Inverse Problems — https://arxiv.org/abs/2507.14760
322. Average Calibration Losses for Reliable Uncertainty in Medical Image Segmentation — https://arxiv.org/abs/2506.03942 — differenciálható kalibrációs veszteség. **[elvetve most: a metrikánk MAE, nem kalibráció]**
323. Average Calibration Error: A Differentiable Loss for Improved Reliability in Segmentation — https://arxiv.org/abs/2403.06759
324. Local Temperature Scaling for Probability Calibration — https://arxiv.org/abs/2008.05105
325. Calibrating the Dice loss to handle neural network overconfidence — https://arxiv.org/abs/2111.00528
326. Label fusion and training methods for reliable representation of inter-rater uncertainty — https://arxiv.org/abs/2202.07550 — a soft label-es regresszió enyhén alulmagabiztos. **[a mi bizonytalankodásunk rokona]**
327. Rethinking Post-Hoc Calibration in Semantic Segmentation — https://arxiv.org/abs/2607.01902
328. We Care Each Pixel: Calibrating on Medical Segmentation Model — https://arxiv.org/abs/2503.05107

### Figyelem, pozíciókódolás, transzformer-építőelemek

329. FlashAttention: Fast and Memory-Efficient Exact Attention — https://arxiv.org/abs/2205.14135 — **[megvan: scaled_dot_product_attention]**
330. Neighborhood Attention Transformer — https://arxiv.org/abs/2204.07143 — csúszóablakos, lineáris költségű figyelem.
331. Dilated Neighborhood Attention Transformer — https://arxiv.org/abs/2209.15001
332. Fourier Features Let Networks Learn High Frequency Functions — https://arxiv.org/abs/2006.10739 — a Fourier-kódolt koordináták legyőzik a spektrális torzítást.
333. An Intriguing Failing of CNNs and the CoordConv Solution — https://arxiv.org/abs/1807.03247 — a koordináta-csatornák sokat segítenek a helyhez kötött feladatokon. **[megvan: x, y, z csatornák]**
334. RoFormer: Enhanced Transformer with Rotary Position Embedding — https://arxiv.org/abs/2104.09864 — **[megvan: 3D RoPE az energiamodellben]**
335. Root Mean Square Layer Normalization — https://arxiv.org/abs/1910.07467 — **[megvan]**
336. GLU Variants Improve Transformer — https://arxiv.org/abs/2002.05202 — **[megvan: SwiGLU]**
337. Going deeper with Image Transformers (CaiT, LayerScale) — https://arxiv.org/abs/2103.17239 — **[megvan: LayerScale az energia-transzformerben; a lekérdezés-fej zéró kapuval indul]**
338. On Layer Normalization in the Transformer Architecture — https://arxiv.org/abs/2002.04745 — a Pre-LN warmup nélkül is stabil. **[alkalmazva: Pre-LN a lekérdezés-dekóderben]**
339. Deep Networks with Stochastic Depth — https://arxiv.org/abs/1603.09382 — **[megvan: DropPath]**
340. Depth-Wise Convolutions in Vision Transformers for Efficient Training on Small Datasets — https://arxiv.org/abs/2407.19394
341. Convolutional Neural Operators for robust and accurate learning of PDEs — https://arxiv.org/abs/2302.01178

### Iteratív finomítás, hatékonyság

342. SegRefiner: Model-Agnostic Segmentation Refinement with Discrete Diffusion — https://arxiv.org/abs/2312.12425 — **[elvetve: többszörös futásidő]**
343. CFR-ICL: Cascade-Forward Refinement with Iterative Click Loss — https://arxiv.org/abs/2303.05620
344. Meticulous Object Segmentation — https://arxiv.org/abs/2012.07181
345. Training Deep Nets with Sublinear Memory Cost — https://arxiv.org/abs/1604.06174 — gradiens-checkpointing: √n memória kétszeres előre-számítással. **[ötlet, ha a 32³ memóriája szűk]**
346. Performance Analysis and Optimization of 3D Generative Diffusion Models across GPU Architectures — https://arxiv.org/abs/2606.19365
347. Hardware-Aware Reformulation of Convolutions for Tensor Cores — https://arxiv.org/abs/2601.11608
348. Smaller, Faster, Cheaper: Architectural Designs for Efficient Machine Learning — https://arxiv.org/abs/2507.19795

### Idő és irány a kaloriméterben

349. Precision timing calorimetry with the CMS HGCAL — https://arxiv.org/abs/2005.13324 — a zápor tengelye menti időmérés ~20 ps-os felbontással.
350. T3B - An Experiment to measure the Time Structure of Hadronic Showers — https://arxiv.org/abs/1309.6143
351. The Time Structure of Hadronic Showers in highly granular Calorimeters with Tungsten and Steel Absorbers — https://arxiv.org/abs/1404.6454 — a korai (ns-os) komponens a zápor elején, a késői neutronos komponens diffúz. **[alkalmazva: időcsatorna a szögmodellben]**
352. The Time Structure of Hadronic Showers in Imaging Calorimeters with Scintillator and RPC Readout — https://arxiv.org/abs/1308.6395
353. The Time Structure of Hadronic Showers in Calorimeters with Scintillator and with Gas Readout — https://arxiv.org/abs/1406.0149
354. Measurements of the Time Structure of Hadronic Showers in a Scintillator-Tungsten HCAL — https://arxiv.org/abs/1109.3143
355. Photon reconstruction using the Hough transform in imaging calorimeters — https://arxiv.org/abs/2508.20728 — irány a zápor képéből; klasszikus alapvonal a szöghöz.
356. Physics-Constrained Generative Inference of Sub-Crystal EM Shower Structure — https://arxiv.org/abs/2608.00348
357. Cluster time measurement with CEPC calorimeter — https://arxiv.org/abs/2209.02932
358. Deep-Learning based Reconstruction of Xmax at the Pierre Auger Observatory — https://arxiv.org/abs/2101.02946 — a jelek időszerkezete (LSTM) a zápor geometriáját adja.
359. Using Deep Learning to Enhance Event Geometry Reconstruction for the Telescope Array Surface Detector — https://arxiv.org/abs/2005.07117 — az érkezési idők a beesési irány fő hordozói.
360. A deep learning-based reconstruction of cosmic ray-induced air showers (AixNet) — https://www.sciencedirect.com/science/article/pii/S0927650517302219
361. Application of deep learning methods to analysis of IACT data — https://www.sciencedirect.com/science/article/abs/pii/S0927650518301178
362. A hybrid approach to event reconstruction for atmospheric Cherenkov Telescopes — https://www.sciencedirect.com/science/article/pii/S0927650524000859
363. GraphNeT: Graph neural networks for neutrino telescope event reconstruction — https://arxiv.org/abs/2210.12194 — az irány a hitek idő–hely mintázatából.
364. Graph Neural Networks for Low-Energy Event Classification & Reconstruction in IceCube — https://arxiv.org/abs/2209.03042
365. Reconstruction of Neutrino Events in IceCube using Graph Neural Networks — https://arxiv.org/abs/2107.12187

### Kaloriméter-prototípusok és adathalmazok

366. Study of residual ANN for particle identification in the CEPC high-granularity calorimeter prototype — https://arxiv.org/abs/2310.09489
367. Development of the CEPC analog hadron calorimeter prototype — https://arxiv.org/abs/2511.10377
368. A novel perspective on crystal electromagnetic calorimeter design for the CEPC — https://arxiv.org/abs/2602.21489
369. Pion Energy Regression in High-Granularity Calorimeter Prototype (dataset) — https://zenodo.org/records/7864471 — nyilvános HGCAL-prototípus pion-adathalmaz a regresszió összevetéséhez.

## A döntések összefoglalója

### Alkalmazva

- **32³-as bemenet (152, 154):** a voxel abszolútban ~250 × 250 × 53 mm, transzlált és lokális
  keretben ~45 × 45 × 55 mm, ez nagyjából a cellaméret. A modellek a rácsméretet a
  checkpointban tárolják.
- **Szélesség (159, 180):**
  - szegmentáció: 32/80/160 csatorna, a teljes felbontású szint keskeny;
  - szög: 40/80/160 csatorna;
  - energia: CNN 56, d = 288, skálánként 4³ token.
- **Részecske-lekérdezéses szegmentációs fej (269–274, 283–284, 298–300, 337–338):**
  - két felcserélhető lekérdezés olvassa keresztfigyelemmel a két belső felbontási szintet;
  - a skalárszorzatuk a voxelbeágyazással egy kis kapun át adódik a U-Net logitjához;
  - transzlált és lokális keretben működik, ahol a két zápor egymásra kerül, és a globális kép
    dönt;
  - abszolút keretben ki van kapcsolva, mert ott a helyi U-Net már szétválasztja a záporokat, a
    lekérdezések pedig a nem átfedő eseményeken zajt adnak;
  - az egzakt Shap-CAM érvényes marad, mert a voxel-logit rögzített lekérdezések mellett csak a
    voxel saját jellemzőitől függ.
- **Az EMA-súlyok BatchNorm-statisztikája (306):** minden epoch végén 32 tanító-batch-en
  újraszámoljuk (SWA `update_bn`), a checkpoint is ezzel mentődik.
- **Időcsatorna a szögmodellben (349–354, 358–359, 363):** a részecske első voxeléhez mért idő.
  A zápor a beesés irányában halad, így az idő iránya a szög második hordozója. Mellé 7e-4-es
  csúcs-LR (309–310).
- **Pont–voxel kódoló (1, 4, 24, 84, 87, 95):** közös, hit-szintű MLP, átlag- és
  max-aggregálással voxelenként; abszolútban 16, transzlált és lokális keretben 4 slot. A kódoló
  kimenete nulláról indul (ReZero, 132).
- **Software compensation az energiamodellben (44, 47, 49, 52, 77, 155):** hitenkénti energia és
  hitszám, voxelen belüli helyzet, a zápor első hitjéhez mért relatív idő. Az abszolút idő nem
  kerül be, mert az repülési idő, és az impulzust szivárogtatná.
- **Szimmetria (114–119):** az augmentáció és a TTA csak a koordináta-rendszer valódi
  szimmetriáit használja.
- **Adatút (130, 164):** a foglalt voxelek eseményenként CSR-sorokban állnak a GPU-n
  (`common/voxels.py`); a sűrű rács csak batchenként épül fel, DataLoader nélkül.
- **Magyarázatok (141, 161):**
  - az energia-Shap-CAM 4×4×4-es blokkjátékosokkal dolgozik, és csak az első konvolúciós blokk
    utáni részt futtatja újra; a φ-k összege p − p_alap (bf16-kerekítéssel ~10⁻³ GeV-en belül);
  - a szögmodell 2048 × 16 kiértékeléses kerettel fut;
  - a szegmentáció Shap-CAM-je egzakt.

### Elvetve

- GroupNorm az energiahálóban (307): mintánként normalizál, így kiveszi a zápor abszolút
  energiaskáláját, és lassabban tanul.
- DRN-szerű összenergia-kontextus (57): megkerüli a Shap-CAM által magyarázott réteget.
- Voxelen belüli eltolás-csatornák transzlált és lokális keretben: A és B két különböző
  cellarácsára mutatnak, ami valós adatban nem létező rövidítés.
- SAM (203): kétszeres költség; ritka-konvolúciós könyvtárak (165–167): új függőség, a sűrű futás
  elfér; többfeladatos közös törzs (210): túl nagy átalakítás.
- Schedule-free és Lion (311–312), C-Mixup (314), kalibrációs veszteségek (322–328),
  diffúziós finomítás (342).

### Ötlet későbbre

- heteroszkedasztikus vagy kvantilis energiakimenet (316–321, 226, 233);
- gradiens-checkpointing, ha a memória szűk (345);
- eseményszintű keret a szegmentációhoz és zápor-kezdőpont keresés (lásd lent);
- levelenként lineáris szurrogát fa (148).

## Feltárt gondok

- **Szegmentáció a transzlált és a lokális keretben.** A keretet részecskénként definiáljuk,
  ehhez pedig már tudni kell, melyik hit melyik részecskéé, vagyis azt, amit a szegmentáció
  keres. A két zápor ugyanarra az origóra kerül, így a térbeli szétválasztás elveszik. A 0 %-os
  átfedésű eseményeken az energiasúlyozott MAE abszolútban 0,014, transzlált keretben 0,154,
  lokálisban 0,197. Javaslat: eseményszintű keret egyetlen eltolással, például a kombinált esemény
  első rétegének súlypontjával, és lokálisban egy becsült iránnyal (163).
- **A lokális keret a valódi szöget használja.** Az `angle_local` hibája (~16 mrad) ezért nem
  valódi mérési pontosság: a rétegek dőléséből a szög kiolvasható.
- **Az angle_trans fizikai korlátba ütközik (~63 mrad).** A becsapódási pont nélkül a szög csak a
  zápor alakjából és idejéből jöhet.
- **A szegmentáció bizonytalankodik.** A 0,3–0,7 közti sávba a háló az energia 31 / 19 / 18 %-át
  teszi (abszolút / transzlált / lokális), az igazság csak 11 / 4 / 4 %-át. A finomabb voxel
  tisztább, de a döntéshez a helyi információ kevés.
- **A nagy átfedésű energia-binek a mintaösszetétel miatt rosszabbak.** A 40–100 %-os binben a
  részecskék átlagos impulzusa 3,3 GeV, lerakott energiájuk ~8 MeV (a többi binben 0,2–0,3 GeV).
- **A zápor-kezdőpont törékeny.** A részecskék 23,7 %-ánál az első rétegben egyetlen hit van,
  2,3 %-nál pedig a súlypont 200 mm-nél messzebb esik a tengelytől. Javaslat: zápor-kezdőpont
  keresés (157, 1411.7215).
- **A szegmentációs szurrogát hűsége alacsony.** A 4 mélységű fa R²-e a hálóhoz 0,08–0,16. A
  voxelenkénti döntöttség az egész esemény képétől függ, néhány küszöbbel nem írható le.
