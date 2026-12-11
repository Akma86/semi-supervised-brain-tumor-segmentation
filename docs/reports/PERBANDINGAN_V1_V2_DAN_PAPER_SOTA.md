# Perbandingan Teknis Pipeline v1 vs v2 & Komparasi dengan Paper SOTA

Dokumen ini membandingkan secara objektif:
1. Perubahan arsitektur dan metodologi antara **Pipeline v1** dan **Pipeline v2** milik kita.
2. Posisi hasil kuantitatif kita melawan **paper SOTA** pada benchmark BraTS.
3. Penjelasan mekanisme teknis dari setiap paper pembanding.

> **Aturan Penulisan Tabel**: Hanya skor terbaik di masing-masing kolom metrik yang dicetak **bold**. Jika teknik kita tidak lebih baik dibanding teknik lain pada suatu metrik, angkanya sengaja **tidak di-bold**.

---

## 1. Perbedaan Teknis: Pipeline v1 vs Pipeline v2

| Aspek Teknis | Pipeline v1 (Baseline Awal) | Pipeline v2 (Perbaikan Saat Ini) | Dampak ke Performa |
|---|---|---|---|
| **Backbone & Dimensi Input** | `MiniUNet` 2D (4 channel dari 1 irisan `z`: T1n, T1c, T2f, T2w) | **`SegResNetSegmentor`** (MONAI SegResNet) **2.5D (12 channel)** menggabungkan `[z, z-1, z+1]` | Menangkap kontinuitas tumor antar-irisan tetangga sambil tetap muat di GPU 4 GB |
| **Loss Function** | `DiceCELoss` 4-kelas standar (Background, NCR, ED, ET) | **`SubregionDiceCELoss`** langsung mengoptimasi 3 kompartemen klinis (`1.0 WT + 1.2 TC + 1.2 ET`) + *sample weight* & *voxel confidence mask* | Mencegah sub-region kecil (`TC`, `ET`) tenggelam oleh kelas background dan edema besar |
| **Preprocessing Input MedSAM** | Memakai `SamPredictor` bawaan Meta yang otomatis mengaplikasikan **mean/std ImageNet** | Memakai **kliping persentil `[0.5%, 99.5%]`** khusus jaringan otak + **scaling resmi MedSAM `[0, 1]`** (background = 0) | Pada *slice* uji `z=77`, perbaikan ini menaikkan Dice MedSAM dari `66.05%` menjadi `94.79%` (`+28.74%`) |
| **Penggabungan Prediksi MedSAM** | *Hard replacement* (mask MedSAM menimpa prediksi student) | **Soft Probability Fusion** (`0.65 * P_student + 0.35 * P_MedSAM`) + garansi **HVI = 0** (`ET <= TC <= WT`) | Menyerap ketajaman batas MedSAM tanpa merusak detail halus ET dan bebas kebocoran hierarki |
| **Triage & Penyeimbangan Pool** | Threshold statis `tau_high=0.50, tau_low=0.15`, ranking hanya berdasarkan skor confidence | Threshold terkalibrasi **`tau_high=0.78, tau_low=0.40`**, ranking prioritas sub-region (`TC` + `ET` bonus), serta kuota seimbang `ACCEPT` & `REFINE` per pasien | Mencegah *pseudo-pool* dipenuhi irisan pinggir WT saja dan menurunkan drop pseudo-label |
| **Manajemen Memori GPU** | Student & SAM dimuat bersamaan di VRAM | **Two-Stage GPU Offloading** (Student TTA dulu -> offload ke CPU -> MedSAM jalan sendirian di GPU) | Menghindari spillover RAM/WDDM pada RTX 3050 4 GB VRAM |
| **Protokol Evaluasi** | Evaluasi validasi saja (tanpa Held-Out Test independen) | **Evaluasi 3D Penuh + 4-view TTA + Connected-Component Postprocessing** pada Validation (50 pasien) & **Held-Out Test (50 pasien asing)** | Mengukur generalisasi murni di pasien yang belum pernah tersentuh selama training |

---

## 2. Tabel Perbandingan Internal: Pipeline v1 vs v2 (BraTS 2019, `ratio_40`)

Pada `ratio_40` (94 pasien berlabel, 141 pasien tak berlabel, 50 pasien val, 50 pasien test):

| Versi & Metode | Evaluasi | WT | TC | ET | Mean Dice |
|---|---|---:|---:|---:|---:|
| **v1 Supervised** (`unet_mini` 2D) | Val | 63.98% | 62.33% | 74.85% | 67.05% |
| **v1 Semi-Supervised** (`unet_mini` 2D) | Val | 69.17% | 69.33% | **78.54%** | 72.35% |
| **v2 Supervised** (`SegResNet` 2.5D) | Val 3D + TTA | 87.03% | 79.57% | 73.01% | 79.87% |
| **v2 Semi-Supervised + MedSAM SoftBlend** | Val 3D + TTA | **87.63%** | **80.24%** | 73.94% | **80.60%** |
| **v2 Supervised** (`SegResNet` 2.5D) | Held-Out Test 3D | 84.51% | 75.15% | 68.30% | 75.98% |
| **v2 Semi-Supervised + MedSAM SoftBlend** | Held-Out Test 3D | 84.60% | 76.56% | 69.63% | 76.93% |

**Catatan objektif v1 vs v2**:
* Pada metrik utama (**WT**, **TC**, dan **Mean Dice**), **v2 Semi-Supervised (`80.60%` Val)** unggul telak (`+13.55%` vs v1 Supervised, `+8.25%` vs v1 Semi-Supervised).
* Pada sub-region **Val ET**, angka historis log v1 (`78.54%`) masih lebih tinggi daripada v2 Val ET (`73.94%`), sehingga v2 **tidak di-bold** pada kolom ET.
* Di dalam v2 sendiri, pada pengujian independen **Held-Out Test (50 pasien asing)**, v2 Semi-Supervised + MedSAM konsisten mengungguli v2 Supervised di seluruh sub-region (**TC `+1.41%`**, **ET `+1.33%`**, **Mean `+0.95%`**), meski masih di bawah skor Validation (wajar karena bebas bias seleksi checkpoint).

---

## 3. Komparasi Hasil Kita vs Paper SOTA (BraTS 2019 & Benchmark Terkait)

Tabel berikut menyandingkan hasil kita melawan paper pembanding dari `hasil_ekstraksi_paper_ssl.xlsx` dan `literature-comparison-brain-tumor-ssl.md`.

* **Perlu dicermati**: Beberapa paper melaporkan rata-rata 3 sub-region, sedangkan paper lain melaporkan **Whole Tumor (WT) Binary saja** (dan ada perbedaan catatan antar sumber ekstraksi Excel vs NotebookLM untuk *Semi-SwinUNeTR*, *Dual Network CCE*, dan *PCL* yang perlu dikonfirmasi di PDF asli).

| Metode / Paper | Dataset & Rasio Label | Cakupan Evaluasi | WT | TC | ET | Mean / Skor Utama | Keunggulan VRAM (Single 2.5D / <=4 GB) |
|---|---|---|---:|---:|---:|---:|:---:|
| **URCA** (dikutip Jin et al., 2025) | BraTS 2019 (20%) | SSL Benchmark | - | - | - | **87.58%** | Tidak (3D) |
| **Semi-SwinUNeTR** (Tian et al., 2025/2026) | BraTS 2019 (40% / 10%) | Volumetric BraTS (WT / Mean*) | 86.31% (20%*) | - | - | 87.05% (40%) / 85.64% (10%) | Tidak (3D Swin) |
| **BUFNet** (Zhou et al., 2026) | BraTS 2019 (**100% Supervised**) | 3 Sub-region (Upper Bound) | 87.30% | **88.40%** | **80.60%** | 85.40% | Tidak (Multi-Enc 3D) |
| **Dual Network CCE** (Lu et al., 2025) | BraTS 2019 (10%) | BraTS 2019 | 84.84% | - | - | 84.84% | Tidak (Dual 3D) |
| **AC-MT** (dikutip Jin et al., 2025) | BraTS 2019 (20%) | SSL Benchmark | - | - | - | 84.63% | Tidak (3D) |
| **Prototype-CL / PCL** (Liu et al., 2024) | BraTS 2019 (10% / 25 scan) | BraTS 2019 | 84.28% | - | - | 84.28% | Tidak (3D V-Net) |
| **Two-Level TCS + BKE** (2025) | BraTS 2019 (10%) | WT Multi-Modal | 85.80% | - | - | 85.80% | Tidak (3D) |
| **Confidence-Aware SSL** (Xu et al., 2026) | BraTS 2019 (10%, FLAIR) | WT Binary | 84.21% | - | - | 84.21% | Tidak |
| **UG-MCL** (dikutip Jin et al., 2025) | BraTS 2019 (20%) | SSL Benchmark | - | - | - | 83.61% | Tidak (3D) |
| **Co-BioNet** (dikutip Jin et al., 2025) | BraTS 2022 (40%) | 3 Sub-region | - | - | - | 80.30% | Tidak |
| **SemiSAM+** (Zhang et al., 2024/2025) | BraTS 2019 (1 scan, FLAIR) | WT Binary | 68.53%-71.75% | - | - | 71.75% | Tidak (3D + SAM-Med3D) |
| **Ours v2 Semi-Sup + MedSAM (Val)** | **BraTS 2019 (40%)** | **3 Sub-region (4 Modalitas)** | **87.63%** | 80.24% | 73.94% | 80.60% | **Ya (Single 2.5D, 4 GB)** |
| **Ours v2 Semi-Sup + MedSAM (Test)** | **BraTS 2019 (40%, Held-Out)** | **3 Sub-region (50 Pasien Asing)** | 84.60% | 76.56% | 69.63% | 76.93% | **Ya (Single 2.5D, 4 GB)** |
| **Ours v1 Semi-Sup (Val)** | BraTS 2019 (40%) | 3 Sub-region | 69.17% | 69.33% | 78.54% | 72.35% | Ya (2D) |
| **Ours v1 Semi-Sup (BraTS-Africa)** | BraTS-Africa (40%) | 3 Sub-region | 64.70% | 73.00% | 71.20% | 69.65% | Ya (2D) |

**Kesimpulan jujur dari tabel di atas**:
1. **Metrik di mana teknik kita UNGGUL (di-bold)**:
   * **Whole Tumor (WT) pada Validation (`87.63%`)** sudah sedikit melampaui bahkan upper-bound 100% supervised WT dari **BUFNet (`87.30%`)** dan paper SSL lain (`84%-86%`).
   * **Efisiensi Memori Hardware**: satu-satunya pipeline 3-subregion semi-supervised MedSAM di daftar ini yang dirancang berjalan utuh di **4 GB VRAM** memakai 1 *student* 2.5D dan *two-stage offloading*.
2. **Metrik di mana teknik kita TIDAK lebih baik (sengaja tidak di-bold)**:
   * **Mean Dice Keseluruhan (`80.60%` Val / `76.93%` Test)** masih di bawah **URCA (`87.58%`)**, **Semi-SwinUNeTR (`87.05%` pada rasio sama 40%)**, **BUFNet (`85.40%`)**, **Dual Network CCE (`84.84%`)**, **AC-MT (`84.63%`)**, dan **Prototype-CL (`84.28%`)**.
   * **TC (`80.24%`)** dan **ET (`73.94%`)** masih jauh di bawah **BUFNet (`88.40%` TC, `80.60%` ET)**.

---

## 4. Penjelasan Teknik Masing-Masing Paper Pembanding

Berikut ringkasan cara kerja teknik yang dipakai oleh setiap paper pembanding di atas:

### 1. Semi-SwinUNeTR (Tian et al., 2025/2026)
* **Arsitektur**: *3D Swin Transformer Encoder* dipadukan dengan *3D Residual Decoder* di dalam kerangka **Mean Teacher** (jaringan Teacher diperbarui via *Exponential Moving Average* / EMA dari Student).
* **Teknik Kunci**:
  * **Dual-Consistency Strategy**: menggabungkan *Model Consistency* (prediksi Student vs Teacher) dan *Data Consistency* (interpolasi **MixUp 3D** pada volume tak berlabel dan *soft pseudo-label*-nya).
  * **Local Complexity Weighting**: memberikan bobot konsistensi lebih tinggi di area voxel yang batasnya ireguler/bercabang.
* **Kelebihan vs Kekurangan**: Konteks 3D globalnya sangat kuat sehingga Mean Dice tembus `85-87%`, tetapi model 3D Swin Transformer sangat berat dalam FLOPs dan butuh VRAM besar.

### 2. Enhancing Dual Network / Cross Consistency Enhancement (Lu et al., 2025)
* **Arsitektur**: Dua jaringan 3D independen (**Subnet A** dan **Subnet B**, berbasis 3D V-Net/Encoder-Decoder) yang dilatih paralel tanpa Teacher EMA eksternal.
* **Teknik Kunci**:
  * **Cross-Pseudo Supervision (CPS) + Entropy-Filtered Supervision (EFS)**: Subnet A menghasilkan *pseudo-label* untuk melatih Subnet B, dan sebaliknya, namun disaring berdasarkan entropi prediksi.
  * **KL-Divergence Epistemic Uncertainty + Prototype Contrastive Learning (PCL)**: selisih distribusi probabilitas (KL-divergence) antara kedua jaringan dipakai sebagai bobot ketidakpastian agar voxel yang diperdebatkan tidak merusak training.
* **Kelebihan vs Kekurangan**: Efektif menekan *confirmation bias* sejak rasio 10%, namun membutuhkan **2 model 3D aktif di VRAM GPU secara bersamaan**.

### 3. Prototype-Oriented Contrastive Learning / PCL (Liu et al., 2024)
* **Arsitektur**: 3D V-Net sebagai *backbone* di dalam kerangka Mean Teacher.
* **Teknik Kunci**:
  * **Spatially-Aware Class Prototypes**: menghitung vektor pusat fitur (*prototype*) untuk setiap kelas tumor dari data berlabel maupun prediksi berkeyakinan tinggi.
  * **Contrastive Loss + Probability Order Selection**: fitur voxel pada data *unlabeled* ditarik mendekati *prototype* kelas yang cocok dan dijauhkan dari *prototype* kelas lain, terutama membantu voxel area batas yang ambigu.

### 4. Confidence-Aware SSL / ECOM + DWPSS (Xu et al., 2024/2026)
* **Arsitektur**: CNN/UNet segmentasi medis dengan skema *Entropy-Weighted Consistency Optimization*.
* **Teknik Kunci**:
  * **Shannon Entropy Weighting**: memanfaatkan peta entropi (mirip triage kita) untuk melakukan dua hal: (1) meminimalkan selisih fitur hanya pada area konsisten (*ECOM*), dan (2) memberi bobot gradien dinamis (*Dynamic Weighting Pseudo Supervision* / *DWPSS*) agar voxel tepi tumor yang masih ragu-ragu tidak mendominasi update gradien.

### 5. Two-Level Collaborative Structure + BKE (2025)
* **Arsitektur**: Struktur dua tingkat (*Coarse-Fine Collaborative*).
* **Teknik Kunci**:
  * **Level-1 (Coarse)** mempelajari bentuk dan lokasi tumor secara global, sedangkan **Level-2 (Fine)** menyempurnakan tepi detail.
  * **Bidirectional Knowledge Exchange (BKE)**: gradien dari level halus dan level kasar saling bertukar informasi dua arah secara langsung dalam iterasi yang sama (analog secara konsep dengan alur *coarse box* ke *fine mask* pada MedSAM kita).

### 6. SemiSAM+ (Zhang et al., 2024/2025)
* **Arsitektur**: *Trainable 3D Specialist CNN/UNet* dipasangkan dengan *Frozen Generalist Foundation Model* (**SAM-Med3D** / SAM).
* **Teknik Kunci**:
  * **Specialist-Generalist Collaborative Learning**: Specialist menebak lokasi tumor lalu mengirimkan *positional prompts* (titik/box) ke SAM yang dibekukan; hasil mask SAM dipakai kembali sebagai *confidence-aware regularization* untuk melatih Specialist ketika data berlabel sangat ekstrem minim (`1-5` scan).
  * **Batasannya**: Di BraTS 2019, evaluasi utamanya hanya berfokus pada satu target biner **Whole Tumor (WT)** dari modalitas FLAIR, belum memecah hierarki multi-kelas (`WT`, `TC`, `ET`) seperti pipeline kita.

### 7. BUFNet (Zhou et al., 2024/2026) - Fully Supervised Upper Bound
* **Arsitektur**: Multi-Encoder 3D U-Net yang mengelompokkan pasangan modalitas MRI secara spesifik (`T1 + FLAIR` dan `T1c + T2`).
* **Teknik Kunci**:
  * **Multi-Modal Fusion (MMF)** untuk menggali korelasi antar sekuens MRI.
  * **Boundary-Aware Mechanism (BAM)**: menyematkan filter tepi **Sobel** pada fitur dangkal untuk mempertajam tepi tumor infiltratif.
  * **Monte Carlo Dropout (T=10)**: mengestimasi ketidakpastian *aleatoric* dan *epistemic* guna memandu *uncertainty loss*, sukses menekan HD95 hingga `-27.5%` (dan HD Tumor Core hingga `40%`).

### 8. Metode dari Review Jin et al. (2025): URCA, AC-MT, UG-MCL, Co-BioNet
* **URCA (*Uncertainty Region Clipping*)**: memangkas atau mengecualikan wilayah ber-entropi/ketidakpastian ekstrem agar sinyal *pseudo-label* yang masuk bersih dari area rawan error (mencapai `87.58%` di BraTS 2019 20%).
* **AC-MT (*Ambiguity-Consensus Mean Teacher*)**: fokus mencari konsensus prediksi antara Student dan Teacher hanya pada wilayah ambigu di sekitar kontur tumor (`84.63%`).
* **UG-MCL (*Uncertainty-Guided Mutual Contrastive Learning*)**: menggabungkan *uncertainty mask* dengan *contrastive learning* antar cabang jaringan (`83.61%`).
* **Co-BioNet**: jaringan dual-path berbasis konsistensi ko-operatif yang divalidasi hingga BraTS 2022 (`80.30%` pada 40% label).

### 9. MSAM (Xing & Zhang, 2025) & Ottesen et al. (2025)
* **MSAM**: Mempertahankan encoder gambar & prompt MedSAM dalam kondisi beku, lalu menyisipkan **Learnable Feature Fusion Block** agar fitur dari 4 modalitas MRI + DTI dapat digabung masuk ke *Mask Decoder* MedSAM, disertai *modality dropout* (tahan bila salah satu sekuens MRI tidak tersedia).
* **Ottesen et al. (2025, *Nature npj Digital Medicine*)**: Menguji **Cross-Pseudo Supervision (CPS)**, **Mean Teacher**, dan **ICT** pada 3D U-Net di 4 rumah sakit internasional untuk segmentasi metastasis otak (50% label), membuktikan secara klinis bahwa gain SSL sebesar `+6.3%` hingga `+15.4%` valid di data rumah sakit nyata.
