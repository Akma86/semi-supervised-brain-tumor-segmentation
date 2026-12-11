# Bedah Mendalam: Teknik Paper yang Skornya Lebih Tinggi dari Pipeline Kita & Alasan Ilmiahnya

Dokumen ini membedah secara spesifik paper-paper yang memiliki skor Dice lebih tinggi daripada pipeline v2 kita (**`80.60%` Val / `76.93%` Held-Out Test** pada BraTS 2019 `ratio_40`): teknik apa yang mereka pakai, bagaimana cara kerjanya di dalam kode/arsitektur, **kenapa mereka bisa mendapat skor lebih tinggi (`83.6% - 87.58%`)**, serta teknik mana yang realistis diadopsi ke pipeline kita di GPU 4 GB VRAM.

---

## 1. Peta Paper yang Mengungguli Hasil Kita

| Paper / Metode | Skor Dilaporkan (BraTS 2019) | Rasio Label | Cakupan Target | Hardware & Input PDF | Selisih vs Val Kita (`80.60%`) |
|---|---|---|---|---|---|
| **URCA** (dalam review Jin et al., 2025) | **87.58%** | 20% | SSL Benchmark (U-Net 3D) | Volumetrik 3D | **+6.98%** |
| **Semi-SwinUNeTR** (Tian et al., 2026) | **87.05%** (40%) / **85.64%** (10% weighted) / **88.59%** (80% weighted) | 10%, 20%, 40%, 80% | Volumetrik BraTS (Dice tunggal + HD95 `7.45-8.98`) | RTX 3090, patch `96x96x96`, 30.000 iter | **+6.45%** (pada rasio sama 40%) |
| **BUFNet** (Zhou et al., 2026) | **85.40%** Mean (`WT 87.3%`, `TC 88.4%`, `ET 80.6%`) | 100% Supervised | 3 Sub-region (`WT`, `TC`, `ET`) | RTX 4090, patch `128x128x128` | **+4.80%** Mean (`TC +8.16%`, `ET +6.66%`) |
| **Enhancing Dual Network (CCE)** (Lu et al., 2025) | **84.84%** | 10% | BraTS 2019 (`250/25/60`) | Patch `96x96x96`, 20.000 iter | **+4.24%** |
| **AC-MT** (dalam review Jin et al., 2025) | **84.63%** | 20% | Consistency SSL (3D U-Net) | Volumetrik 3D | **+4.03%** |
| **Prototype-CL / PCL** (Liu et al., 2024) | **84.28% +/- 11.11%** | 10% (`25` scan) | Foreground vs Background Prototypes | RTX 2080Ti 11 GB, patch `96x96x96` | **+3.68%** |
| **UG-MCL** (dalam review Jin et al., 2025) | **83.61%** | 20% | Single-class task (V-Net 3D) | Volumetrik 3D | **+3.01%** |

*(Catatan: untuk `Two-Level TCS` `85.80%` dan `Confidence-Aware SSL` `84.21%` di Excel, target evaluasinya berfokus pada Whole Tumor / WT, sehingga sudah diimbangi oleh skor WT Val kita **`87.63%`**.)*

---

## 2. Alasan Mendasar Kenapa Angka Mereka Lebih Tinggi dari Teknik Kita

Sebelum masuk ke detail rumus tiap paper, hasil inspeksi langsung terhadap PDF paper-paper di atas menunjukkan **3 penyebab struktural** kenapa angka kita tertahan di `80.60%` Val / `76.93%` Test:

1. **Perbedaan Dimensi Konteks: 3D Patch Penuh (`96^3` - `128^3`) vs 2.5D Slice (`12` Channel)**
   - Seluruh paper yang mengungguli kita memakai **konvolusi/attention 3D volumetrik penuh** di GPU `11 GB - 24 GB+` (`RTX 2080Ti`, `RTX 3090`, `RTX 4090`, `A100`).
   - Di tumor otak, sub-region **Enhancing Tumor (ET)** sering berupa cincin tipis/bercabang sepanjang sumbu vertikal (`Z`). Jaringan 2.5D kita (`z, z-1, z+1`) sangat kuat menangkap **Whole Tumor (`87.63%`)**, namun konteks sumbu-Z-nya terbatas saat merekonstruksi batas `TC` (`80.24%`) dan `ET` (`73.94%`).
2. **Sebagian Paper Hanya Menghitung Foreground Tunggal (Single-Class WT), Bukan Rata-Rata 3 Sub-Region (`WT, TC, ET`)**
   - Dalam PDF `Prototype-CL` (*Section 3 & Fig. 1-3*), prototipe kelas yang dibentuk eksplisit hanya **`foreground` (tumor) dan `background`**, bukan 3 sub-region terpisah (`NCR`, `ED`, `ET`). Begitu pula dalam Tabel 1 review *Advancements (2025)* tertulis bahwa **`UG-MCL`** terbatas pada *"single-class tasks"*.
   - **BUFNet** adalah pembanding yang jujur menampilkan ketiganya secara terpisah (`WT 87.3%`, `TC 88.4%`, `ET 80.6%`), dan terlihat jelas **WT kita (`87.63%`) sebenarnya sudah setara dengan BUFNet (`87.3%`)**, sementara kekalahan Mean Dice kita sepenuhnya berasal dari **TC** dan **ET**.
3. **Mereka Melakukan Optimasi di Ruang Fitur (*Latent Feature Space*) & Wilayah Batas (*Edge/Complexity*), Tidak Sekadar Filtering Output**
   - Pipeline v2 kita baru menyaring/memperbaiki *pseudo-label* di **ruang probabilitas output** (*Shannon entropy triage* + *MedSAM SoftBlend*), sedangkan bobot *feature extractor* di `SegResNet` tidak mendapat sinyal *contrastive prototype*, *MixUp 3D consistency*, maupun *Sobel edge attention*.

---

## 3. Bedah Teknik Tiap Paper yang Lebih Unggul

### A. Semi-SwinUNeTR (Tian et al., 2026 - *Bioengineering*) -> `87.05%` @ 40%
**Kenapa bisa menang +6.45% di rasio 40% yang sama?**
1. **Backbone 3D SwinUNeTR**: Menggunakan *3D Swin Transformer* encoder dengan *shifted-window self-attention* 3D untuk menangkap hubungan konteks global tumor dan jaringan sehat sekaligus, dipadukan decoder residual 3D (`96x96x96`, `30.000` iterasi pada RTX 3090).
2. **Dual-Consistency Regularization (Model + Data Consistency)**:
   - *Model Consistency*: Kerangka Mean Teacher (Student vs EMA Teacher).
   - *Data Consistency*: Mengaplikasikan **3D MixUp Interpolation** pada dua volume *unlabeled*, lalu memaksa prediksi Student pada volume campuran sama dengan campuran *soft pseudo-label* dari Teacher. Ini bertindak sebagai regularisasi kuat agar batas kelas tidak tajam secara artifisial.
3. **Linear Ramp-Up Schedule (`T_r = 5.000` iterasi)**: Bobot loss SSL $\lambda_u(t)$ dimulai dari `0` lalu naik linier hingga `1.0`, memastikan Teacher stabil dulu sebelum membimbing Student.
4. **Auxiliary Local Complexity Weighting (`w in [0.5, 2.0]`, edge `tau = 0.5`)**: Mengukur kerumitan lokal sekitar kontur prediksi. Voxel di batas tumor yang ireguler mendapat bobot loss hingga **2x lipat**, sedangkan voxel interior yang mudah mendapat bobot minimum `0.5`.

---

### B. BUFNet (Zhou et al., 2026 - *Elsevier*) -> `85.40%` Mean (`WT 87.3% | TC 88.4% | ET 80.6%`)
*(Catatan: BUFNet adalah baseline **100% Fully Supervised**, sehingga menjadi batas atas / Upper Bound untuk perbandingan 3 sub-region).*
**Kenapa TC (`88.4%`) dan ET (`80.6%`) mereka jauh lebih tinggi?**
1. **Multi-Encoder Pairwise Architecture & Multi-Modal Fusion (MMF)**: Alih-alih menumpuk 4 modalitas mentah ke 1 encoder awal (seperti `SegResNet` kita), BUFNet memisahkan 2 jalur encoder sesuai fisika MRI:
   - Jalur 1: **`T1 + FLAIR`** (unggul menangkap anatomi struktur dan penyebaran edema `WT`).
   - Jalur 2: **`T1c + T2`** (unggul menangkap inti nekrotik `TC` dan penumpukan zat kontras pembuluh darah aktif `ET`).
   Kedua jalur kemudian digabungkan melalui blok **MMF** multi-skala sehingga sinyal `FLAIR` tidak mengaburkan batas halus `T1c`.
2. **Boundary-Aware Mechanism (BAM)**: Menyematkan filter tepi **Sobel** langsung pada fitur layer dangkal untuk memaksa jaringan merespons gradien intensitas tajam di batas tumor (terbukti di ablasi BraTS 2019 menurunkan Hausdorff Distance `TC` hingga 40%).
3. **Uncertainty-Based Loss via Monte Carlo Dropout (`T = 10`)**: Mengukur *aleatoric* dan *epistemic uncertainty* dengan 10 kali *stochastic forward pass*, lalu menanamkannya ke dalam loss agar jaringan lebih sensitif pada zona transisi yang kabur (`128x128x128` 3D pada RTX 4090).

---

### C. URCA, AC-MT, & UG-MCL (Review Jin et al., 2025 - *MDPI AI*) -> `83.61% - 87.58%` @ 20%
Ketiganya menembus `83.6% - 87.58%` di BraTS 2019 dengan hanya **20% label**:
1. **URCA (*Uncertainty Region Clipping*, `87.58%`)**:
   - Alih-alih membuang slice yang ragu, URCA mengekstrak peta ketidakpastian dari dual-branch prediction, lalu melakukan **region clipping/mixing**: memotong dan memindahkan patch wilayah *unlabeled* berketidakpastian tinggi ke dalam sampel latih terpandu agar jaringan dipaksa berlatih khusus di lipatan internal tumor yang paling sulit.
2. **AC-MT (*Ambiguity-Consensus Mean Teacher*, `84.63%`)**:
   - Mengukur wilayah ambigu (*slender branches & indistinct edges*) menggunakan *Monte Carlo Dropout*, lalu menerapkan **Ambiguity-Selective Consistency Loss** sehingga *Student* dan *Teacher* tidak membuang kapasitas belajar pada area yang sudah jelas, melainkan berdebat di pinggiran yang kabur.
3. **UG-MCL (*Uncertainty-Guided Mutual Contrastive Learning*, `83.61%`)**:
   - Menggabungkan *dual-task representation* (prediksi mask wilayah + prediksi batas tepi/Signed Distance Map) dengan *uncertainty-guided contrastive learning* pada V-Net 3D (tercatat di Tabel 1 *Jin et al.* terbatas pada *single-class tasks*).

---

### D. Enhancing Dual Network / CCE (Lu et al., 2025) & Prototype-CL / PCL (Liu et al., 2024) -> `84.28% - 84.84%` @ 10%
1. **Enhancing Dual Network (`84.84%` @ 10%, `20.000` iterasi, `96x96x96`)**:
   - Memakai **2 jaringan 3D terpisah (Subnet A & B)** yang saling memberi *pseudo-label* (**Cross-Pseudo Supervision**).
   - Memakai **KL-Divergence antar 2 subnet** sebagai ukuran *epistemic uncertainty* dengan ambang adaptif **per-batch percentile** (bukan threshold tetap), sehingga hanya voxel yang disepakati dengan confidence tinggi yang diloloskan ke loss.
   - Menambahkan **Prototype Contrastive Loss** antar subnet agar fitur laten tetap terpisah rapi antar kelas.
2. **Prototype-Oriented Contrastive Learning / PCL (`84.28% +/- 11.11%` @ 10%, RTX 2080Ti 11 GB)**:
   - Menghitung vektor **Class Prototypes** secara spasial melalui *Mask Average Pooling* dari fitur berlabel dan *pseudo-label* paling yakin (*probability order selection*).
   - Menambahkan **Contrastive Loss di feature space**: menarik vektor fitur voxel *unlabeled* mendekati prototipe kelasnya dan mendorongnya menjauh dari prototipe kelas lain.

---

## 4. Apa yang Tidak Bisa vs Bisa Kita Adopsi ke Pipeline Kita (4 GB VRAM)?

| Kategori | Teknik dari Paper Unggul | Status di RTX 3050 4 GB | Alasan & Alternatif Praktis |
|---|---|---|---|
| **Tidak Realistis (Berat di VRAM)** | Dual 3D V-Net simultan (*CCE*), 3D SwinUNeTR (`96^3`), Multi-Encoder 3D `128^3` (*BUFNet*) | Tidak disarankan | Membutuhkan 11-24 GB+ VRAM; di 4 GB VRAM akan memaksa batch=1 & patch terlalu kecil sehingga kehilangan konteks global |
| **Bisa Langsung Diadopsi (v3 Ringan)** | **Boundary-Aware Sobel Filter pada `T1c`** (dari *BUFNet BAM*) | **Sangat Layak (~0 MB VRAM)** | Ekstrak gradien Sobel 2D dari channel `t1c` untuk menjadi bobot tambahan *Boundary Dice Loss* pada regio `ET` & `TC` |
| **Bisa Langsung Diadopsi (v3 Ringan)** | **Local Complexity / Edge Weighting `w in [0.5, 2.0]`** (dari *Semi-SwinUNeTR*) | **Sangat Layak (~0 MB VRAM)** | Naikkan bobot loss `SubregionDiceCELoss` di voxel batas `ET`/`TC` + naikkan koefisien `loss_et` dari `1.2` menjadi `1.6` |
| **Bisa Langsung Diadopsi (v3 Ringan)** | **Dynamic Entropy-Based Soft Fusion per Sub-Region** | **Sangat Layak (~0 MB VRAM)** | Ganti `blend_alpha = 0.65` statis menjadi bobot dinamis per regio (beri porsi MedSAM lebih tinggi khusus saat entropi Student pada `TC`/`ET` tinggi & entropi MedSAM rendah) |
| **Bisa Langsung Diadopsi (Evaluasi)** | **Tri-Planar Multi-Axis 2.5D Consensus** (Axial + Coronal + Sagittal) | **Layak Saat Evaluasi** | Mengurangi kekurangan konteks sumbu-Z dari jaringan 2.5D dengan merata-rata prediksi probabilitas 3 sumbu ortogonal saat validasi/test |
