# Laporan Utama: Eksperimen Pipeline v1-v2 & Komparasi Literatur SOTA
**Proyek**: Hierarchy-Aware Semi-Supervised Brain Tumor Segmentation using Calibrated MedSAM Refinement under Limited Annotations  
**Dataset Utama**: BraTS 2019 (335 pasien) & BraTS-Africa 2023 (146 pasien)  
**Terakhir Diperbarui**: November 2026

---

## 1. Profil Riset & Ringkasan Pencapaian Utama

* **Student Network**: *Single Student Network* **SegResNet 2.5D** menerima 12 channel (`t1c, t1n, t2f, t2w` pada irisan $z, z-1, z+1$).
* **Foundation Model Refiner**: **Frozen MedSAM (ViT-B)** dengan *Soft Probability Fusion* (`0.65 * Student + 0.35 * MedSAM`), *percentile clipping* $[0.5\%, 99.5\%]$ pada jaringan otak, dan scaling resmi MedSAM $[0, 1]$ tanpa normalisasi ImageNet.
* **Triage & Loss**: **Calibrated Triage Engine** (`tau_high=0.78`, `tau_low=0.40`, Shannon Entropy + Hierarchy Violation Index untuk menjamin $ET \le TC \le WT$) + `SubregionDiceCELoss` + 4-view TTA + Two-Stage GPU Offloading (berjalan di 4 GB VRAM).

### Hasil Utama Pipeline v2 (`ratio_40` BraTS 2019: 94 Labeled / 141 Unlabeled)
* **Validation 3D + 4-view TTA (50 pasien)**: Mean Dice **80.60%** (`WT 87.63% | TC 80.24% | ET 73.94%`), naik **+13.55%** dari baseline v1 Supervised (`67.05%`).
* **Held-Out Test 3D + TTA (50 pasien asing)**: Mean Dice **76.93%** (`WT 84.60% | TC 76.56% | ET 69.63%`), mengungguli v2 Supervised (`75.98%`) di seluruh sub-region (**Test Mean `+0.95%`, TC `+1.41%`, ET `+1.33%`**).

---

## 2. Rekap Lengkap Seluruh Eksperimen Internal (v1 vs v2)

### A. BraTS 2019 (335 Kasus: 235 Train / 50 Val / 50 Test)

| Pipeline | Metode | Rasio | Labeled / Unlabeled | Val WT | Val TC | Val ET | Val Mean | Test Mean (50 Pasien) | Status |
|---|---|---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **v1** (`unet_mini` 2D) | Supervised | 10% | 24 / 211 | 65.82% | 61.56% | 68.03% | 65.14% | - | Selesai |
| **v1** (`unet_mini` 2D) | Semi-Sup | 10% | 24 / 211 | 56.36% | 52.56% | 73.52% | 60.81% | - | Selesai |
| **v1** (`unet_mini` 2D) | Supervised | 20% | 47 / 188 | 65.02% | 60.77% | 72.13% | 65.97% | - | Selesai |
| **v1** (`unet_mini` 2D) | Semi-Sup | 20% | 47 / 188 | 60.34% | 57.23% | 64.92% | 60.83% | - | Selesai |
| **v1** (`unet_mini` 2D) | Supervised | 40% | 94 / 141 | 63.98% | 62.33% | 74.85% | 67.05% | - | Selesai |
| **v1** (`unet_mini` 2D) | Semi-Sup | 40% | 94 / 141 | 69.17% | 69.33% | 78.54% | 72.35% | - | Selesai |
| **v1** (`unet_mini` 2D) | Supervised | 70% | 164 / 71 | 75.47% | 63.68% | 73.53% | 70.89% | - | Selesai |
| **v1** (`unet_mini` 2D) | Semi-Sup | 70% | 164 / 71 | 63.76% | 66.57% | 78.21% | 69.51% | - | Selesai |
| **v1** (`unet_mini` 2D) | Supervised | 80% | 188 / 47 | 76.70% | 60.67% | 67.67% | 68.34% | - | Selesai |
| **v1** (`unet_mini` 2D) | Semi-Sup | 80% | 188 / 47 | 70.84% | 62.77% | 68.38% | 67.33% | - | Selesai |
| **v2** (`SegResNet` 2.5D) | **Supervised** | **40%** | 94 / 141 | 87.03% | 79.57% | 73.01% | **79.87%** | **75.98%** (`84.51 / 75.15 / 68.30`) | **Selesai** |
| **v2** (`SegResNet` 2.5D) | **Semi-Sup MedSAM** | **40%** | 94 / 141 | **87.63%** | **80.24%** | **73.94%** | **80.60%** | **76.93%** (`84.60 / 76.56 / 69.63`) | **Selesai** |

### B. BraTS-Africa 2023 (146 Kasus - Pipeline v1)

| Metode | Rasio | Supervised Mean | Semi-Supervised Mean | Gain | Catatan |
|---|---:|---:|---:|---:|---|
| `unet_mini` 2D (v1) | 10% | 63.85% | 27.22% | -36.63% | Drop (uncalibrated low label) |
| `unet_mini` 2D (v1) | 20% | 65.26% | 56.19% | -9.07% | Drop (uncalibrated) |
| `unet_mini` 2D (v1) | 40% | 64.01% | **69.65%** | **+5.64%** | TC `58.1% -> 73.0%`, ET `64.5% -> 71.2%` |
| `unet_mini` 2D (v1) | 80% | 61.69% | **65.23%** | **+3.54%** | TC `54.2% -> 61.0%`, ET `55.5% -> 62.5%` |

---

## 3. Inovasi Teknis Pipeline v2

1. **Konteks 2.5D Multikanal**: 12 channel (`z, z-1, z+1` x 4 modalitas) pada `SegResNetSegmentor` memberi informasi kontinuitas antar-irisan tanpa meledakkan memori VRAM 4 GB.
2. **Direct `SubregionDiceCELoss`**: Optimasi eksplisit terhadap 3 kompartemen klinis (`WT`, `TC`, `ET`) dengan bobot `1.0 WT + 1.2 TC + 1.2 ET`.
3. **Perbaikan Fatal Preprocessing MedSAM**: Mengganti normalisasi mean/std ImageNet menjadi kliping persentil `[0.5, 99.5]` + scaling resmi `[0, 1]` MedSAM (uji validasi single slice `z=77` melonjak dari `66.05%` ke `94.79%`, `+28.74%`).
4. **Soft Probability Fusion (`0.65 Student + 0.35 MedSAM`) + Jaminan HVI = 0**: Menggabungkan ketajaman batas MedSAM tanpa merusak struktur halus ET dan memastikan $ET \subseteq TC \subseteq WT$.
5. **Two-Stage GPU Offloading**: Stage 2a menjalankan Student TTA pada *unlabeled* -> offload Student ke CPU -> Stage 2b memuat MedSAM sendirian di GPU -> bersihkan VRAM -> Stage 3 melatih ulang Student.

---

## 4. Komparasi Literatur Terstruktur (7 Paper SOTA Utama)

> **Catatan Pemeriksaan Fakta**: Tabel di bawah menggabungkan ekstraksi NotebookLM dan cross-check terhadap Excel `hasil_ekstraksi_paper_ssl.xlsx`. Sebelum finalisasi paper `main.typ`, pastikan verifikasi langsung PDF asli *Semi-SwinUNeTR*, *Enhancing Dual Network*, dan *Prototype-CL* untuk mengonfirmasi apakah angka Dice mereka adalah rata-rata 3 sub-region atau WT Binary.

| Paper, Penulis, Tahun & Venue | Model & Pendekatan | Mekanisme SSL & Filtering | Dataset & Rasio | Hasil Kuantitatif & Target Evaluasi | Posisi vs Riset Kita (v2 `ratio_40`: Val `80.60%` / Test `76.93%`) |
|---|---|---|---|---|---|
| **SemiSAM+** (Zhang et al., 2025, *MedIA*) | 3D UNet/V-Net + Frozen SAM-Med3D | Specialist kirim *positional prompts* + *Confidence-Aware Regularization* | BraTS 2019 (FLAIR saja), 1-5 scan, 5-20% | Gain +25-28% di 1 scan (`68.53%-71.75%`); **Hanya WT Binary (FLAIR)** | Kita jauh lebih komprehensif: 4 modalitas penuh & 3 sub-region (`WT 87.63%`, `TC 80.24%`, `ET 73.94%`) |
| **MSAM** (Xing & Zhang, 2025, *Bioengineering*) | Frozen MedSAM ViT-B + Feature Fusion Block | Supervised adaptation, box perturbation 0-20 px | UPenn-GBM (611 subjek), MRI + DTI | Unggul di sub-region ambigu (**3 Subregion WT, TC, ET**) | Kita menambahkan loop *Semi-Supervised Triage + HVI=0* dan menjaga inferensi *prompt-free* saat test |
| **Semi-SwinUNeTR** (Tian et al., 2025, *Bioengineering*) | 3D SwinUNeTR + Mean Teacher (EMA) | Dual-Consistency (MixUp 3D + voxel complexity weights) | BraTS 2019 (10%, 20%, 40%, 80%) | 40% Label: `87.05%`; 10% Label: `85.64%`, HD95 `8.98 mm` | Pembanding utama: unggul ~6.4% di Val (karena arsitektur 3D berat), sedangkan kita single 2.5D ringan untuk 4 GB VRAM |
| **Enhancing Dual Network** (Lu et al., 2025, *arXiv*) | Dual 3D Encoder-Decoder / V-Net | Cross Pseudo Supervision + Entropy Filtering + KL + Prototype | BraTS 2019 (10%) | 10% Label: `84.84%` (vs V-Net `74.43%`, UA-MT `80.72%`, DTC `81.75%`) | Val kita (`80.60%`) selevel dengan baseline UA-MT; kita hemat 50% memori karena cukup 1 student network |
| **Prototype-CL** (Liu et al., 2024, *MedIA*) | 3D V-Net + Mean Teacher | Spatially-aware *Prototype Contrastive Learning* | BraTS 2019 (10% = 25 scan) | 10% Label: `84.28% +/- 11.11%`, 95HD `10.35` voxel (Full: `85.98%`) | Kita belum menguji `ratio_10` di v2; mekanisme prototype contrastive cocok diadopsi untuk fitur ET |
| **Review SSL BraTS** (Jin et al., 2025, *AI*) | 3D U-Net / V-Net / nn-UNet | Merangkum URCA, AC-MT, UG-MCL, Co-BioNet | BraTS 2017-2022 (20%, 40%) | 20% BraTS19: URCA `87.58%`, AC-MT `84.63%`, UG-MCL `83.61%`; 40% BraTS22: Co-BioNet `80.30%` | Val kita (`80.60%` @ 40%) setara dengan **Co-BioNet (`80.30%` @ 40%)** |
| **BUFNet** (Zhou et al., 2026, *MedIA*) | Multi-encoder 3D U-Net + BAM (Sobel) + MC Dropout | Supervised Boundary-Aware + Uncertainty Loss | BraTS 2018-2020 (100% Supervised) | Upper bound 100% (`~85.40%` Mean, WT `87.3%`, TC `88.4%`, ET `80.6%`), HD95 turun -27.5% | Skor **WT kita (`87.63%`)** setara dengan upper-bound WT 100% supervised BUFNet; gap utama tinggal di TC & ET |

---

## 5. Rencana Akselerasi Skor ET (`73.94% -> 80%+`) & Eksperimen yang Belum

### A. Pekerjaan Eksperimen yang Masih Belum Selesai
1. **Prioritas 1 (BraTS 2019 v2)**: Menjalankan `ratio_10`, `ratio_20`, dan `ratio_80`/`ratio_100` (`Supervised` + `Semi-Supervised`) untuk melengkapi kurva perbandingan SOTA.
2. **Prioritas 2 (Kelengkapan Tabel Paper)**:
   * Menghitung **HD95 (95% Hausdorff Distance)** pada *Held-Out Test* dari checkpoint `best_model.pth` (`src/utils/metrics.py` sudah memiliki `compute_hd95`).
   * Menjalankan 1 run **Ablation `--use_sam False`** pada `ratio_40` untuk membuktikan kontribusi MedSAM SoftBlend vs pseudo-labeling standar.
   * Meng-export figur visualisasi kualitatif segmentasi (GT vs Supervised vs MedSAM SoftBlend) untuk `build_paper/`.
3. **Prioritas 3 (Generalisasi & Sinkronisasi Naskah)**:
   * Menjalankan **BraTS-Africa v2** (minimal `ratio_20` & `ratio_40`).
   * Menyelaraskan teks metode di `build_paper/main.typ` (saat ini masih menyebut `SAM-Med3D` dan `3D U-Net`) agar cocok dengan implementasi aktual `SegResNet 2.5D + MedSAM ViT-B`.

### B. 4 Strategi Peningkatan ET Berbasis Literatur
1. **Boundary-Aware Enhancement pada T1c** (ala *BUFNet*): menambahkan filter gradien Sobel atau *Boundary Dice Loss* pada channel T1c.
2. **Contrastive Prototype Alignment pada Voxel Ber-Entropi Tinggi** (ala *Prototype-CL* & *Dual-Subnet*): mengarahkan voxel ET yang ragu ke prototype fitur ET yang yakin.
3. **Peningkatan Bobot Loss ET & Complexity Weighting** (ala *Semi-SwinUNeTR*): menaikkan bobot `loss_et` di `SubregionDiceCELoss` di atas `1.2`.
4. **Dynamic Soft Fusion Berbasis Inverse Entropy** (ala *SemiSAM+* & *BUFNet*): mengganti rasio statis `0.65 / 0.35` menjadi bobot adaptif per sub-region saat MedSAM lebih percaya diri di area ET.
