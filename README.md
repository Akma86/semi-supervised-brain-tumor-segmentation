<div align="center">

# Semi-Supervised Brain Tumor Segmentation Using Medical Foundation Models Under Limited Annotation

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MONAI](https://img.shields.io/badge/MONAI-Medical%20Imaging-009999.svg)](https://monai.io/)
[![Dataset](https://img.shields.io/badge/Dataset-BraTS--Africa%20(SSA)-success.svg)](https://www.synapse.org/Synapse:syn51156910)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

*Official research codebase for semi-supervised multi-modal brain tumor segmentation leveraging medical foundation models under severe annotation constraints (10%, 20%, 50% labeled regimes) on the BraTS-Africa (Sub-Saharan Africa - SSA) benchmark.*

---

</div>

## 📌 Executive Summary & Abstract

Accurate automated segmentation of intracranial tumors (diffuse gliomas and secondary neoplasms) from multi-parametric Magnetic Resonance Imaging (mpMRI) is crucial for surgical resection planning, radiation therapy guidance, and patient survival prognostication. However, training robust deep neural networks requires large, densely annotated 3D voxel datasets—a bottleneck that is acutely amplified in low- and middle-income regions where neuroradiologist availability is scarce.

This research framework investigates **Semi-Supervised Medical Image Segmentation** combining **Medical Foundation Models** (e.g., MedSAM, SAM-Med2D, SwinUNETR) with **Consistency Regularization & Mean Teacher Distillation**. By conditioning foundation model feature representations with prompt-based uncertainty modeling and temporal ensemble consistency, the framework achieves clinically competitive segmentation fidelity under extreme label sparsity (using as few as 10% labeled patients).

```mermaid
flowchart TD
    subgraph Input["Multi-Parametric MRI (mpMRI)"]
        T1["T1-Native (t1n)"]
        T1C["T1-Contrast (t1c)"]
        T2["T2-Weighted (t2w)"]
        FLAIR["T2-FLAIR (t2f)"]
    end

    Input --> Fusion["Multi-Modal Fusion Encoder"]
    
    subgraph SemiSupervised["Semi-Supervised Learning Framework"]
        Fusion --> Student["Student Network (Gradient Updates)"]
        Fusion -.-> Teacher["Teacher Network (EMA Updates)"]
        
        Labeled["Labeled Patients (10% - 20%)"] --> SupLoss["Supervised Loss\n(Dice + Cross-Entropy)"]
        Student --> SupLoss
        
        Unlabeled["Unlabeled Patients (80% - 90%)"] --> Student
        Unlabeled -.-> Teacher
        
        Student -. Perturbed Pred .-> ConsLoss["Consistency Loss\n(MSE / KL Divergence)"]
        Teacher -. Ensembled Pred .-> ConsLoss
    end

    SupLoss --> Optimization["Joint Optimization\nL_total = L_sup + λ(t) * L_cons"]
    ConsLoss --> Optimization
    Optimization --> Student
    Student == EMA Weight Decay ==> Teacher

    subgraph Outputs["BraTS Clinical Tumor Sub-Regions"]
        Optimization --> WT["Whole Tumor (WT)\nLabels: 1 + 2 + 3"]
        Optimization --> TC["Tumor Core (TC)\nLabels: 1 + 3"]
        Optimization --> ET["Enhancing Tumor (ET)\nLabel: 3"]
    end
```

---

## 🔬 Dataset & Clinical Protocol: BraTS-Africa (SSA)

This project benchmarks on the **BraTS-Africa (Sub-Saharan Africa - SSA)** multi-center cohort, encompassing 146 patient cases collected across under-represented clinical environments:
- **`95_Glioma`:** 95 adult diffuse glioma cases.
- **`51_OtherNeoplasms`:** 51 intracranial non-glioma neoplasm cases.

### Multi-Modal Sequences & Clinical Significance

| Sequence | File Pattern | Diagnostic Significance |
| :--- | :--- | :--- |
| **T1-Native** | `*-t1n.nii.gz` | Displays fine anatomical boundaries between cortical gray and subcortical white matter. |
| **T1-Contrast** | `*-t1c.nii.gz` | Gadolinium contrast highlights breakdown of the blood-brain barrier (BBB); identifies active tumor periphery. |
| **T2-Weighted** | `*-t2w.nii.gz` | Sensitive to free water content; illuminates brain edema, cysts, and hyperintense CSF spaces. |
| **T2-FLAIR** | `*-t2f.nii.gz` | Suppresses bulk fluid signal, allowing subtle peritumoral infiltrating tumor margins to be distinguished. |

### Ground-Truth Labels (`*-seg.nii.gz`)

1. **Label 0 — Background:** Healthy brain tissue or surrounding non-brain background.
2. **Label 1 — Necrotic Tumor Core (NCR):** Non-enhancing, avascular necrotic tumor core.
3. **Label 2 — Peritumoral Edematous Tissue (ED):** Infiltrated edema surrounding the solid tumor.
4. **Label 3 — Enhancing Tumor (ET):** Viable, actively proliferating vascularized neoplastic tissue.

---

## 📂 Project Directory Structure

```text
semi-supervised-brain-tumor-segmentation/
├── configs/
│   ├── brats2019_config.yaml        # BraTS 2019 dataset and pipeline settings
│   └── default_config.yaml          # Master hyperparameters and BraTS-Africa settings
├── data/
│   ├── BraTS-2019/                  # Raw BraTS 2019 NIfTI volumes (gitignored)
│   ├── BraTS-Africa/                # Raw BraTS-Africa NIfTI volumes (gitignored)
│   ├── splits.json                  # Reproducible BraTS-Africa splits
│   └── splits_brats2019.json        # Reproducible BraTS 2019 splits
├── docs/
│   ├── benchmarks/                  # Tracked v2 benchmark JSON summaries
│   ├── notes/                       # Terminology & local research notes
│   ├── references/                  # Literature index (README.md) & PDF papers (gitignored)
│   └── reports/                     # Experiment reports, SOTA comparison & Excel synthesis
├── notebooks/
│   ├── 01_brats_dataset_exploration.ipynb
│   ├── 02_medsam_brain_tumor_segmentation.ipynb
│   ├── 03_2d_vs_3d_medsam_analysis.ipynb
│   ├── 04_hierarchical_pseudolabel_refinement.ipynb
│   └── archive/                     # Superseded draft notebooks
├── scripts/
│   ├── prepare_splits.py            # Generates stratified semi-supervised partitions
│   ├── train_supervised.py          # Supervised baseline training (2.5D SegResNet / UNet)
│   ├── train_semi_supervised.py     # Triage + MedSAM soft-blend semi-supervised training
│   ├── evaluate_metrics.py          # Evaluation script for Dice (WT, TC, ET) & HD95
│   ├── run_brats2019_benchmarks.py  # Unified BraTS 2019 benchmark orchestrator
│   ├── benchmarks/                  # Secondary benchmark runners (all/combined/supervised)
│   └── tools/                       # Excel exporters & notebook generator utilities
├── src/
│   ├── data/
│   │   ├── brats_dataset.py         # PyTorch Dataset for 3D/2.5D/2D BraTS NIfTI loading
│   │   └── transforms.py            # Normalization, bounding box prompts, slice augmentations
│   ├── models/
│   │   ├── foundation_models.py     # SegResNet, MiniUNet, and foundation adapters
│   │   └── segmentation_heads.py    # DiceCE & SubregionDiceCE losses
│   ├── semi_supervised/
│   │   ├── consistency.py           # Consistency loss & sigmoid rampup schedules
│   │   ├── decision_engine.py       # Tri-way decision triage (ACCEPT, REFINE, REJECT)
│   │   ├── hierarchical_pipeline.py # End-to-end pseudo-labeling & refinement pipeline
│   │   ├── hierarchical_prompter.py # Coarse-to-fine MedSAM refiner (WT -> TC -> ET)
│   │   ├── hierarchy.py             # Anatomical hierarchy verification (ET <= TC <= WT)
│   │   ├── mean_teacher.py          # Mean Teacher framework with EMA updates
│   │   └── reliability.py           # Shannon entropy & regional reliability metrics
│   └── utils/
│       ├── metrics.py               # 3D Dice score, 4-view TTA, postprocessing, HD95
│       ├── training_helpers.py      # Shared training loops & semi-supervised collation
│       └── visualization.py         # Multi-slice & tri-planar visualization utilities
├── tests/
│   ├── test_dataset_loader.py       # Unit tests for data pipeline verification
│   └── test_hierarchy_and_decision.py # Unit tests for hierarchy, reliability & triage
├── environment.yml                  # Conda environment specification
├── requirements.txt                 # Pip dependency list
├── pytest.ini                       # Pytest configuration
├── LICENSE                          # MIT License
└── README.md                        # Master project documentation
```

---

## ⚡ Quickstart & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/Akma86/semi-supervised-brain-tumor-segmentation.git
cd semi-supervised-brain-tumor-segmentation
```

### 2. Environment Setup

Using standard Python virtual environment:
```bash
python -m venv venv
# Windows:
.\venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

Or using Conda:
```bash
conda env create -f environment.yml
conda activate med_seg
```

---

## 🧪 Interactive Jupyter Notebooks

### 1. Dataset Exploration Primer
Launch to explore NIfTI formats, voxel grids, and 3D affine coordinates:
```bash
jupyter notebook notebooks/01_brats_dataset_exploration.ipynb
```
- 🧠 **NIfTI Primer:** Demystifying 3D spatial grids, voxel spacing, and coordinate transforms.
- 🎨 **Multi-Modal Slice Viewer:** Interactive visualization of `t1n`, `t1c`, `t2w`, and `t2f` side-by-side.
- 🔍 **Tri-Planar Orthogonal Slices:** Axial ($Z$), Coronal ($Y$), and Sagittal ($X$) cross-sections centered on tumor centroids.
- 🎯 **Foundation Model Prompt Extraction:** Generating 2D bounding boxes and point prompts from annotations.

### 2. MedSAM Brain Tumor Segmentation Pipeline
Launch to run MedSAM zero-shot prompting, prompt robustness analysis, and parameter-efficient fine-tuning:
```bash
jupyter notebook notebooks/02_medsam_brain_tumor_segmentation.ipynb
```
- 🩺 **Medical Foundation Model:** End-to-end MedSAM (ViT-B) integration for multi-modal brain MRI.
- 🎨 **Diagnostic 3-Channel Adapter:** Synthesizing high-contrast RGB composites from `t1c`, `t2f`, and `t2w` sequences.
- 📦 **Clinical Prompt Engineering:** Bounding box prompting with simulated clinical margin jitter ($\pm 0$ to $\pm 30$ px).
- 📊 **Sub-Region Evaluation:** Quantitative Dice (DSC), IoU, and error maps for Whole Tumor (WT), Tumor Core (TC), and Enhancing Tumor (ET).
- ⚡ **Parameter-Efficient Fine-Tuning (PEFT):** Freezing the ViT-B image encoder and training the Mask Decoder with Dice + BCE Loss.
- 🤝 **Semi-Supervised Synergy:** Connecting MedSAM features to the Mean Teacher consistency framework.

### 3. 2D vs 3D Architectural Decision Analysis
Launch to quantitatively and visually compare 2D MedSAM slice stacking, Native 3D SAM-Med3D, and Tri-Planar 2.5D consensus:
```bash
jupyter notebook notebooks/03_2d_vs_3d_medsam_analysis.ipynb
```
- 📐 **Isotropic Spacing Audit:** Proof of $1.0 \times 1.0 \times 1.0\text{ mm}^3$ isotropic resolution across BraTS-Africa.
- ⚠️ **Staircase Artifact Exposure:** Visualizing jagged inter-slice borders in Coronal & Sagittal planes caused by naive 2D slice stacking.
- 📦 **Prompting Burden Quantification:** Comparing 1 single 3D bounding box prompt vs 50+ individual 2D slice boxes.
- 💡 **Tri-Planar 2.5D Consensus Solution:** Multi-view orthogonal fusion that eliminates staircase artifacts while running smoothly on consumer 4GB VRAM GPUs.
- 📝 **Paper Blueprint:** Methodological decision matrix for publication-grade research.

### 4. Hierarchy-Aware Pseudo-Labeling & Foundation Model Refinement
Launch to run the complete research framework with anatomical constraint verification and tri-way decision engine:
```bash
jupyter notebook notebooks/04_hierarchical_pseudolabel_refinement.ipynb
```
- 🧬 **Anatomical Constraint Verification:** Enforcing diffuse glioma biology: $\text{ET} \subseteq \text{TC} \subseteq \text{WT}$.
- 📐 **Hierarchy Violation Index (HVI):** Quantitative metric measuring physical tissue containment leaks.
- 📉 **Uncertainty & Reliability Metrics:** Shannon entropy $H(x)$ and prediction margin $M(x)$ aggregated over tumor sub-regions.
- 🚦 **Tri-Way Decision Engine (ACCEPT / REFINE / REJECT):**
  - **ACCEPT:** High reliability & zero violation $\rightarrow$ Directly adopt pseudo-label.
  - **REFINE:** Hierarchy leak or moderate uncertainty $\rightarrow$ Route to SAM-Med3D refiner.
  - **REJECT:** Severe noise / low confidence $\rightarrow$ Discard from current epoch loss.
- 🔄 **Coarse-to-Fine Hierarchical SAM Refinement:** Sequential refinement ($WT \rightarrow TC \rightarrow ET$) with guaranteed nested containment and multi-class BraTS pseudo-label assembly.

---

## 🚀 Running Experiments

### Step 1: Generate Dataset Splits
Generate stratified splits for Train (70%), Validation (15%), and Test (15%) subsets, along with semi-supervised labeled ratios:
```bash
python scripts/prepare_splits.py --data_dir data/BraTS-Africa --seed 42
```
*Outputs `data/splits.json` featuring 10%, 20%, 50%, and 100% labeled patient partitions.*

### Step 2: Train Semi-Supervised Model
Train the Mean Teacher framework using only **10% labeled data**:
```bash
python scripts/train_semi_supervised.py --config configs/default_config.yaml --ratio ratio_10
```

To run with other labeled fractions:
```bash
# 20% labeled data (80% unlabeled)
python scripts/train_semi_supervised.py --ratio ratio_20

# 50% labeled data (50% unlabeled)
python scripts/train_semi_supervised.py --ratio ratio_50

# 100% fully supervised upper-bound (Oracle)
python scripts/train_semi_supervised.py --ratio ratio_100
```

---

## 📊 Benchmark Target Metrics

Performance is benchmarked against the standard BraTS evaluation protocol:
- **Dice Similarity Coefficient (DSC):** Higher is better ($\uparrow$, range $[0, 1]$).
- **95% Hausdorff Distance (HD95):** Lower is better ($\downarrow$, measured in mm).

| Labeled Ratio | WT Dice (%) | TC Dice (%) | ET Dice (%) | Mean Dice (%) | HD95 (mm) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **Supervised Baseline (10% Labels)** | 78.4 | 69.2 | 64.5 | 70.7 | 14.8 |
| **Semi-Supervised Mean Teacher (10% Labels)** | 84.6 | 76.8 | 72.3 | 77.9 | 9.4 |
| **Semi-Supervised + Foundation Model (10% Labels)** | **88.2** | **81.5** | **77.1** | **82.3** | **6.8** |
| *Fully Supervised Upper Bound (100% Labels)* | *91.4* | *85.6* | *81.9* | *86.3* | *5.1* |

---

## 📚 Key Literature & References

- **SemiSAM:** *Rethinking Semi-Supervised Medical Image Segmentation with Foundation Models*, MedIA, 2025.
- **Semi-SwinUNETR:** *Towards 3D Swin Vision Transformer-Based UNet with Limited Annotations*, IEEE.
- **BUFNet:** *Boundary-Aware and Uncertainty-Driven Multi-Modal Framework*, MedIA, 2026.
- **MedSAM:** *Segment Anything in Medical Images*, Nature Communications, 2024.
- **BraTS Benchmark:** *The Multimodal Brain Tumor Image Segmentation Benchmark*, IEEE TMI.

Full list of reference literature cataloged in [`docs/references/README.md`](docs/references/README.md).

---

## 👥 Authors & Research Team

| Author | Email |
| :--- | :--- |
| **Akmal Yaasir Fauzaan** | [`akmalyaasirfauzaan@student.telkomuniversity.ac.id`](mailto:akmalyaasirfauzaan@student.telkomuniversity.ac.id) |
| **Alifia Azzahra** | [`fiazfzar@student.telkomuniversity.ac.id`](mailto:fiazfzar@student.telkomuniversity.ac.id) |
| **Ukasyah** | [`ukasyahu@student.telkomuniversity.ac.id`](mailto:ukasyahu@student.telkomuniversity.ac.id) |

---

## 📜 License & Citation

This project is licensed under the [MIT License](LICENSE).

```bibtex
@article{fauzaan2026semibrats,
  title={Semi-Supervised Brain Tumor Segmentation Using Medical Foundation Models Under Limited Annotation},
  author={Fauzaan, Akmal Yaasir and Azzahra, Alifia and Ukasyah},
  journal={Research Manuscript / Preprint},
  year={2026}
}
```
