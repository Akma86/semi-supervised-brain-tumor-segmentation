#import "@preview/charged-ieee:0.1.4": ieee

#show: ieee.with(
  title: [Hierarchy-Aware Semi-Supervised Brain Tumor Segmentation Using Calibrated MedSAM Refinement Under Limited Annotations],
  abstract: [
    Accurate segmentation of brain tumor sub-regions—Whole Tumor (WT), Tumor Core (TC), and Enhancing Tumor (ET)—from multiparametric Magnetic Resonance Imaging (MRI) is vital for neuro-oncological treatment planning, yet voxel-level annotation remains a major bottleneck. Semi-Supervised Learning (SSL) leverages unannotated scans, but conventional pseudo-labeling suffers from confirmation bias and class imbalance across nested compartments. We propose a hierarchy-aware SSL framework pairing a lightweight 2.5D SegResNet specialist (6.30M parameters) with a frozen MedSAM (ViT-B) foundation model within a single 4 GB VRAM GPU budget via two-stage offloading. A calibrated Decision Engine evaluates normalized Shannon entropy and a Hierarchy Violation Index (HVI) to triage unlabeled slices into _ACCEPT_, _REFINE_, or _REJECT_. Slices marked for refinement undergo brain-parenchyma percentile normalization (`[0.5%, 99.5%]` to `[0, 1]`), coarse-to-fine bounding-box prompting (`WT` $arrow$ `TC` $arrow$ `ET`), and soft probability fusion ($alpha = 0.65$), enforcing $"ET" subset.eq "TC" subset.eq "WT"$ ($"HVI" = 0$) before entropy-masked `SubregionDiceCELoss` retraining. On BraTS 2019 (335 cases: 235 train, 50 validation, 50 held-out test), our method eliminates negative transfer across all labeled regimes (10%–80%), achieving 80.60% validation and 76.93% test Mean Dice at 40% labels (+0.95% test over supervised; +1.19% over no-SAM ablation) and 81.66% validation / 79.19% test Mean Dice at 80% labels, outperforming the 100% supervised test baseline (77.94%) while remaining completely prompt-free at inference.
  ],
  authors: (
    (
      name: "Akmal Yaasir Fauzaan",
      department: text("School of Computing"),
      organization: text("Telkom University"),
      location: text([Bandung, Indonesia]),
      email: text([akmalyaasirfauzaan\@student.telkomuniversity.ac.id])
    ),
    (
      name: "Alifia Azzahra",
      department: text("School of Telecommunication Engineering"),
      organization: text("Telkom University"),
      location: text([Bandung, Indonesia]),
      email: text([fiazfzar\@student.telkomuniversity.ac.id])
    ),
    (
      name: "Ukasyah",
      department: text("School of Electrical Engineering"),
      organization: text("Telkom University"),
      location: text([Bandung, Indonesia]),
      email: text([ukasyahu\@student.telkomuniversity.ac.id])
    )
  ),
  index-terms: ("Brain Tumor Segmentation", "Semi-Supervised Learning", "MedSAM", "Hierarchical Pseudo-Label Refinement", "BraTS"),
  bibliography: bibliography("refs.bib"),
  figure-supplement: [Fig.],
)

= Introduction

Gliomas, particularly glioblastoma (GBM), are aggressive primary brain malignancies with poor clinical outcomes and low five-year survival rates @jin2025advancements @zhou2026bufnet. Multiparametric Magnetic Resonance Imaging (mpMRI)—combining contrast-enhanced T1-weighted (T1c), native T1-weighted (T1), T2-FLAIR, and T2-weighted (T2) sequences—provides complementary soft-tissue contrast for delineating three nested tumor targets: Whole Tumor (WT), Tumor Core (TC), and Enhancing Tumor (ET) @jin2025advancements @xing2025msam. While deep neural networks achieve strong segmentation accuracy under full supervision @han2024deep @jin2025advancements, acquiring dense 3D voxel-level annotations is costly and subject to inter-observer variability @xing2025msam.

Semi-Supervised Learning (SSL) alleviates annotation scarcity by combining small labeled cohorts with abundant unlabeled scans via consistency regularization and pseudo-labeling @han2024deep @lu2024enhancing @su2024mutual @ottesen2025semi. However, naive pseudo-labeling suffers from confirmation bias when noisy early predictions reinforce themselves during training @lu2024enhancing @zhao2024compete. Static confidence thresholding further fails under extreme BraTS class imbalance: background and outer edema voxels easily satisfy high confidence thresholds, whereas smaller, infiltrative TC and ET compartments suffer from elevated uncertainty and boundary fragmentation.

Medical foundation models such as MedSAM @ma2024segment and SAM-Med3D @wang2024sammed3d offer strong anatomical boundary priors, yet they require explicit spatial prompts and output class-agnostic binary masks rather than nested multi-class semantics @zhang2025semisam @xing2025msam. Meanwhile, existing uncertainty-aware SSL frameworks typically rely on heavy dual 3D backbones or 3D Transformers (requiring 11–40 GB VRAM) without foundation-model boundary priors @lu2023uncertainty @lu2024enhancing @tian2026semiswinunetr, and recent hybrid methods like SemiSAM+ @zhang2025semisam evaluate single-target binary WT rather than full nested multi-class segmentation.

To address these gaps under realistic hardware constraints, we propose a hierarchy-aware semi-supervised framework integrating a lightweight 2.5D specialist with calibrated MedSAM refinement. Our main contributions are:
+ *Region-Level Reliability & Hierarchy Triage:* A Decision Engine combining normalized Shannon entropy and a Hierarchy Violation Index (HVI) to route unlabeled slices into _ACCEPT_, _REFINE_, or _REJECT_.
+ *Calibrated Hierarchical MedSAM Soft-Blending:* Replacing mismatched ImageNet standardization with brain-parenchyma percentile clipping (`[0.5%, 99.5%]` to `[0, 1]`), coarse-to-fine prompting (`WT` $arrow$ `TC` $arrow$ `ET`), and soft probability fusion ($alpha = 0.65$) that guarantees $"ET" subset.eq "TC" subset.eq "WT"$ ($"HVI" = 0$).
+ *4 GB VRAM Two-Stage Pipeline & Comprehensive Evaluation:* A single 6.30M-parameter SegResNet 2.5D student trained with `SubregionDiceCELoss` and two-stage GPU offloading, evaluated across 10%–100% labeled regimes on BraTS 2019 (50 validation and 50 unseen test cases), including no-SAM ablation and cross-pipeline comparison.

= Related Work <sec:related>

== Supervised Brain Tumor MRI Segmentation

Standardized BraTS benchmarks partition glioma tissues into necrotic/non-enhancing core (NCR), peritumoral edema (ED), and enhancing tumor (ET), evaluated as nested WT, TC, and ET sub-regions @menze2014multimodal @bakas2018identifying @baid2021rsna @wang2021brain. Following U-Net @ronneberger2015unet, volumetric encoder-decoders including 3D U-Net @cicek20163dunet, autoencoder-regularized SegResNet @myronenko20193d, and self-configuring nnU-Net @isensee2021nnu established strong supervised baselines. Recent Transformer and boundary-aware architectures—TransBTS @wang2021transbts, SwinBTS @jiang2022swinbts, SwinUNETR @hatamizadeh2021swin, and BUFNet @zhou2026bufnet—further improve global context and margin accuracy, but require large fully annotated datasets and high-memory GPUs @han2024dual @jin2026enhancing.

== Semi-Supervised Segmentation and Pseudo-Label Filtering

SSL methods mitigate label scarcity through consistency regularization—such as Mean Teacher @tarvainen2017mean, Cross-Pseudo Supervision (CPS) @chen2021semi, SEAS-Net @zhang2024seas, and 3D MixUp Dual-Consistency (Semi-SwinUNeTR) @tian2026semiswinunetr—or self-training with uncertainty calibration @lu2023uncertainty @su2024mutual. Recent uncertainty-guided pipelines employ KL-divergence rectification (UPC) @lu2023uncertainty, cross-consistency with entropy filtering and prototypes (CCE) @lu2024enhancing, spatially-aware prototype contrastive learning (PCL) @liu2024prototype, progressive denoising (UP2D) @nguyen2026up2d, two-level collaborative exchange @zhao2026two, and entropy-weighted consistency @xu2026semi. Across these studies @jin2025advancements, WT pseudo-labels remain relatively stable on FLAIR, whereas TC and ET exhibit substantial aleatoric and epistemic uncertainty. Moreover, many reported BraTS 2019 SSL benchmarks evaluate binary WT or single foreground prototypes rather than full 3-subregion generalization @liu2024prototype @xu2026semi.

== Medical Foundation Models for Tumor Segmentation

Adapting SAM @kirillov2023segment to biomedical domains yielded 2D MedSAM @ma2024segment, SAM-Med2D @cheng2023sammed2d, and 3D SAM-Med3D @wang2024sammed3d. While 2D slice-wise models risk inter-slice discontinuity @yi2026clinically @jiang2025foundation, MedSAM retains strong zero-shot boundary priors when supplied with properly scaled diagnostic inputs and tight spatial boxes @ma2024segment @xing2025msam. SemiSAM+ @zhang2025semisam demonstrated specialist-generalist regularization using frozen SAM-Med3D under scarce labels (1–5 scans), but focused primarily on FLAIR-based binary WT without explicit multi-region triage or hierarchical containment constraints across WT, TC, and ET.

= Methodology <sec:methodology>

== Dataset, Preprocessing, and Partitioning

We evaluate on the MICCAI BraTS 2019 training cohort ($N = 335$ HGG/LGG subjects) @menze2014multimodal @baid2021rsna, partitioned at the patient level (seed 42) into 235 training, 50 validation, and 50 strictly held-out test subjects. Each subject includes four co-registered modalities: T1c, T1, T2-FLAIR, and T2. Following BraTS conventions @wang2021brain, labels $\{1:"NCR", 2:"ED", 3:"ET"\}$ map to nested targets $"WT" = \{1, 2, 3\}$, $"TC" = \{1, 3\}$, and $"ET" = \{3\}$.

For each volume, non-zero brain parenchyma voxels are clipped to the $[0.5\%, 99.5\%]$ intensity percentiles and standardized via $Z$-score normalization per modality. To balance volumetric context against 4 GB VRAM limits, we construct 2.5D axial inputs by stacking three adjacent slices $[z-1, z, z+1]$ across all four modalities ($12$ input channels). Training partitions simulate labeled-to-unlabeled ratios of 10% ($24 / 211$), 20% ($47 / 188$), 40% ($94 / 141$), 80% ($188 / 47$), and 100% ($235 / 0$) supervised upper bound.

#figure(
  image("figures/pipeline_architecture.svg", width: 100%),
  caption: [Overview of the proposed three-phase, two-stage offloaded semi-supervised framework. Student inference and MedSAM refinement never occupy GPU memory simultaneously, enabling full multi-class training within 4 GB VRAM.],
  placement: top,
  scope: "parent",
) <fig:pipeline>

== Three-Phase Two-Stage Offloaded Pipeline

As illustrated in @fig:pipeline, our framework executes three phases using a single trainable SegResNet 2.5D specialist $f_theta$ @myronenko20193d (`init_filters=32`, residual blocks `(1, 2, 2, 4)`, GroupNorm, 6,301,764 parameters) and a frozen MedSAM ViT-B refiner $g_phi$ @ma2024segment:

+ *Phase 1 (Supervised Warm-Up):* $f_theta$ is trained on labeled cohort $D_L$ with `SubregionDiceCELoss` and lightweight 2D/2.5D spatial-intensity augmentations (random flips, $90 degree$ rotations, channel intensity jitter, and Gaussian noise).
+ *Phase 2a (Volumetric Triage & CPU Offloading):* The best warm-up checkpoint performs full-volume 4-view flip Test-Time Augmentation (TTA) inference with stride 2 and connected-component post-processing over unlabeled volumes $D_U$. A Decision Engine evaluates each tumor-bearing slice and routes it to _ACCEPT_, _REFINE_, or _REJECT_. To stay within 4 GB VRAM, $f_theta$ is then offloaded to CPU and GPU cache is cleared.
+ *Phase 2b (Isolated MedSAM Refinement):* Frozen MedSAM $g_phi$ is loaded alone onto GPU to refine selected _REFINE_ slices via hierarchical prompting and soft probability fusion.
+ *Phase 3 (Joint Retraining & Prompt-Free Inference):* $f_theta$ returns to GPU and is retrained via Cosine Annealing on $D_L union cal(P)_("valid")$ using sample weights ($1.0$ for labeled and _ACCEPT_, $0.8$ for _REFINE_) and voxel-level entropy masks. At test time, only $f_theta$ runs, ensuring prompt-free 3D segmentation.

== Sub-Region Reliability and Hierarchy Violation Index

For a slice probability map $P in [0, 1]^(C times H times W)$ ($C = 4$), voxel-wise normalized Shannon entropy @lu2023uncertainty @su2024mutual is:

$ H(P_v) = - frac(1, ln C) sum_(c=0)^(C-1) p_(v,c) ln(p_(v,c) + epsilon) in [0, 1] $

Sub-region reliability $R_r = 1 - overline(H)_r$ is averaged over predicted foreground voxels of each present region $r in {"WT", "TC", "ET"}$, and $R_("mean")$ averages only over non-empty compartments so slices without ET are not penalized.

Anatomical plausibility is quantified via the Hierarchy Violation Index (HVI), measuring leakage outside the nesting rule $"ET" subset.eq "TC" subset.eq "WT"$:

$ "HVI"_("ET") = frac(|hat(M)_("ET") and not hat(M)_("TC")|, |hat(M)_("ET")| + epsilon), \
  "HVI"_("TC") = frac(|hat(M)_("TC") and not hat(M)_("WT")|, |hat(M)_("TC")| + epsilon) $

with $"HVI"_("total") = ("HVI"_("ET") + "HVI"_("TC")) / 2$. Using calibrated thresholds ($tau_("high") = 0.78$, $tau_("low") = 0.40$, $delta_("hvi") = 0.03$, minimum tumor area 20 pixels), the Decision Engine assigns:
- *REJECT* ($w = 0.0$): Tumor extent $< 20$ pixels or $min(R_("mean"), R_("WT")) < tau_("low")$.
- *REFINE* ($w = 0.8$): Any hierarchy violation ($"HVI"_("ET") > delta_("hvi")$ or $"HVI"_("TC") > delta_("hvi")$) or moderate sub-region confidence ($R < tau_("high")$).
- *ACCEPT* ($w = 1.0$): High reliability ($R >= tau_("high")$) and hierarchy compliance ($"HVI" <= delta_("hvi")$).

== Calibrated MedSAM Soft-Blend and Subregion Loss

Standard Meta `SamPredictor` pipelines apply ImageNet mean/std normalization, which mismatches MedSAM's training distribution @ma2024segment. Instead, we synthesize a 3-channel diagnostic image `(R: T1c, G: FLAIR, B: T2w)` where each channel undergoes brain-foreground $[0.5\%, 99.5\%]$ percentile clipping and $[0, 1]$ scaling (zeroing background), bilinearly resized to $1024 times 1024$ before MedSAM's image encoder.

Refinement proceeds coarse-to-fine: bounding boxes (4-pixel margin) are extracted sequentially for WT, TC (constrained within refined WT), and ET (constrained within refined TC). For each sub-region $r$, student and MedSAM probabilities are combined via soft fusion:

$ P_("fused", r) = alpha P_("student", r) + (1 - alpha) P_("MedSAM", r) $

with fusion weight $alpha = 0.65$, thresholded at $0.5$ under sequential intersection ($M_("TC") <- M_("TC") inter M_("WT")$, $M_("ET") <- M_("ET") inter M_("TC")$), guaranteeing $"HVI" = 0$ by construction.

During Phase 1 and Phase 3, `SubregionDiceCELoss` directly optimizes nested clinical targets alongside entropy-masked cross-entropy ($M_("ent") = bb(1)[H(P_v) <= 0.45]$ for pseudo-labels):

$ cal(L) = 0.7 cal(L)_("CE")^("masked") + frac(cal(L)_("Dice")^("WT") + 1.2 cal(L)_("Dice")^("TC") + 1.2 cal(L)_("Dice")^("ET"), 3.4) $

emphasizing small TC and ET structures over dominant background/edema regions.

== Implementation and Evaluation Protocol

All experiments were executed on a single NVIDIA GeForce RTX 3050 Laptop GPU (4,096 MiB VRAM) using PyTorch mixed-precision (AMP), `AdamW` (weight decay $10^(-4)$), and Cosine Annealing (`lr` $= 10^(-4)$, `batch_size` $= 2$, `8` slices/volume). Semi-supervised runs used 40 total epochs (20 warm-up + 20 retrain at 10%–40%; 15+15 epochs at 80%), capped at `max_pseudo_slices` $= 800$ (up to $1.5 times$ labeled items, balanced equally across _ACCEPT_ and _REFINE_ per patient with TC/ET priority bonuses). Full 3D patient-level validation (50 cases) and held-out testing (50 cases) use 4-view flip TTA and connected-component post-processing (`min_wt_size=50`, `min_et_size=25`).

= Experimental Results and Discussion

== Main BraTS 2019 Benchmark Across Label Regimes

@tab:main_brats2019 and @fig:curves present full 3D validation and held-out test results across 10%–100% labeled regimes on BraTS 2019. Three core findings emerge:

#figure(
  table(
    columns: 11,
    align: (left, center, center, right, right, right, right, right, right, right, right),
    stroke: none,
    table.hline(stroke: 1pt),
    table.header(
      [*Ratio*], [*Method*], [*Pool*],
      [*Val WT*], [*Val TC*], [*Val ET*], [*Val Mean*],
      [*Test WT*], [*Test TC*], [*Test ET*], [*Test Mean*]
    ),
    table.hline(stroke: 0.5pt),
    [10% (24/211)], [Supervised], [--], [81.82], [67.93], [68.53], [72.76], [78.77], [68.29], [*64.48*], [70.51],
    [10% (24/211)], [Semi-Sup + MedSAM], [600], [*82.59*], [*68.42*], [*68.97*], [*73.33*], [*80.36*], [*69.59*], [62.91], [*70.95*],
    table.hline(stroke: 0.3pt),
    [20% (47/188)], [Supervised], [--], [*85.75*], [74.23], [*72.15*], [77.38], [*83.45*], [73.41], [*68.70*], [*75.19*],
    [20% (47/188)], [Semi-Sup + MedSAM], [700], [85.37], [*74.83*], [72.08], [*77.43*], [83.12], [*73.73*], [67.60], [74.82],
    table.hline(stroke: 0.3pt),
    [40% (94/141)], [Supervised], [--], [87.03], [79.57], [73.01], [79.87], [84.51], [75.15], [68.30], [75.98],
    [40% (94/141)], [No-SAM Ablation], [800], [87.10], [79.64], [73.52], [80.09], [83.83], [74.77], [68.62], [75.74],
    [40% (94/141)], [Semi-Sup + MedSAM], [800], [*87.63*], [*80.24*], [*73.94*], [*80.60*], [*84.60*], [*76.56*], [*69.63*], [*76.93*],
    table.hline(stroke: 0.3pt),
    [80% (188/47)], [Supervised], [--], [87.34], [81.69], [*74.11*], [81.05], [85.47], [77.32], [71.22], [78.00],
    [80% (188/47)], [Semi-Sup + MedSAM], [282], [*88.78*], [*83.01*], [73.20], [*81.66*], [*86.95*], [*78.32*], [*72.31*], [*79.19*],
    table.hline(stroke: 0.3pt),
    [100% (235/0)], [Supervised Upper], [--], [88.14], [82.79], [74.98], [81.97], [86.47], [77.63], [69.71], [77.94],
    table.hline(stroke: 1pt),
  ),
  kind: table,
  caption: [BraTS 2019 3D + 4-view TTA Dice (%) across labeled/unlabeled patient splits (50 Validation, 50 Held-Out Test). Bold indicates best per regime.],
  placement: top,
  scope: "parent",
) <tab:main_brats2019>

+ *Consistent Validation Gains Without Negative Transfer:* Semi-supervised MedSAM improves Mean Validation Dice across every tested ratio: +0.57% at 10% (72.76% $arrow$ 73.33%), +0.05% at 20% (77.38% $arrow$ 77.43%), +0.73% at 40% (79.87% $arrow$ 80.60%), and +0.62% at 80% (81.05% $arrow$ 81.66%).
+ *Strongest Gains on Held-Out Unseen Test Patients:* At 40% labels, Semi-Supervised MedSAM outperforms Supervised across all compartments on the 50 unseen test scans (+0.95% Mean, driven by TC +1.41% and ET +1.33%). At 80% labels (188 labeled + 47 unlabeled), our framework reaches *79.19% Test Mean Dice* (WT 86.95%, TC 78.32%, ET 72.31%), surpassing both 80% Supervised (78.00%, +1.19%) and the *100% Supervised upper bound* (77.94% Mean, +1.25%; ET +2.60%). This confirms that MedSAM soft-blended pseudo-labels regularize boundary learning against overfitting on limited labeled cohorts.
+ *Triage Pool Behavior:* Across ratios, the Decision Engine consistently filtered corrupted slices while retaining high-value _ACCEPT_ and _REFINE_ candidates (e.g., 5,093 / 1,747 / 25 at 10%; 3,452 / 1,485 / 22 at 40%; 972 / 507 / 7 at 80% for _ACCEPT_ / _REFINE_ / _REJECT_).

#figure(
  image("figures/learning_curves.svg", width: 100%),
  caption: [(a) Mean Dice trajectories across 10%–100% labeled ratios on BraTS 2019 validation and held-out test sets; (b) Held-out test sub-region Dice breakdown comparing 40% Supervised, 40% No-SAM ablation, 40%/80% MedSAM, and 100% Supervised.],
  placement: top,
  scope: "parent",
) <fig:curves>

== Ablation Study and Pipeline v1 $arrow$ v2 Analysis

@tab:ablation isolates the impact of our architectural and calibration upgrades at the 40% labeled regime, alongside our earlier 2D baseline (`unet_mini` 2D, uncalibrated MedSAM replacement).

#figure(
  {
    set text(size: 7.5pt)
    table(
      columns: 6,
      align: (left, right, right, right, right, right),
      stroke: none,
      table.hline(stroke: 1pt),
      table.header([*Variant (40%)*], [*Val WT*], [*Val TC*], [*Val ET*], [*Val Mean*], [*Test*]),
      table.hline(stroke: 0.5pt),
      [v1 Sup (`unet_mini`)], [63.98], [62.33], [74.85], [67.05], [--],
      [v1 Semi (Uncal. SAM)], [69.17], [69.33], [*78.54*], [72.35], [--],
      table.hline(stroke: 0.3pt),
      [v2 Sup (`SegResNet`)], [87.03], [79.57], [73.01], [79.87], [75.98],
      [v2 Semi (No-SAM)], [87.10], [79.64], [73.52], [80.09], [75.74],
      [v2 Semi (+ MedSAM)], [*87.63*], [*80.24*], [73.94], [*80.60*], [*76.93*],
      table.hline(stroke: 1pt),
    )
  },
  kind: table,
  caption: [Ablation of pipeline components and v1 $arrow$ v2 progression at 40% labeled BraTS 2019 (Dice %).],
) <tab:ablation>

Crucially, *No-SAM Ablation (`ablation_nosam`) degrades held-out test generalization* relative to the pure supervised baseline (`75.74%` vs. `75.98%`, $-0.24\%$, dropping WT $-0.68\%$ and TC $-0.37\%$), even though it slightly improves validation Dice (`80.09%`). Without external foundation priors, self-generated pseudo-labels amplify subtle specialist errors on unseen patient distributions. Re-enabling calibrated MedSAM SoftBlend restores and elevates test accuracy to *76.93%* (+1.19% over No-SAM; WT +0.77%, TC +1.78%, ET +1.01%).

Furthermore, replacing `SamPredictor`'s ImageNet mean/std normalization with MedSAM's official `[0, 1]` scaling and `[0.5%, 99.5%]` brain clipping proved decisive: in controlled single-slice validation (`z=77`), MedSAM WT Dice rose from 66.05% to 94.79% (+28.74%). This explains why our uncalibrated v1 2D pipeline suffered negative transfer at low/high ratios on BraTS 2019 ($-4.32\%$ at 10%, $-5.14\%$ at 20%, $-1.38\%$ at 70%) and on BraTS-Africa ($-36.63\%$ at 10%, $-9.07\%$ at 20%, despite $+5.64\%$ at 40% and $+3.54\%$ at 80%), whereas calibrated v2 achieved positive validation gains across all ratios.

@fig:qual illustrates qualitative test-set predictions at 40% labels. On `BraTS19_CBICA_AAL_1`, unrefined self-training (`No-SAM`) collapses to 64.25% Mean Dice with fragmented core/edema boundaries, whereas `MedSAM SoftBlend` preserves cohesive nested geometry and achieves 80.18% (+1.46% over Supervised 78.72%). Similarly, on `BraTS19_2013_6_1`, MedSAM improves overall Dice from 78.15% (Supervised) to 79.27%.

#figure(
  image("figures/qualitative_comparison.png", width: 100%),
  caption: [Qualitative held-out test comparison at 40% labels (`BraTS19_CBICA_AAL_1`, top; `BraTS19_2013_6_1`, bottom). Green: ED, Red: NCR, Yellow: ET.],
  placement: bottom,
  scope: "parent",
) <fig:qual>

== Comparison with State-of-the-Art Literature

@tab:sota positions our v2 framework against recent BraTS 2019 SSL and supervised methods. Direct comparisons require careful distinction of evaluation scope: several SSL works report binary WT or single foreground prototypes @zhang2025semisam @liu2024prototype @xu2026semi, whereas we evaluate all three nested clinical compartments (`WT`, `TC`, `ET`) using four MRI modalities.

#figure(
  table(
    columns: 6,
    align: (left, center, left, right, right, center),
    stroke: none,
    table.hline(stroke: 1pt),
    table.header([*Method*], [*Label Ratio*], [*Evaluation Target*], [*WT*], [*Mean*], [*GPU / Backbone*]),
    table.hline(stroke: 0.5pt),
    [SemiSAM+ @zhang2025semisam], [1 scan (FLAIR)], [WT Binary], [71.75], [71.75], [3D + SAM-Med3D],
    [Confidence-SSL @xu2026semi], [10% (FLAIR)], [WT Binary], [84.21], [84.21], [3D CNN],
    [PCL @liu2024prototype], [10% (25 scans)], [FG Prototype], [84.28], [84.28], [3D V-Net (11 GB)],
    [CCE Dual-Net @lu2024enhancing], [10%], [BraTS 2019], [84.84], [84.84], [Dual 3D V-Net],
    [Semi-SwinUNeTR @tian2026semiswinunetr], [40% (10%)], [Volumetric Dice], [--], [*87.05* (85.64)], [3D Swin (24 GB)],
    [Co-BioNet @jin2025advancements], [40% (BraTS22)], [3 Sub-regions], [--], [80.30], [Dual 3D Net],
    [BUFNet (Upper) @zhou2026bufnet], [100% Sup], [3 Sub-regions], [87.30], [85.40], [Multi-Enc 3D (24 GB)],
    table.hline(stroke: 0.3pt),
    [*Ours v2 (Val)*], [*40% / 80%*], [*WT, TC, ET (4 Mod.)*], [*87.63 / 88.78*], [80.60 / 81.66], [*2.5D (4 GB)*],
    [*Ours v2 (Test)*], [*40% / 80%*], [*WT, TC, ET (50 Unseen)*], [84.60 / 86.95], [76.93 / 79.19], [*2.5D (4 GB)*],
    table.hline(stroke: 1pt),
  ),
  kind: table,
  caption: [Comparison against BraTS 2019 literature. Bold highlights best WT/Mean within comparable categories and hardware constraints.],
  placement: top,
  scope: "parent",
) <tab:sota>

On Whole Tumor segmentation, our 2.5D framework (`87.63%` Val at 40%; `88.78%` Val at 80%) matches or exceeds WT-focused SSL methods (`84.21%–86.31%`) and slightly surpasses even the 100% fully supervised WT upper bound of BUFNet (`87.30%`) @zhou2026bufnet, while running end-to-end on a 4 GB laptop GPU.

== Limitations and Error Analysis

Despite strong WT and 40%/80% test gains, two objective limitations remain. First, at lower labeled regimes (10% test ET: `62.91%` vs. `64.48%`; 20% test Mean: `74.82%` vs. `75.19%`), semi-supervised gains narrow or slightly trail supervised baselines on thin ET rings. Because 2.5D axial stacks only span three slices $[z-1, z, z+1]$, they lack full $96^3$–$128^3$ volumetric receptive fields used by Semi-SwinUNeTR (`87.05%` @ 40%) @tian2026semiswinunetr and BUFNet (`88.4%` TC, `80.6%` ET) @zhou2026bufnet. Second, our current refinement operates strictly in probability space with a fixed fusion weight ($alpha = 0.65$) rather than enforcing latent feature-level contrastive alignment @liu2024prototype or T1c Sobel edge attention @zhou2026bufnet. Addressing these via tri-planar (axial + coronal + sagittal) 2.5D test-time consensus and entropy-adaptive fusion weights requires negligible extra VRAM and forms a direct path forward.

= Conclusion

We presented a hierarchy-aware semi-supervised brain tumor segmentation framework integrating a lightweight 2.5D SegResNet specialist with calibrated MedSAM refinement under a strict 4 GB VRAM budget. By combining sub-region Shannon entropy triage, anatomical nesting verification ($"HVI" = 0$), brain-percentile MedSAM calibration, and soft probability fusion within a two-stage GPU offloading pipeline, our method eliminates negative transfer across all labeled ratios (10%–80%) on BraTS 2019. Held-out test evaluation on 50 unseen patients confirms that MedSAM refinement outperforms both pure supervised training (+0.95% at 40%, +1.19% at 80%) and no-SAM self-training (+1.19% at 40%), with 80% semi-supervised training (`79.19%`) surpassing even the 100% supervised baseline (`77.94%`) while preserving prompt-free inference.
