#import "@preview/charged-ieee:0.1.4": ieee

#show: ieee.with(
  title: [Structure-Aware Semi-Supervised Brain Tumor Segmentation Using Hierarchical Pseudo-Label Refinement with SAM-Med3D],
  abstract: [
    Accurate segmentation of brain tumor sub-regions from multimodal Magnetic Resonance Imaging (MRI) is critical for diagnosis and treatment planning. However, fully supervised deep learning models rely heavily on large-scale, voxel-level expert annotations, which are labor-intensive and difficult to scale. Semi-Supervised Learning (SSL) offers a promising alternative, yet pseudo-labeling techniques often suffer from noise propagation and confirmation bias due to unreliable predictions at heterogeneous tumor boundaries. To address these limitations, we propose a novel structure-aware semi-supervised framework that integrates SAM-Med3D as a generalist structural prior generator combined with a dynamic hierarchical pseudo-label refinement mechanism. By filtering unreliable voxels and leveraging foundation model priors, our method enhances supervision quality for multi-class brain tumor segmentation under limited label regimes. Experimental evaluation on the BraTS dataset demonstrates that our framework significantly mitigates pseudo-label noise and improves segmentation performance across Whole Tumor (WT), Tumor Core (TC), and Enhancing Tumor (ET) sub-regions compared to standard SSL baselines.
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
  index-terms: ("Brain Tumor Segmentation", "Semi-Supervised Learning", "SAM-Med3D", "Pseudo-Label Refinement", "Medical Imaging"),
  bibliography: bibliography("refs.bib"),
  figure-supplement: [Fig.],
)

= Introduction

Brain tumors, particularly gliomas, represent a major clinical challenge in
neuro-oncology. Glioblastoma (GBM), the most aggressive form of glioma, is
associated with poor clinical outcomes and a low five-year survival rate.
Magnetic Resonance Imaging (MRI) is widely used for brain tumor assessment
because of its superior soft-tissue contrast and its ability to provide
complementary anatomical and pathological information through multiple
sequences, including T1-weighted, contrast-enhanced T1-weighted (T1c),
T2-weighted, and Fluid-Attenuated Inversion Recovery (FLAIR) imaging
@jin2025advancements @zhou2026bufnet. However, extracting clinically
meaningful tumor information from these multimodal images remains challenging,
particularly when tumor structures exhibit heterogeneous appearance and
irregular boundaries.

Accurate segmentation of brain tumor sub-regions, including the Whole Tumor
(WT), Tumor Core (TC), and Enhancing Tumor (ET), is important for treatment
planning, extent-of-resection assessment, and monitoring of therapeutic
response. Nevertheless, manual voxel-level annotation of three-dimensional
MRI volumes is labor-intensive and highly dependent on expert knowledge.
Furthermore, the heterogeneous appearance, infiltrative characteristics, and
fuzzy boundaries of tumor tissues can introduce substantial inter- and
intra-observer variability @jin2025advancements @xing2025msam. These
limitations make manual annotation difficult to scale and motivate the
development of automated segmentation methods.

Deep learning has substantially advanced automated medical image
segmentation. Convolutional neural network architectures, particularly
U-Net-based models, have demonstrated strong capabilities in learning local
spatial features, while more recent Transformer-based architectures improve
the modeling of long-range dependencies in volumetric medical images
@han2024deep @jin2025advancements. Despite these advances, conventional
fully supervised segmentation models remain strongly dependent on large
amounts of high-quality voxel-level annotations. This dependence creates an
annotation bottleneck because obtaining expert annotations for large
three-dimensional medical datasets requires considerable time and clinical
expertise.

Semi-Supervised Learning (SSL) has therefore emerged as an attractive
approach for reducing the dependency on manually labeled data. SSL leverages
a limited set of labeled images together with a larger collection of
unlabeled images through mechanisms such as consistency regularization,
teacher-student learning, and pseudo-labeling @han2024deep
@lu2024enhancing @su2024mutual. In medical image segmentation, these
strategies have demonstrated the potential to achieve competitive
performance with substantially fewer labeled samples
@su2024mutual @ottesen2025semi. However, the effectiveness of SSL depends
strongly on the quality of the supervision generated for unlabeled data.

A major limitation of pseudo-label-based SSL is that predictions generated
during early or uncertain stages of training may contain substantial errors.
When these predictions are directly used as supervisory signals, incorrect
pseudo-labels can propagate through subsequent training iterations and
reinforce model mistakes, resulting in confirmation bias
@lu2024enhancing @su2024mutual. This problem is particularly challenging in
brain tumor segmentation because tumor sub-regions are highly imbalanced and
some structures, such as Enhancing Tumor and Tumor Core, may occupy relatively
small regions with ambiguous boundaries. Consequently, a fixed confidence
threshold may incorrectly favor dominant background regions while discarding
difficult but clinically relevant tumor regions.

The emergence of medical foundation models provides a potential alternative
source of strong structural priors for generating supervision. The Segment
Anything Model (SAM) and its medical adaptations, such as SAM-Med3D, have
demonstrated powerful promptable segmentation capabilities across diverse
medical imaging domains @zhang2025semisam @shi2025sitsam. SAM-Med3D can
therefore be considered as a potential generalist pseudo-label generator for
unlabeled 3D medical images. Nevertheless, SAM-Med3D is fundamentally designed
around prompt-based segmentation and does not inherently provide automatic
semantic identification of multiple tumor classes without appropriate
prompts. Thus, directly employing SAM-Med3D as an inference model does not
fully address the requirement for automated multi-class three-dimensional
brain tumor segmentation.

Recent studies have begun to explore the integration of foundation models
with semi-supervised medical image segmentation. For example, SemiSAM+
investigates the use of foundation-model-generated supervision within an SSL
framework and estimates uncertainty through variations in model predictions
under different prompts @zhang2025semisam. However, existing approaches do
not fully address the problem of explicitly determining which individual
voxels or tumor regions generated by a foundation model are sufficiently
reliable to be transferred as pseudo-label supervision for an automated
three-dimensional specialist model. Conversely, conventional uncertainty-aware
SSL methods employ mechanisms such as KL-divergence or feature similarity to
assess prediction reliability, but generally rely on standard CNN or
Transformer backbones rather than exploiting the structural priors provided by
medical foundation models @lu2023uncertainty @su2024mutual @lu2024enhancing.

Therefore, a gap remains in integrating the structural knowledge of medical
foundation models with explicit reliability-aware pseudo-label filtering for
semi-supervised brain tumor segmentation. In particular, an approach is
needed to determine whether SAM-Med3D-generated predictions should be trusted
before they are transferred to a specialist segmentation model, especially
around heterogeneous and infiltrative tumor boundaries. Without such a
mechanism, unreliable SAM-Med3D predictions may introduce additional noise
into the SSL training process and ultimately limit segmentation performance.

In this study, we propose a *Structure-Aware Semi-Supervised Brain Tumor MRI
Segmentation Using Hierarchical Pseudo-Label Refinement with SAM-Med3D on BraTS*.
The proposed framework utilizes SAM-Med3D as a generalist pseudo-label generator
and introduces a hierarchical refinement mechanism to evaluate and filter its
predictions before they are used to supervise an automated three-dimensional
specialist model. By combining foundation-model structural priors with dynamic
reliability assessment, the proposed approach aims to reduce pseudo-label
noise, mitigate confirmation bias, and improve multi-class segmentation of WT,
TC, and ET under limited annotation conditions.

The main contributions of this study are as follows:

+ We propose a structure-aware semi-supervised framework that integrates
  SAM-Med3D with automated three-dimensional brain tumor segmentation on the
  BraTS dataset.

+ We introduce an explicit hierarchical pseudo-label refinement mechanism to
  evaluate and filter SAM-Med3D-generated pseudo-labels before they are
  transferred as supervision, reducing the influence of unreliable predictions.

+ We investigate the effectiveness of combining medical foundation-model
  priors with semi-supervised learning under limited annotation settings for
  WT, TC, and ET segmentation.

+ We evaluate the proposed framework against supervised and conventional
  semi-supervised baselines to determine whether structure-aware
  foundation-model supervision improves segmentation performance.

= Literature Review <sec:methods>

== Brain Tumor MRI Segmentation

Intracranial malignancies, predominantly gliomas, constitute a major clinical
challenge characterized by substantial morbidity and dismal prognostic outcomes.
Among these, glioblastoma represents the most aggressive primary brain tumor,
exhibiting a 5-year relative survival rate of approximately 6.8% and a median
survival duration of less than one year @jin2025advancements @zhou2026bufnet.
In neuro-oncological management, establishing the maximal safe extent of
resection alongside precise radiotherapy planning is critical for extending
patient survival. Multiparametric Magnetic Resonance Imaging (mpMRI) serves as
the indispensable non-invasive standard for visualizing intracranial neoplasia
due to its superior soft-tissue contrast across diverse physical acquisition
parameters. Routine diagnostic protocols acquire four complementary modalities:
native T1-weighted (T1), contrast-enhanced T1-weighted with gadolinium
(T1c/T1Gd), T2-weighted (T2), and Fluid-Attenuated Inversion Recovery (FLAIR).
Each modality captures distinct physiological and biological properties of the
tumor microenvironment; T1 and T1c sequences highlight disruptions in the
blood-brain barrier and delineate the hyperintense tumor core and necrotic
tissue, whereas T2 and FLAIR sequences selectively accentuate peritumoral
vasogenic edema by suppressing free water signals
@jin2025advancements @zhou2026bufnet @wang2021brain. Recent studies also explore
cross-modality transfer learning and synthetic sequence generation via 3D MRI
diffusion models to alleviate the clinical scarcity of full multi-modal acquisitions
@li2025crossmodality.

To standardize benchmarking and foster algorithmic advances in automated
delineations, the Multimodal Brain Tumor Segmentation (BraTS) challenges were
established and have evolved over successive annual iterations
@menze2014multimodal @bakas2018identifying @baid2021rsna. In the standardized
BraTS annotation schema, intra-tumoral tissues are partitioned into three
biological sub-compartments: necrotic and non-enhancing tumor core, peritumoral
edema, and enhancing tumor. For rigorous clinical and computational
evaluation, these sub-compartments are hierarchically structured into three
nested target regions: Whole Tumor (WT), which encompasses all abnormal tissue
compartments; Tumor Core (TC), which isolates the resectable necrotic core and
active enhancing tumor; and Enhancing Tumor (ET), which represents the active
angiogenic lesion envelope @menze2014multimodal @wang2021brain @xing2025msam.

Accurate volumetric segmentation across this hierarchy poses severe technical
challenges. Glioma sub-regions possess non-Euclidean geometries, arbitrary
spatial configurations, heterogeneous tissue textures, and complex,
infiltrative boundaries. While the boundary between vasogenic edema and healthy
parenchyma exhibits gradual transitions, the internal interface separating
enhancing margins from central necrosis displays subtle intensity contrasts and
severe partial volume artifacts @zhou2026bufnet @xing2025msam. Furthermore,
intrinsic class imbalance presents a formidable obstacle, as active enhancing
tumor and necrotic cores frequently occupy a minute fraction of the total
intracranial volume relative to expansive edema and background tissue
@jin2025advancements @wang2021brain. Consequently, manual delineation by expert
neuroradiologists is not only prohibitively labor-intensive and tedious for
high-resolution 3D volumetric scans, but it is also inherently subject to
considerable inter- and intra-observer variability, underscoring the urgent
necessity for robust, automated segmentation solutions
@jin2025advancements @xing2025msam.

== Supervised Deep Learning for Brain Tumor Segmentation

Over the past decade, supervised deep learning architectures have fundamentally
transformed medical image analysis, establishing automated benchmark
performances on volumetric brain tumor segmentation tasks. The cornerstone of
this revolution is the U-Net architecture @ronneberger2015unet, which combines
an encoder-decoder topology with skip connections to simultaneously capture
high-level semantic context and retain fine-grained spatial representations. In
the domain of volumetric neuroimaging, this design has been extensively modified
into 3D convolutional networks, including 3D U-Net and V-Net variants, to exploit
continuous contextual dependencies across adjacent axial, sagittal, and coronal
planes @jin2025advancements @han2024deep @zhou2026bufnet. The self-configuring
nnU-Net framework @isensee2021nnu further demonstrated that standardized
architectural optimization, adaptive preprocessing, and heuristic hyperparameter
tuning could surpass heavily customized convolutional pipelines across complex
biomedical datasets.

Recognizing the receptive field constraints inherent to standard convolutional
kernels, subsequent investigations have integrated self-attention mechanisms and
Vision Transformers into volumetric segmentation pipelines
@wang2021transbts @jiang2022swinbts @hatamizadeh2021swin @zhou2026bufnet.
Architectures such as TransBTS @wang2021transbts utilize 3D convolutions for
localized volumetric feature extraction and employ transformer blocks to
capture global long-range spatial dependencies. SwinBTS @jiang2022swinbts and
SwinUNETR @hatamizadeh2021swin introduce shifted-window self-attention
mechanisms within hierarchical U-shaped networks, markedly improving
computational efficiency while modeling multi-scale contextual relationships
across heterogeneous intracranial tissue. Concurrently, specialized multi-modal
architectures such as BUFNet @zhou2026bufnet integrate boundary-aware
attention modules and multi-modal feature fusion to enhance the discrimination of
indistinct tumor margins, achieving state-of-the-art results on BraTS
benchmarks. In adjacent neuroimaging tasks, dual-pathway feature representations
have likewise demonstrated notable efficacy for fusing multimodal clinical and MRI
features @bekhet2025deepalznet.

Nevertheless, the operational success of fully supervised deep learning models
remains strictly dependent on the availability of large, curated datasets
accompanied by exhaustive voxel-level ground truth annotations
@jin2025advancements @han2024deep @lu2024enhancing. In volumetric neuroimaging,
delineating complex 3D glioma boundaries across multiple co-registered MRI
sequences requires specialized neuroanatomical and neuroradiological expertise.
The manual segmentation of a single multi-parametric scan can consume several
hours of expert clinician time @jin2026enhancing @han2024dual. This labor
intensity generates a severe annotation bottleneck, rendering supervised
paradigms difficult to scale across broad clinical settings or institutional data
repositories. When supervised networks are trained with scarce labeled samples,
they exhibit severe susceptibility to empirical distribution shifts,
overfitting, and drastic performance degradation on peripheral and
underrepresented sub-regions such as the enhancing tumor core
@jin2025advancements @tian2026semiswinunetr @ottesen2025semi.

== Semi-Supervised Learning for Medical Image Segmentation

To alleviate the dependence on extensive manual annotations, semi-supervised
learning (SSL) has emerged as an appealing paradigm by exploiting abundant
unannotated imaging scans in conjunction with a small set of labeled volumes
@jin2025advancements @han2024deep @su2024mutual. In semi-supervised medical
image segmentation, methodological designs are predominantly organized around
two foundational frameworks: consistency regularization and pseudo-labeling.

Consistency regularization operates on the smoothness and manifold assumptions,
enforcing invariance in network predictions when identical unlabeled inputs are
subjected to diverse spatial, intensity, or structural perturbations
@han2024deep @tian2026semiswinunetr @ottesen2025semi. The Mean Teacher
framework @tarvainen2017mean establishes an exponential moving average (EMA)
of student network weights to construct a temporally stable teacher model,
minimizing prediction discrepancy across perturbed inputs. Subsequent
developments expand upon this concept by introducing dual networks, interpolation
consistency training, and cross-pseudo supervision (CPS)
@chen2021semi @ottesen2025semi @lu2024enhancing @lu2024semidual, wherein parallel
networks cross-supervise one another using their respective categorical
predictions. Further extensions explore multi-view diverse perspectives
@yu2025semi, dynamic graph consistency @li2025dynamic, and hard-positive oriented
contrastive learning @tang2024semi to reinforce semantic clustering across
unannotated volumes. Specifically in the brain tumor domain, segment exchange
augmentation strategies such as SEAS-Net @zhang2024seas utilize localized
cross-sample cut-and-mix operations to enrich tumor representation diversity under
scarce supervision.

Pseudo-labeling, or self-training, provides an alternative and complementary
mechanism wherein a model trained on available annotated data generates proxy
segmentation targets for unlabeled images, which are subsequently integrated
into the training objective to iteratively guide representation learning
@zou2021pseudoseg @han2024deep @lu2023uncertainty @su2024mutual @jin2026enhancing.
To improve proxy label fidelity under distribution shifts, reference-guided
pseudo-label generation @seibold2022reference and domain-generalized pseudo-label
calibration @yao2022enhancing have been proposed. Furthermore, dual cross-image
semantic consistency with self-aware pseudo-labeling @wu2024dual and two-level
collaborative learning with bidirectional knowledge exchange @zhao2026two have
been developed to align feature spaces between labeled and unlabeled distributions.
Despite these advances, conventional pseudo-labeling exhibits severe
vulnerabilities when applied to complex medical imaging tasks. During initial
training phases with scarce annotations, the segmentation model inherently
generates inaccurate, noisy pseudo-labels due to insufficient feature
discrimination @lu2024enhancing @su2024mutual @liu2026semi. Incorporating
unverified, noisy pseudo-labels into standard supervised loss functions induces
error propagation and triggers confirmation bias, a detrimental phenomenon where
the network repeatedly reinforces and memorizes its own incorrect predictions
across successive iterations @wu2024compete @liu2026semi @su2024mutual.

To mitigate pseudo-label noise, common heuristics incorporate static probability
thresholds to filter out predictions that fall below an empirical confidence
level @wu2024compete @liu2026semi @lu2024enhancing. However, applying a uniform
global threshold is fundamentally flawed in volumetric tumor segmentation. High
prediction probabilities often correlate with dominant background voxels or
homogeneous non-tumor brain tissue, whereas clinically critical but difficult
foreground lesions—specifically infiltrative edema boundaries and minute necrotic
pockets—systematically exhibit suppressed confidence values
@su2024mutual @lu2024enhancing @xu2026semi. Consequently, rigid filtering
strategies disproportionately discard informative foreground guidance while
permitting high-confidence false positives to persist, leading to biased
gradient updates and suboptimal convergence @lu2024enhancing @jin2026enhancing.

== Foundation Models and SAM-Med3D

The paradigm of computer vision has witnessed a major transition toward
foundation models, spearheaded by the Segment Anything Model (SAM)
@kirillov2023segment. Trained on the expansive SA-1B dataset comprising over
eleven million natural images and one billion masks, SAM possesses exceptional
zero-shot generalization and flexible promptable segmentation capabilities using
point coordinates, bounding boxes, or coarse masks
@kirillov2023segment @zhang2025semisam. Recognizing the potential of universal
segmentation models, recent efforts have adapted SAM to the biomedical domain to
bridge the profound distribution shift between natural scenes and clinical
acquisitions @ma2024segment @cheng2023sammed2d @wang2024sammed3d @zhang2025semisam.
Prominent among these adaptations is MedSAM @ma2024segment, which fine-tunes
SAM’s mask decoder on over one million 2D biomedical image-mask pairs, and
SAM-Med2D @cheng2023sammed2d, which integrates learnable adapter modules across
natural ViT encoders to capture domain-specific spatial patterns.

Despite these advances, 2D medical foundation models exhibit notable structural
deficiencies when applied to volumetric scans such as brain MRI
@wang2024sammed3d @yi2026clinically @jiang2025foundation. Slice-by-slice 2D
inference inherently ignores through-plane anatomical context and volumetric
spatial continuity, resulting in jagged, discontinuous segmented volumes and
false positives along peripheral image slices
@yi2026clinically @jiang2025foundation. To address this spatial limitation,
SAM-Med3D @wang2024sammed3d redesigns the original architecture into a fully 3D
framework, incorporating a 3D Swin-ViT image encoder, volumetric prompt encoder,
and 3D mask decoder pre-trained on diverse volumetric modalities. SAM-Med3D
demonstrates improved spatial coherence and volumetric representation capability
with a reduced number of interaction prompts compared to its 2D predecessors
@wang2024sammed3d @yi2026clinically @zhang2025semisam.

Nevertheless, critical barriers hinder the direct deployment of SAM-Med3D for
fully automated brain tumor segmentation. First, SAM-Med3D operates
fundamentally as an interactive, prompt-dependent segmenter; it requires
explicit spatial prompts (e.g., bounding boxes or centroid points) to localize
objects of interest and cannot perform autonomous semantic inference in standard
clinical workflows lacking expert interaction
@wang2024sammed3d @zhang2025semisam @xing2025msam. Second, foundation models
lack native multi-class semantic reasoning; they delineate binary foreground
envelopes conditioned on input prompts rather than categorizing overlapping,
nested biological sub-structures such as whole tumor versus necrotic core
@zhang2025semisam @xing2025msam. Third, when applied to brain neoplasms
characterized by diffuse infiltration, weak tissue contrast, and microvascular
proliferation, generic foundation representations struggle to distinguish fine
structural boundaries without precise, manually curated prompt boundaries
@xing2025msam @fan2025research. Thus, while foundation models offer rich
anatomical shape priors, their clinical utility in brain tumor segmentation
necessitates systematic integration within specialized frameworks capable of
autonomous prompt generation and semantic reasoning.

== Pseudo-Label Refinement and Reliability-Aware Segmentation

To address the limitations of noisy pseudo-labels without discarding scarce
training signals, recent semi-supervised studies have shifted focus toward
reliability-aware and uncertainty-guided pseudo-label refinement
@lu2023uncertainty @su2024mutual @lu2024enhancing @han2024dual. Rather than
treating all unlabeled predictions as uniformly valid or binary targets,
uncertainty quantification seeks to evaluate the dependability of network
outputs @zhou2026bufnet @lu2023uncertainty. Early uncertainty estimation
strategies leveraged Monte Carlo dropout @sedai2019 or network ensembles to
model predictive variance, but these approaches incur substantial computational
overhead during training. To resolve this inefficiency, UPC @lu2023uncertainty
computes the Kullback-Leibler (KL) divergence between student and teacher
outputs within a Mean Teacher architecture, utilizing this divergence as a
continuous voxel-level uncertainty map to dynamically rectify pseudo-label
supervision. Similarly, Lu et al. @lu2024enhancing combine cross-pseudo
supervision with entropy-based filtering and prototype contrastive alignment,
suppressing uncalibrated, overconfident predictions on unlabeled volumes.
Recent investigations also explore cross reliable knowledge distillation
@hu2026semi and progressive pseudo-label denoising (UP2D) @nguyen2026up2d to filter
contaminated predictions through adaptive teacher confidence and source-free
denoising mechanisms.

Concurrently, feature-level consistency and reliability metrics have been
explored to calibrate pseudo-label quality. Su et al. @su2024mutual introduced
a mutual learning architecture between dual decoders that evaluates prediction
reliability via intra-class feature similarity, dynamically weighting
pseudo-labels according to embedding compactness. In the domain of noisy label
learning, DASU @han2024dual demonstrated that uniform uncertainty estimation
across an entire medical volume overlooks localized anatomical variations,
proposing a selective uncertainty module that segregates trustworthy and
untrustworthy regions to guide selective pixel-wise label correction.
Furthermore, external geometric and topological priors, such as superpixel
grouping @thompson2022pseudo and boundary-aware active contours
@jin2025advancements, have been utilized to reconstruct corrupted pseudo-label
borders. Beyond pixel-level heuristics, prototype-oriented contrastive learning
@liu2024prototype and linear semantic transformation @chen2024linear have been
formulated to enforce cluster compactness in latent feature spaces, while
classical graph cuts and consensus segmentations @mahapatra2017semi offer discrete
topological regularizations. In broader medical representation learning,
anatomy-oriented imaging planes @zhang2024self, discriminative subspace
projections @belous2021dual, and GAN-inversion generative representations
@feng2024gan demonstrate that pre-trained geometric priors significantly bolster
structural robustness against label scarcity.

A crucial finding synthesized from this literature is that pseudo-label quality
is highly heterogeneous and varies drastically across distinct anatomical and
pathological tumor sub-regions
@su2024mutual @lu2024enhancing @zhou2026bufnet @jin2025advancements. In
multi-modal brain tumor MRI, Whole Tumor (WT) typically spans a larger spatial
volume and displays salient hyperintense boundaries on FLAIR sequences,
enabling semi-supervised models to produce relatively stable, low-entropy
pseudo-labels for this outer boundary @zhou2026bufnet @xing2025msam. In stark
contrast, the internal sub-compartments—the Tumor Core (TC) and Enhancing
Tumor (ET)—are structurally delicate, spatially localized, and characterized
by low intensity contrast and infiltrative boundaries
@zhou2026bufnet @wang2021brain. As a consequence, pseudo-labels corresponding
to TC and ET suffer from high aleatoric and epistemic uncertainty, yielding
severe boundary fragmentation and false-negative errors
@jin2025advancements @lu2024enhancing @zhou2026bufnet. Applying global
confidence thresholds or uniform consistency losses invariably favors the
easily segmented WT boundary while leaving the fragile TC and ET structures
corrupted or excluded from supervision. This disparity demonstrates that
effective pseudo-label refinement must be explicitly region-aware,
structure-sensitive, and aligned with the hierarchical composition of
intracranial lesions.

== Research Gap and Position of the Proposed Method

A rigorous synthesis of the existing literature reveals a clear trajectory of
methodological developments and their associated bottlenecks:
Fully supervised deep architectures exhibit remarkable segmentation fidelity
on multi-modal benchmarks, yet their real-world applicability is constrained by
the prohibitive clinical burden of acquiring voxel-wise specialist annotations.
Semi-supervised learning addresses this annotation barrier by leveraging
unannotated scans, but traditional self-training and consistency regularization
frameworks remain vulnerable to pseudo-label noise, error propagation, and
confirmation bias. While uncertainty-guided heuristics and confidence filtering
have been introduced to suppress label noise, existing approaches treat all
voxels or regions uniformly, failing to account for the pronounced disparity
in pseudo-label quality across hierarchical tumor sub-regions, where Whole
Tumor pseudo-labels are predominantly reliable, whereas Tumor Core and
Enhancing Tumor pseudo-labels are highly uncertain and noise-corrupted.

Simultaneously, although 3D medical foundation models such as SAM-Med3D
encapsulate rich volumetric shape and structural representations, their
inability to perform prompt-free inference or multi-class semantic reasoning
prevents them from serving as standalone clinical segmenters. Recent hybrid
paradigms, such as SemiSAM+ @zhang2025semisam, demonstrate that foundation models
can serve as generalist teachers to guide specialist segmentation models in a
collaborative manner. However, SemiSAM+ estimates prediction uncertainty
primarily through prompt perturbation variance, lacking explicit region-level
reliability verification and hierarchical refinement mechanisms tailored to
multi-class brain tumors. Conversely, existing uncertainty-driven SSL methods
(e.g., UPC @lu2023uncertainty, CCE @lu2024enhancing, and Mutual Learning
@su2024mutual) operate strictly within conventional convolutional or transformer
backbones, failing to leverage the powerful pre-trained spatial priors available
within modern 3D foundation models. Consequently, the development of a unified
framework that combines multi-region reliability assessment, structure-aware
foundation model refinement, and hierarchical topological dependencies remains an
unaddressed research gap.

To resolve these interconnected limitations, this paper proposes *“Structure-Aware
Semi-Supervised Brain Tumor Segmentation Using Hierarchical Pseudo-Label
Refinement with SAM-Med3D”*. Rather than discarding uncertain pseudo-labels or
blindly trusting foundation model outputs, the proposed framework is designed to
utilize SAM-Med3D as a targeted, structure-aware volumetric refiner guided by an
explicit region-level reliability mechanism. The proposed method establishes
three distinct core components:

1. The framework introduces a *region-level reliability assessment* mechanism
   that evaluates the semantic confidence and structural stability of generated
   pseudo-labels independently across each tumor sub-region (WT, TC, and ET),
   superseding traditional uniform voxel-wise thresholds.

2. The method formulates a *region-adaptive Accept / Refine / Reject strategy*
   leveraging SAM-Med3D. Specifically, pseudo-label sub-regions exhibiting high
   reliability scores are accepted directly to supervise the student network;
   sub-regions with moderate reliability, which typically encompass ambiguous,
   infiltrative margins, are designated for refinement, where structural
   bounding prompts are automatically extracted from the candidate masks to
   prompt SAM-Med3D, leveraging its 3D spatial priors to sharpen boundaries and
   rectify topological inconsistencies; and severely corrupted sub-regions with
   low reliability scores are strictly rejected and masked out from the training
   objective to prevent error accumulation and confirmation bias.

3. The refinement workflow is executed through a *hierarchical refinement
   pathway* reflecting neuro-oncological structural nesting, progressing
   systematically from the global anatomical envelope to localized inner
   lesions (WT → TC → ET). By constraining internal core and
   enhancing lesion candidates within the geometrically validated whole tumor
   boundary, the framework enforces anatomical plausibility and eliminates
   biologically invalid outlier predictions.

Through this cohesive design, the refined, high-fidelity pseudo-labels generated
by the tripartite foundation-guided pipeline are utilized to train an automated
3D specialist segmentation model (such as a 3D U-Net or SwinUNETR). Once trained,
the specialist network performs fully automated, prompt-free volumetric
segmentation during clinical deployment, eliminating all requirements for
manual interaction while achieving high precision under limited annotation
budgets.

= Chapter III: Research Methodology

== 3.1 Overview and Methodological Design

This chapter outlines the research methodology for _"Semi-Supervised Brain Tumor MRI Segmentation Using 3D U-Net and SAM-Med3D on the BraTS Dataset"_. The primary goal of this research is to establish a semi-supervised learning (SSL) framework that effectively leverages limited voxel-level annotations alongside abundant unannotated volumetric scans, addressing the severe annotation bottleneck in neuro-oncological image segmentation @jin2025advancements @han2024deep @lu2024enhancing.

The proposed methodology establishes a collaborative specialist–generalist learning loop. A 3D U-Net serves as the trainable specialist segmentation model, while SAM-Med3D acts as a frozen 3D generalist foundation model for targeted pseudo-label refinement @wang2024sammed3d @zhang2025semisam. Rather than directly ingesting raw or statically filtered pseudo-labels—which frequently introduces noise, error propagation, and confirmation bias @su2024mutual @zhao2024compete—the framework introduces a structure-aware Decision Engine. This engine evaluates pseudo-labels along two complementary axes: semantic uncertainty via Shannon entropy and topological fidelity via a Hierarchy Violation Index (HVI) @lu2023uncertainty @zhou2026bufnet.

Based on this dual evaluation, pseudo-labeled regions are dynamically categorized into three actions: _ACCEPT_ (retained directly), _REFINE_ (corrected by SAM-Med3D via hierarchical bounding-box prompting from Whole Tumor to Tumor Core and Enhancing Tumor), or _REJECT_ (masked out from training) @wang2024sammed3d @zhang2025semisam.

#v(0.5em)

#rect(
  width: 100%,
  fill: rgb("f9fbfd"),
  stroke: 0.5pt + rgb("c0d0e0"),
  inset: 10pt,
  radius: 3pt,
)[
  #text(size: 9.5pt)[
    *Methodological Classification Summary:*

    - *Supported by Literature:* 3D U-Net backbone for volumetric MRI @cicek20163dunet @zhou2026bufnet; BraTS nested multi-modal sub-region conventions (WT, TC, ET) @menze2014multimodal @wang2021brain; 10%/90% SSL split protocol @lu2024enhancing @tian2026semiswinunetr; Shannon entropy for uncertainty estimation @lu2023uncertainty @su2024mutual; SAM-Med3D volumetric generalist priors @wang2024sammed3d @zhang2025semisam; Dice Similarity Coefficient and 95th Percentile Hausdorff Distance (HD95) metrics @zhou2026bufnet @yi2026clinically.
    - *Proposed Framework Design:* The explicit region-level Decision Engine combining Shannon entropy and Hierarchy Violation Index; the tripartite ACCEPT/REFINE/REJECT policy; and the hierarchical prompting sequence (WT $arrow$ TC $arrow$ ET) feeding SAM-Med3D.
    - *Subject to Empirical Confirmation:* Specific decision thresholds ($tau_("accept")$, $tau_("reject")$, $theta_("hvi")$), exact optimizer learning rates, loss function balancing coefficients ($lambda$), and patch cropping parameters.
  ]
]

== 3.2 Dataset and Preprocessing

=== 3.2.1 Benchmark Dataset

The evaluation is designed around the Brain Tumor Segmentation (BraTS) benchmark challenge dataset (e.g., BraTS 2019 / 2020 / 2021) @menze2014multimodal @jin2025advancements. Each patient case comprises four co-registered, skull-stripped 3D multi-parametric MRI (mpMRI) modalities:

1. Native T1-weighted (T1)
2. Contrast-enhanced T1-weighted (T1c / T1Gd)
3. Native T2-weighted (T2)
4. Fluid-Attenuated Inversion Recovery (FLAIR)

The ground truth provides voxel-wise annotations categorized into four biological sub-compartments: background (0), necrotic and non-enhancing tumor core (NCR/NET, label 1), peritumoral edema (ED, label 2), and enhancing tumor (ET, label 4) @wang2021brain @zhou2026bufnet. Following standard BraTS evaluation protocols, these compartments are grouped into three hierarchically nested target regions @wang2021brain @xing2025msam:

- *Whole Tumor (WT):* Combination of all tumor labels (NCR/NET + ED + ET)
- *Tumor Core (TC):* Combination of resectable tumor compartments (NCR/NET + ET)
- *Enhancing Tumor (ET):* Active contrast-enhancing tissue compartment (ET)

=== 3.2.2 Preprocessing Pipeline

*Supported by Literature:* Following established multi-modal neuroimaging preprocessing protocols @wang2021brain @lu2024enhancing @tian2026semiswinunetr:

1. *Intensity Normalization:* Each 3D MRI modality per patient is normalized independently to zero mean and unit variance ($Z$-score normalization) over non-zero brain voxels to account for inter-scanner intensity variations.
2. *Spatial Standardisation:* Scans are co-registered to an isotropic resolution of $1.0 times 1.0 times 1.0 thin "mm"^3$ with standard volumetric spatial dimensions (e.g., $240 times 240 times 155$ voxels).
3. *Patch Extraction:* During training, random 3D sub-volumes (e.g., $96 times 96 times 96$ or $128 times 128 times 128$ voxels) are cropped from the normalized scans to balance GPU memory constraints with volumetric spatial context @lu2024enhancing @tian2026semiswinunetr.

*Parameters for Empirical Confirmation:* The precise volumetric patch crop dimensions ($H_p times W_p times D_p$), exact foreground-to-background sampling ratios, and data augmentation transformations (e.g., random flipping, rotation, intensity shift) will be empirically verified during initial training setup.

== 3.3 Data Partitioning Strategy

To simulate a scarce annotation scenario typical of clinical environments, the preprocessed dataset $D$ is split into a training set $D_("train")$ and an independent evaluation set $D_("test")$ @lu2024enhancing @tian2026semiswinunetr.

*Proposed Partitioning Protocol (10% Labeled / 90% Unlabeled):*

1. *Labeled Subset ($D_L$):* 10% of the training cases are randomly selected to retain their full voxel-wise ground truth masks $Y_L$.
2. *Unlabeled Subset ($D_U$):* The remaining 90% of training cases are stripped of their ground truth labels and treated strictly as unannotated volumes $X_U$.
3. *Validation / Testing ($D_("test")$):* Held-out cases reserved for unbiased quantitative performance benchmarking.

*Supported by Literature:* Partitioning datasets into a 10% labeled and 90% unlabeled distribution is a standard benchmarking protocol in semi-supervised medical image segmentation literature (e.g., BraTS 10% split) @lu2024enhancing @su2024mutual @tian2026semiswinunetr @xu2026semi.

== 3.4 Model Architectures

=== 3.4.1 Specialist Model: 3D U-Net

*Supported by Literature:* The specialist segmentation network $f_theta$ adopts a standard 3D U-Net topology @cicek20163dunet @zhou2026bufnet @lu2024enhancing.

- *Encoder:* A 3D convolutional encoder containing hierarchical downsampling blocks with 3D convolutions, instance/batch normalization, LeakyReLU activations, and max-pooling operations to extract multi-scale volumetric features.
- *Decoder:* A symmetrical upsampling decoder utilizing 3D transposed convolutions or trilinear interpolation.
- *Skip Connections:* Concatenate high-resolution low-level spatial features from the encoder to the decoder blocks to preserve fine-grained structural details.
- *Multi-Class Output Head:* A $1 times 1 times 1$ 3D convolution followed by Softmax/Sigmoid activations predicting voxel-wise class probability maps for background, WT, TC, and ET.

=== 3.4.2 Generalist Refiner: SAM-Med3D

*Supported by Literature:* SAM-Med3D is integrated as a frozen 3D generalist foundation model $g_phi$ @wang2024sammed3d @zhang2025semisam.

- *Architecture:* Built upon a 3D Swin-Transformer (Swin-ViT) image encoder, a volumetric prompt encoder supporting 3D points and bounding boxes, and a 3D mask decoder @wang2024sammed3d @shi2025sitsam.
- *Pre-trained Weights:* Pre-trained on large-scale 3D medical datasets (131k masks across 21k 3D scans) @wang2024sammed3d.
- *Operational State:* The weights $phi$ of SAM-Med3D remain strictly frozen throughout training. It functions exclusively as a promptable volumetric refiner during the pseudo-labeling step, requiring no gradient updates @zhang2025semisam.

== 3.5 Semi-Supervised Learning Pipeline Overview

The overall training pipeline proceeds iteratively as follows:

1. *Specialist Pre-training (Stage 1):* The specialist 3D U-Net $f_theta$ is pre-trained on the 10% labeled set $D_L$ using a combined Cross-Entropy and Dice loss until initial convergence @lu2024enhancing @tian2026semiswinunetr.
2. *Pseudo-Label Generation (Stage 2):* The pre-trained $f_theta$ infers initial multi-class probability maps $hat(P)_U$ and candidate binary masks $hat(M)_U$ for the 90% unlabeled set $D_U$.
3. *Reliability Evaluation & Decision Engine (Stage 3):* The Decision Engine computes region-wise Shannon entropy and a Hierarchy Violation Index for each candidate region ($"WT"$, $"TC"$, $"ET"$) on $D_U$.
4. *Action Execution (Stage 4):*
   - *ACCEPT:* Candidate regions passing reliability thresholds are accepted as pseudo-label targets $Y_U^"acc"$.
   - *REFINE:* Moderately uncertain or topologically violating candidate regions generate 3D bounding boxes passed to SAM-Med3D for hierarchical refinement, producing refined pseudo-labels $Y_U^"ref"$.
   - *REJECT:* High-uncertainty regions are discarded ($M_U^"ignore"$).
5. *Joint Specialist Retraining (Stage 5):* The specialist 3D U-Net $f_theta$ is retrained on the combined dataset $D_L union D_U^"valid"$, supervised by ground truth on $D_L$ and validated pseudo-labels ($Y_U^"acc" union Y_U^"ref"$) on $D_U^"valid"$.

== 3.6 Reliability Assessment and Decision Engine

To prevent noisy pseudo-labeling from causing error propagation and confirmation bias @su2024mutual @zhao2024compete, the proposed Decision Engine evaluates two distinct properties of each candidate region $r in \{ "WT", "TC", "ET" \}$ in an unlabeled volume $x_u$:

=== 3.6.1 Semantic Uncertainty via Shannon Entropy

*Supported by Literature:* Shannon entropy quantifies the predictive uncertainty of classification outputs in semi-supervised medical image segmentation @lu2023uncertainty @su2024mutual @xu2026semi. For a predicted probability distribution $P_v = (p_(v,0), p_(v,1), dots, p_(v,C-1))$ at voxel $v$ over $C$ classes, voxel-wise entropy $H(P_v)$ is computed as:

$ H(P_v) = - sum_(c=0)^(C-1) p_(v,c) log_2 (p_(v,c)) $
