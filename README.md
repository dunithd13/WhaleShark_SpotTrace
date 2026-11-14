# 🐋 Whale Shark Re-Identification Using Deep Learning

A comprehensive research project investigating individual whale shark (*Rhincodon typus*) identification from photographic spot patterns using convolutional neural networks, vision transformers, embedding-based retrieval, metric learning, discriminant subspace projection, and controlled dataset experiments[cite: 10, 11].

**Research status:** Active & in progress. All baseline classification, embedding retrieval, Triplet-Loss, controlled subset experiments, alternative pretrained architectures (`MobileNetV3-Large`, `MegaDescriptor-T-224`), and contamination-free discriminant metric learning pipelines (Notebooks 1–14) have been implemented and documented[cite: 10, 11]. The next phase (Notebook 15) investigates spatial-pyramid Generalized Mean (GeM) pooling and Sub-Center ArcFace deep block fine-tuning.

---

## 📌 Project Overview

Whale sharks (*Rhincodon typus*) possess unique, asymmetric dermal spot patterns behind their gills and along their flanks that act as biological "fingerprints" across encounters. This project develops and evaluates computer-vision pipelines for matching whale shark photographs against a reference gallery of known individuals. The overarching goal is to support non-invasive marine wildlife monitoring and conservation workflows by automating candidate identity ranking for researchers.

The research workflow progresses through four core stages:
1. **Exploratory Data Analysis & Preprocessing (Notebooks 1–4):** Auditing COCO annotations, analyzing extreme long-tail class imbalance and anatomical viewpoints (`left`, `right`, `back`), cropping bounding boxes, and constructing a reproducible closed-set train/test split (`6,160` training gallery images; `1,533` test query images across `543` identities)[cite: 10, 11].
2. **Baseline Modeling Paradigms (Notebooks 5–7):**
   - **Parametric Classification (`EfficientNet-B0`):** Predicts an identity directly over the 543 classes using a linear softmax head.
   - **Non-Parametric Embedding Retrieval (`EfficientNet-B0` GAP):** Extracts 1280-dimensional Global Average Pooled (GAP) feature vectors and ranks unique candidate identities via maximum exemplar cosine similarity.
   - **Triplet-Loss Metric Learning:** Fine-tunes the embedding manifold using anchor-positive-negative triplets to enforce inter-class margin separation.
3. **Controlled Image-Count Subset Experiments (Notebooks 8–9):** Evaluates the impact of sample availability per shark by partitioning identities into six inclusive image-count ranges (`10_20`, `10_60`, `10_100`, `20_40`, `20_60`, `20_100`) and training standardized classifiers on each subset.
4. **Alternative Architectures, Contamination Auditing & Discriminant Metric Space Optimization (Notebooks 10–14):** Investigates `KerasHub EfficientNet-B1`, `MobileNetV3-Large`, and wildlife-pretrained `MegaDescriptor-T-224` (`Swin-Tiny`)[cite: 10, 11]. After identifying pretraining benchmark overlap risks in `MegaDescriptor`[cite: 10, 11], Notebook 14 returns strictly to contamination-free `EfficientNet-B0` representations, introducing power-law feature de-bursting, multi-shrinkage Fisher Linear Discriminant Analysis (LDA), a 1280-D residual cosine-margin adapter, anatomical viewpoint priors, and reciprocal neighborhood query expansion.

---

## 🎯 Research Objectives

- Audit the **Whale Shark ID** dataset structure, bounding-box aspect ratios, viewpoint distributions, and per-identity sighting frequencies.
- Construct a leakage-free, reproducible closed-set evaluation protocol separating gallery images (`train.csv`) from held-out query images (`test.csv`)[cite: 10, 11].
- Establish rigorous benchmarks across classification metrics (Top-1, Top-5, Macro Precision, Recall, F1) and rank-based retrieval metrics (Top-1, Top-5, Top-10, MRR, CMC).
- Quantify how class imbalance and per-identity image counts govern recognition accuracy across six controlled identity subsets.
- Compare CNN (`EfficientNet-B0`, `MobileNetV3-Large`) and Vision Transformer (`MegaDescriptor-T-224`) backbones while maintaining strict scientific standards regarding pretraining dataset overlap[cite: 10, 11].
- Engineer contamination-free metric learning and subspace projection pipelines on pure `EfficientNet-B0` features to maximize Top-$K$ retrieval and Mean Reciprocal Rank (MRR) on resource-constrained CPU hardware.

---

## 🏆 Master Performance Summary (Full 543-Identity Dataset)

All full-dataset models below are evaluated on the exact same Notebook 4 prepared split (`6,160` training gallery images across `543` identities; `1,533` eligible closed-set test query images across `460` identities). *Note: Classification metrics evaluate direct class logit predictions over 543 classes, whereas Retrieval metrics evaluate unique-identity rankings across the 543 gallery identities.*

### A. Supervised Classification Benchmarks (Direct Softmax Logit Prediction)

| Notebook | Model Architecture & Configuration | Backbone Family | Params | Pretraining Source | Top-1 Acc | Top-5 Acc | Macro Precision | Macro Recall | Macro F1 | Status |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **NB 05** | `EfficientNet-B0 (GAP + Linear Cross-Entropy Classifier)` | EfficientNet-B0 CNN | 5.3M | ImageNet-1K | **48.47%** | **68.56%** | **36.24%** | **37.20%** | **34.83%** | Completed Baseline |
| **NB 10** | `EfficientNet-B1 (KerasHub Pretrained Classifier)` | EfficientNet-B1 CNN | 7.8M | ImageNet-1K | — | — | — | — | — | Halted (`Sequence` API incompatibility) |
| **NB 11** | `MobileNetV3-Large (Two-Stage Fine-Tuned Classifier)` | MobileNetV3-Large CNN | 5.4M | ImageNet-1K | 23.29% | — | 18.76% | 18.99% | 17.72% | Completed Benchmark |

---

### B. Identity-Level Embedding Retrieval & Metric Space Benchmarks (543 Gallery Identities)

| Notebook | Model Architecture & Configuration | Backbone Family | Feature Dim | Contamination Risk | Top-1 | Top-5 | Top-10 | MRR | Macro Precision | Macro Recall | Macro F1 |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NB 05** | `EfficientNet-B0 (Linear Classifier Logit Ranking)` | EfficientNet-B0 CNN | 543-D | None (ImageNet-1K) | 48.47% | 68.56% | 76.65% | 0.5794 | 0.3624 | 0.3720 | 0.3483 |
| **NB 06** | `EfficientNet-B0 (GAP + L2 Cosine Max-Exemplar Retrieval)` | EfficientNet-B0 CNN | 1280-D | None (ImageNet-1K) | 53.16% | 72.67% | 78.93% | 0.6192 | — | — | — |
| **NB 07** | `EfficientNet-B0 (Triplet-Loss Fine-Tuned Embedding Retrieval)` | EfficientNet-B0 CNN | 1280-D | None (ImageNet-1K) | 49.45% | 69.93% | 76.52% | 0.5899 | 0.4092 | 0.4454 | 0.4064 |
| **NB 12** | `MegaDescriptor-T-224 (Frozen Swin-Tiny Pretrained Transfer)`[cite: 10] | Swin-Tiny ViT | 768-D | High (*WildlifeDatasets*) | 32.09% | 50.62% | 58.45% | 0.4121 | — | — | — |
| **NB 13** | `MegaDescriptor-T-224 (256-D MLP Head + Triplet-CE Adaptation)`[cite: 11] | Swin-Tiny ViT | 256-D | High (*WildlifeDatasets*) | *Pending* | *Pending* | *Pending* | *Pending* | — | — | — |
| **NB 14 (Step 1)** | `EfficientNet-B0 (GAP + Tukey Power-Law De-Bursting & Centering)` | EfficientNet-B0 CNN | 1280-D | None (ImageNet-1K) | 52.97% | 73.06% | 79.32% | 0.6213 | — | — | — |
| **NB 14 (Step 2)** | `EfficientNet-B0 (GAP + Power-Norm + Multi-Shrinkage Fisher LDA)` | EfficientNet-B0 CNN | 4336-D | None (ImageNet-1K) | **55.77%** | 74.10% | 80.17% | **0.6427** | — | — | — |
| **NB 14 (Step 3)** | `EfficientNet-B0 (+ 1280-D Residual Cosine Adapter & Viewpoint Priors)` | EfficientNet-B0 CNN | 9248-D | None (ImageNet-1K) | 53.29% | 73.84% | **80.69%** | 0.6297 | — | — | — |
| **NB 14 (Full)** | `EfficientNet-B0 (Hybrid Discriminant + Adapter + Viewpoint + QE)` | EfficientNet-B0 CNN | 9248-D | None (ImageNet-1K) | 53.82% | **74.17%** | 80.23% | 0.6330 | **0.4492** | **0.4504** | **0.4314** |

---

## 🗂️ Detailed Notebook-by-Notebook Guide & Findings

| Notebook | Purpose & Methodology | Key Quantitative Outputs & Artifacts |
| :--- | :--- | :--- |
| `01_Dataset_Understanding_EDA.ipynb` | Parses the COCO JSON annotations, inspects image records, bounding boxes, and identity UUIDs, and verifies file integrity. | `7,693` valid annotated records across `543` unique whale shark identities. |
| `02_Advanced_EDA_Identity_Distribution.ipynb` | Analyzes long-tail sighting frequency, viewpoint distribution (`left`: 4,292; `right`: 3,088; `back`: 313), and natural 3:2 rectangular bounding-box aspect ratios (~2,589 × 1,704 px). | Identifies extreme class imbalance (50% of sharks have $\le 8$ images; 31 sharks have 1 image; max shark has 154 images). |
| `03_Image_Cropping_and_Preprocessing.ipynb` | Crops raw photographs to annotated whale shark bounding boxes and validates 1-to-1 correspondence between disk files and metadata rows. | Populates `processed_dataset/cropped_images/` with 7,693 verified cropped RGB images. |
| `04_Dataset_Preparation.ipynb` | Encodes contiguous integer labels (`0..542`) and generates the master 80:20 train/test split (`train.csv`: 6,160 images, 543 IDs; `test.csv`: 1,533 images, 460 IDs)[cite: 10, 11]. | `prepared_dataset/train.csv` and `test.csv` (0 unseen test-only identities; 83 train-only identities, of which 31 have 1 image)[cite: 10]. |
| `05_Model1_EfficientNet_Classification.ipynb` | Fine-tunes `EfficientNet-B0` (`Linear(1280, 543)`, `224×224`, `Batch=16`, `lr=1e-4`, `RandomHorizontalFlip`) for 10 epochs on CPU (~24 min/epoch). | **Top-1: 48.47%**, **Top-5: 68.56%**, **Top-10: 76.65%**, **MRR: 0.5794**, **Precision: 36.24%**, **Recall: 37.20%**, **F1: 34.83%**. Saves `best_whaleshark_model.pth`. |
| `06_Model2_Embedding_Retrieval.ipynb` | Strips the classification head from NB 05's checkpoint to extract 1280-D GAP embeddings and ranks unique gallery identities via max-exemplar cosine similarity. | **Top-1: 53.16%**, **Top-5: 72.67%**, **Top-10: 78.93%**, **MRR: 0.6192**[cite: 10, 11]. Saves `train_embeddings.npy` `(6160, 1280)` and `test_embeddings.npy` `(1533, 1280)`. |
| `07_Model3_TripletLoss_ReID.ipynb` | Fine-tunes `EfficientNet-B0` with Triplet Margin Loss using anchor-positive-negative triplets on identities with $\ge 2$ training images. | **Top-1: 49.45%**, **Top-5: 69.93%**, **Top-10: 76.52%**, **MRR: 0.5899**, **Precision: 40.92%**, **Recall: 44.54%**, **F1: 40.64%**. |
| `08_Experimental_Dataset_Subsets.ipynb` | Implements supervisor-guided subset selection by filtering whole identities into six inclusive sighting-count ranges prior to 80:20 stratified splitting. | Generates 6 subsets under `balanced_experiments/` (`20_40`, `20_60`, `20_100`, `10_20`, `10_60`, `10_100`) plus `experiment_summary.csv`. |
| `09_Model1_Balanced_Dataset_Experiments.ipynb` | Trains `EfficientNet-B0` classifiers under fixed hyperparameters (`224×224`, `Batch=16`, `AdamW`, `lr=1e-4`, `10 epochs`, `seed=42`) across all six subsets. | Per-subset checkpoints, training/validation curves, Top-1/Top-5/Macro-F1/ROC-AUC metrics, and cross-range comparison charts. |
| `10_KerasHub_EfficientNetB1_Experiment.ipynb` | Explores `KerasHub` `EfficientNet-B1` preset on the full 543-class split. | Documented as an attempted implementation due to custom `WhaleSharkImageSequence` and backend pipeline incompatibilities. |
| `11_MobileNetV3_Large_Whale_Shark_FullDataset.ipynb` | Trains `MobileNetV3-Large` in two stages (frozen backbone head warm-up followed by final-block fine-tuning) with validation-loss early stopping. | **Test Accuracy: 23.29%**, **Macro Precision: 18.76%**, **Macro Recall: 18.99%**, **Macro F1: 17.72%** on 1,533 test queries. |
| `12_MegaDescriptor_T224_Whale_Shark_ReID.ipynb` | Evaluates `hf-hub:BVRA/MegaDescriptor-T-224` (`Swin-Tiny`, 27.5M params) as a frozen feature extractor (`224×224`, bicubic, ImageNet norm)[cite: 10]. | **Top-1: 32.09%**, **Top-5: 50.62%**, **Top-10: 58.45%**, **MRR: 0.4121** (Extraction time: 46.44 mins)[cite: 10]. Saves `megadescriptor_t224_embeddings.npz`[cite: 10]. |
| `13_MegaDescriptor_Adapted_Whale_Shark_ReID.ipynb` | Trains a lightweight `768 → 512 → 256` metric head (`BatchNorm1d`, `GELU`, `Dropout(0.25)`) with `CrossEntropy(label_smoothing=0.05) + 0.5 * BatchHardTriplet` using a `32 × 2` `PKSampler`[cite: 11]. | Extracts `[0.5, 0.5, 0.5]` normalized cache (`4,904` fit images, `1,225` val queries, `512` classes)[cite: 11]. Final evaluation pending batch-chunked similarity fix. |
| `14_Pure_EfficientNetB0_Discriminant_ReID.ipynb` | Optimizes pure `EfficientNet-B0` features (zero `MegaDescriptor` contamination) via multi-exponent power normalization, whitened PCA, multi-shrinkage Fisher LDA (`eigen` solver), a 1280-D residual cosine adapter, viewpoint gating, and query expansion. | **Step 2 (Fisher LDA): 55.77% Top-1, 74.10% Top-5, 80.17% Top-10, 0.6427 MRR**. **Full Pipeline: 53.82% Top-1, 74.17% Top-5, 80.23% Top-10, 0.6330 MRR, 44.92% Precision, 45.04% Recall, 43.14% F1** (Step 3 Top-10 reaches **80.69%**). |

---

## 📊 Dataset & Split Audit

The project uses the **Whale Shark ID** dataset listed by **LILA BC**. Local annotations follow the COCO JSON standard and provide image paths, bounding-box coordinates (`[x, y, width, height]`), anatomical viewpoint labels, and individual UUID strings[cite: 10].

### Local Working Dataset & Notebook 4 Split Audit
- **Total Annotated Cropped Images:** `7,693`
- **Total Unique Whale Shark Identities:** `543` (`label` encoded `0` to `542`)
- **Training Gallery Split (`train.csv`):** `6,160` images spanning all `543` identities
- **Held-Out Test Query Split (`test.csv`):** `1,533` images spanning `460` identities
- **Gallery–Query Identity Overlap:** `460` identities appear in both `train.csv` and `test.csv` (`1,533` eligible closed-set query images; `0` excluded unseen-identity test queries)
- **Train-Only Gallery Identities:** `83` identities appear only in `train.csv` (including `31` single-image identities that cannot form positive pairs in standard triplet sampling without augmentation)
- **Anatomical Viewpoint Distribution:** Dominated by lateral flank sightings (`left`: ~55.8%, `right`: ~40.1%, `back`: ~4.1%)[cite: 10]

### Data Access and Responsible Use
The original images, cropped images, and large annotation archives are **not included in this Git repository**. Users must obtain the dataset from its official LILA BC source and comply with the dataset's licensing terms. To run the notebooks on another machine, update `PROJECT_DIR = Path(r"D:\whaleshark.coco\whaleshark.coco")` or convert CSV paths to relative paths[cite: 10, 11].

---

## ⚖️ Experimental Design: Controlled Image-Count Subsets (Notebooks 8–9)

Because the full dataset exhibits severe long-tail imbalance (ranging from 1 image to 154 images per shark), Notebooks 8 and 9 evaluate whether restricting training and evaluation to identities with sufficient sighting density improves classification stability.

| Experiment ID | Inclusive Image-Count Range per Individual | Selection & Splitting Protocol |
| :--- | :--- | :--- |
| `20_40` | 20–40 images | Retains 100% of images for qualifying identities; stratified 80:20 train/test split |
| `20_60` | 20–60 images | Retains 100% of images for qualifying identities; stratified 80:20 train/test split |
| `20_100` | 20–100 images | Retains 100% of images for qualifying identities; stratified 80:20 train/test split |
| `10_20` | 10–20 images | Retains 100% of images for qualifying identities; stratified 80:20 train/test split |
| `10_60` | 10–60 images | Retains 100% of images for qualifying identities; stratified 80:20 train/test split |
| `10_100` | 10–100 images | Retains 100% of images for qualifying identities; stratified 80:20 train/test split |

**Methodological Safeguards in Notebooks 8–9:**
- **Whole-Identity Selection:** An identity is selected if its total image count falls within `[min_count, max_count]`. No images are subsampled or discarded from qualifying individuals.
- **Subset-Specific Label Re-Encoding:** Each subset receives its own contiguous label mapping (`0` to `C_subset - 1`) and isolated model checkpoint.
- **Fixed Hyperparameter Control:** All six runs in Notebook 9 use identical training configurations (`EfficientNet-B0`, `224 × 224` input, `Batch = 16`, `AdamW`, `lr = 1e-4`, `weight_decay = 1e-4`, `10 epochs`, `seed = 42`).

---

## 🔬 Deep Dive: Full-Dataset Architecture & Metric Space Progression (Notebooks 5–7 & 10–14)

### 1. Baseline Classification vs. Raw Cosine Retrieval vs. Triplet Loss (Notebooks 5, 6, 7)
- **Notebook 5 (`EfficientNet-B0 Classification`):** Achieved **48.47% Top-1**, **68.56% Top-5**, **76.65% Top-10**, **0.5794 MRR**, and **34.83% Macro F1**. Because the model was trained on CPU (~24 minutes/epoch) for 10 epochs with a flat learning rate (`1e-4`), training accuracy was still climbing (`59.76%` at Epoch 9) when training terminated.
- **Notebook 6 (`EfficientNet-B0 GAP Cosine Retrieval`):** Switching from parametric softmax logits to L2-normalized 1280-D feature retrieval with per-identity max-exemplar aggregation boosted **Top-1 to 53.16% (+4.69%)**, **Top-5 to 72.67% (+4.11%)**, **Top-10 to 78.93% (+2.28%)**, and **MRR to 0.6192 (+0.0398)**[cite: 10, 11].
- **Notebook 7 (`EfficientNet-B0 Triplet Loss`):** Standard Triplet Loss reached **49.45% Top-1**, **69.93% Top-5**, **76.52% Top-10**, and **0.5899 MRR**, but improved **Macro Precision to 40.92%**, **Macro Recall to 44.54%**, and **Macro F1 to 40.64%**. With 543 classes and small CPU batch sizes (`Batch=16`), standard random batching rarely forms informative hard positive/negative pairs compared to persistent linear class anchors.

### 2. MobileNetV3-Large & KerasHub Experiments (Notebooks 10, 11)
- **Notebook 10 (`KerasHub EfficientNet-B1`):** Attempted cross-framework verification in KerasHub, encountering custom sequence loader incompatibilities.
- **Notebook 11 (`Torchvision MobileNetV3-Large`):** Evaluated a lightweight mobile architecture using a validation split and two-stage fine-tuning. Held-out test classification reached **23.29% Accuracy**, **18.76% Macro Precision**, **18.99% Macro Recall**, and **17.72% Macro F1**, demonstrating that aggressive mobile channel compression loses fine-grained dermal spot fidelity compared to `EfficientNet-B0` (`48.47%`).

### 3. Pretrained Wildlife Vision Transformer Evaluation & Contamination Audit (Notebooks 12, 13)
- **Notebook 12 (`Frozen MegaDescriptor-T-224`):** Extracted 768-D embeddings from `BVRA/MegaDescriptor-T-224` (`Swin-Tiny` backbone, `27,519,354` frozen parameters) across all `6,160` gallery and `1,533` query images (46.44 minutes extraction time on CPU)[cite: 10].
  - **Observed Results:** **Top-1: 32.09%**, **Top-5: 50.62%**, **Top-10: 58.45%**, **MRR: 0.4121**—underperforming the fine-tuned `EfficientNet-B0` baseline (`53.16%`) by **21.07 percentage points** in Top-1 accuracy[cite: 10].
  - **Failure Mode Analysis:** Qualitative inspection of ranking tables in Notebook 12 revealed that frozen `MegaDescriptor-T-224` assigned high cosine similarities (`0.90–0.94`) to incorrect whale sharks photographed under similar water turbidity, blue/green color cast, and surface sunlight angles[cite: 10].
- **Notebook 13 (`Adapted MegaDescriptor-T-224`):** Introduced `[0.5, 0.5, 0.5]` normalization caching and trained a `768 → 512 → 256` projection head (`144,384` trainable parameters) with `CrossEntropy + 0.5 * BatchHardTriplet` on an 80% head-fit subset (`4,904` images, `512` classes with $\ge 2$ images)[cite: 11].
- **Research Integrity Decision:** The *WildlifeDatasets* documentation indicates that `MegaDescriptor` was pretrained on an aggregated corpus of public animal re-identification datasets that includes *WhaleSharkID*[cite: 10, 11]. Relying on `MegaDescriptor` in the final proposed model creates a **benchmark contamination / test-set overlap risk**[cite: 10, 11]. Consequently, Notebooks 12 and 13 are retained strictly as comparative transfer benchmarks, and the primary research pipeline returned to 100% contamination-free `EfficientNet-B0` weights in Notebook 14.

### 4. Contamination-Free Pure `EfficientNet-B0` Discriminant Metric Learning (Notebook 14)
Notebook 14 investigates how far retrieval performance can be pushed using **only** the contamination-free `EfficientNet-B0` backbone (`best_whaleshark_model.pth` and 1280-D embeddings from Notebooks 5 & 6) via closed-form subspace learning, residual cosine adaptation, and domain-specific priors:
1. **Multi-Exponent Tukey Power-Law Normalization ($\alpha \in \{0.38, 0.50, 0.68\}$) & Gallery Centering:** Dampens bursty background water activations in the 1280-D CNN feature space.
2. **Classifier-Weighted Feature Scaling & Soft PCA Whitening (512-D):** Scales the 1280 feature channels by the L2 norm of Notebook 5's learned linear classifier weights (`W_cls`) and applies damped eigenvalue whitening.
3. **Multi-Shrinkage Supervised Fisher LDA Ensemble (`eigen` solver, $\lambda \in \{0.09, 0.16, 0.26, 0.40\}$):** Solves the generalized eigenvalue problem across four regularization levels (producing both 542-D Fisher eigenvector projections and 543-D class hyperplane projections) to balance sharp discrimination on frequent sharks with covariance shrinkage on single-sighting tail classes.
4. **1280-D Residual Cosine-Margin Adapter:** Trains a residual block (`1280 → 768 → 1280`, `BatchNorm1d`, `SiLU`, `Dropout(0.20)`) with additive cosine margin (`scale=30.0`, `margin=0.18`, `label_smoothing=0.08`) over 20 epochs on CPU, initialized with a blend of gallery centroids and `W_cls`.
5. **Anatomical Viewpoint Gating (`left`/`right`/`back`), Viewpoint-DBA & Reciprocal Query Expansion (QE):** Rewards same-flank comparisons (`+0.085`), penalizes physically impossible left-to-right flank matches (`-0.035`), smooths gallery descriptors within `(Identity, Viewpoint)` groups, and expands queries using top-4 softmax-weighted gallery neighbors.

#### Complete Notebook 14 Step-by-Step Ablation Table (1,533 Test Queries / 543 Gallery Identities)

| Ablation Stage / Configuration | Backbone | Top-1 | Top-5 | Top-10 | MRR | Macro Precision | Macro Recall | Macro F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0. Frozen MegaDescriptor-T-224 (NB 12 Reference)**[cite: 10] | Swin-Tiny (28.3M) | 32.09% | 50.62% | 58.45% | 0.4121 | — | — | — |
| **1. EfficientNet-B0 Linear Classifier Head (NB 5)** | EfficientNet-B0 (5.3M) | 48.47% | 68.56% | 76.65% | 0.5794 | 0.3624 | 0.3720 | 0.3483 |
| **2. EfficientNet-B0 Raw Cosine Retrieval (NB 6 Baseline)** | EfficientNet-B0 (5.3M) | 53.16% | 72.67% | 78.93% | 0.6192 | — | — | — |
| **3. NB 14 (Step 1): + Power-Law De-Bursting & Centering** | EfficientNet-B0 (5.3M) | 52.97% | 73.06% | 79.32% | 0.6213 | — | — | — |
| **4. NB 14 (Step 2): + Multi-Shrinkage Fisher LDA Ensemble** | EfficientNet-B0 (5.3M) | **55.77%** | 74.10% | 80.17% | **0.6427** | — | — | — |
| **5. NB 14 (Step 3): + Residual Adapter & Viewpoint Priors** | EfficientNet-B0 (5.3M) | 53.29% | 73.84% | **80.69%** | 0.6297 | — | — | — |
| **6. NB 14 (Full): + Reciprocal Neighborhood Query Expansion** | EfficientNet-B0 (5.3M) | 53.82% | **74.17%** | 80.23% | 0.6330 | **0.4492** | **0.4504** | **0.4314** |

#### Scientific Diagnosis of Notebook 14 Results (Why Notebook 15 Is Needed)
1. **Surpassing 80% Top-10 Accuracy:** Notebook 14 pushed **Top-10 retrieval past the 80% milestone (`80.69%` in Step 3; `80.23%` in Full)**, **Top-5 to `74.17%`**, **Top-1 to `55.77%` (Step 2)**, **MRR to `0.6427` (Step 2)**, and **Macro F1 to `43.14%`** (+8.31% F1 over NB 5; +2.50% F1 over NB 7)—all executing in under 30 seconds on CPU with zero pretraining contamination.
2. **Exemplar Sharpness vs. Centroid Dilution:** Step 2 (Multi-Shrinkage Fisher LDA with max-exemplar matching) achieved the highest Top-1 (`55.77%`) and MRR (`0.6427`). Adding global/viewpoint centroid averaging and NB 5 linear logits in Step 3 boosted Top-10 recall (`80.69%`) but diluted Top-1 precision (`53.29%`), proving that averaging diverse camera angles into a single mean vector blurs fine-grained exemplar matches.
3. **The Two Fundamental Bottlenecks of the NB 5/6 Cached Backbone:**
   - **Chirality Corruption (`RandomHorizontalFlip` in NB 5):** Whale shark left and right flanks are asymmetric. Training with random horizontal flips in Notebook 5 forced convolutional filters to treat inverted left-flank spot patterns as valid right-flank patterns.
   - **Spatial Grid Collapse (`AdaptiveAvgPool2d(1)`):** Averaging the `7 × 7 × 1280` convolutional feature map into a single 1D vector destroys the relative 2D spatial coordinates of dorsal vs. ventral spots and mixes foreground spots with background water.

---

## 📏 Evaluation Metrics

**Classification Task (Notebooks 5, 9, 11):**
- **Top-1 & Top-5 Accuracy:** Percentage of queries where the true class is the highest or within the top 5 softmax logits.
- **Macro-Averaged Precision, Recall, and F1-Score:** Unweighted mean across classes, penalizing poor performance on rare tail identities equally with frequent identities.
- **Multiclass ROC-AUC:** Computed in subset experiments where all evaluated classes are present.

**Identity-Level Retrieval Task (Notebooks 6, 7, 12, 13, 14):**
- **Unique-Identity Top-1, Top-5, and Top-10 Accuracy:** Gallery images are grouped by whale shark identity using maximum similarity aggregation so each shark appears once in the candidate ranking[cite: 10, 11].
- **Mean Reciprocal Rank (MRR):** $\text{MRR} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}$, capturing how close the true identity is to Rank 1[cite: 10, 11].
- **Macro Precision, Recall, and F1 (Top-1 Retrieval):** Evaluated on the Rank-1 retrieved identity across all 1,533 test queries.
- **Cumulative Matching Characteristic (CMC) Curve:** Plots identification rate from Rank $k = 1$ to $k = 20$[cite: 10].

---

## 🛠️ Technology Stack

- **Core Environment:** Python 3.12, Jupyter Notebook, Anaconda (CPU-optimized multi-threading for 16 GB RAM laptop hardware)[cite: 10, 11]
