# 🦈 Whale Shark Individual Re-Identification

### Assessing Dataset Inclusion Policies for Deep Learning-Based Whale Shark Individual Re-Identification: An Identity-Disjoint, Matched Evaluation

<p align="center">
  <img src="https://img.shields.io/badge/Research-Wildlife%20AI-168B75?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Task-Individual%20Re--Identification-2674C8?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Backbone-EfficientNet--B0-orange?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Framework-PyTorch-EE4C2C?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Evaluation-Identity--Disjoint-success?style=for-the-badge" />
</p>

<p align="center">
  <b>Artificial Intelligence × Computer Vision × Marine Biology × Wildlife Conservation</b>
</p>

---

## 📌 Project Overview

This research investigates how dataset composition and individual-level photograph availability influence deep-learning-based whale shark individual re-identification.

The study uses the **LILA BC Whale Shark ID dataset**, which contains photographic records of individually identified whale sharks (*Rhincodon typus*). Individual whale sharks can be distinguished through their characteristic skin spot patterns, providing a natural biometric feature for photographic identification.

A major challenge in wildlife photo-identification datasets is the unequal distribution of photographs across individuals. Some animals are photographed repeatedly, whereas others may have only one or two recorded sightings.

This creates an important research question:

**Does retaining more individuals and more photographs necessarily improve deep-learning-based individual re-identification?**

To investigate this, three dataset-inclusion conditions were established:

1. **Minimum 2 photographs per identity:** Singleton identities are excluded.
2. **Minimum 3 photographs per identity:** Singleton and two-image identities are excluded.
3. **Complete dataset:** All identities are retained, including singleton identities, which are assigned exclusively to training.

Each condition uses the same EfficientNet-B0 backbone, a common training configuration, raw cosine-similarity retrieval, and an established discriminative feature-refinement pipeline.

A final matched evaluation compares all six retrieval configurations using exactly the same test identities and photographs.

The experimental programme prioritises identity-disjoint evaluation to investigate generalisation to whale shark individuals that are unseen during classifier training.

---

## 🎯 Research Objective

The primary objective is to investigate the relationship between dataset-inclusion policies and deep-learning-based whale shark individual re-identification performance under an identity-disjoint evaluation protocol.

### Primary Research Question

> How do minimum per-individual photograph thresholds and the inclusion of singleton identities influence EfficientNet-B0-based whale shark individual re-identification performance under identity-disjoint evaluation?

### Research Questions

- How does excluding singleton identities influence training and retrieval performance?
- How does increasing the minimum photograph requirement from two to three affect model performance?
- Does retaining all available identities, including singleton identities, necessarily improve re-identification?
- Does discriminative feature refinement consistently improve retrieval performance?
- How do the three dataset conditions compare when evaluated on an identical test population?
- What are the implications of long-tailed photographic distributions for wildlife photo-identification systems?

---

## 🔬 Research Scope and Contributions

The completed experimental programme focuses on a controlled comparison of three dataset-inclusion conditions rather than the introduction of a completely new neural-network architecture.

The main empirical contributions are:

1. **Dataset composition analysis:** Characterisation of an imbalanced whale shark individual-identification dataset containing 543 identities.

2. **Three dataset-inclusion conditions:** Experimental comparison of minimum-two, minimum-three and complete-dataset inclusion policies.

3. **Identity-disjoint evaluation:** Implementation of training, validation and testing partitions in which identities do not overlap.

4. **Deep-learning-based retrieval:** Evaluation of an ImageNet-pretrained EfficientNet-B0 feature extractor using cosine-similarity-based individual retrieval.

5. **Discriminative feature refinement:** Investigation of a multi-stream feature-refinement and viewpoint-aware retrieval pipeline.

6. **Matched evaluation:** Comparison of six retrieval configurations using the same 71 test identities and 1,043 photographs.

7. **Statistical evaluation:** Identity-cluster bootstrap analysis using 5,000 replicates to investigate uncertainty in matched retrieval performance.

**Research positioning:** This is an empirical, data-centric investigation of dataset-inclusion policies in wildlife individual re-identification. It does not claim to introduce a new neural-network architecture or establish state-of-the-art whale shark identification performance.

---

# 🐋 1. Biological and Conservation Background

The whale shark (*Rhincodon typus*) is the world's largest living fish and is recognised through its distinctive pattern of white spots and pale markings across its body.

These patterns provide natural identifying characteristics that can be used to distinguish individual animals.

Photographic identification offers a non-invasive approach to recording individual animals and can support biological investigations such as:

- Population abundance estimation.
- Individual residency analysis.
- Migration and movement studies.
- Long-term sighting histories.
- Population structure investigations.
- Marine wildlife monitoring.

Automating individual identification can potentially reduce the manual effort required to search large photographic databases.

However, reliable individual identification is challenging because photographs are collected under uncontrolled environmental conditions. Viewing angle, underwater lighting, photographic quality, visibility and the amount of the animal's body captured can vary considerably.

An additional difficulty is the unequal number of photographic records available for different individuals.

This research investigates one important aspect of that problem: how different dataset-inclusion policies relate to deep-learning-based re-identification performance.

**Important:** The experiments evaluate image-based identification performance. They do not directly estimate whale shark population abundance, migration, residency or conservation outcomes.

---

# 📂 2. Dataset Description

## 2.1 LILA BC Whale Shark ID Dataset

The research uses the publicly documented **Whale Shark ID dataset from LILA BC (Labeled Information Library of Alexandria: Biology and Conservation)**.

Dataset source:

- [LILA BC – Whale Shark ID](https://lila.science/datasets/whale-shark-id)

The dataset was developed through collaborative whale shark data collection and population-monitoring activities associated with Ningaloo Marine Park, Western Australia.

The source collection covers observations from 1995–2008.

According to the LILA BC dataset documentation:

| Dataset attribute | Information |
|---|---:|
| Species | Whale shark (*Rhincodon typus*) |
| Original collected photographs | 7,888 |
| Whale shark encounters | 2,441 |
| Identified individuals | 543 |
| Named sightings exported | 7,693 |
| Contributors | 464 |
| Annotation format | Microsoft COCO |
| Geographic context | Ningaloo Marine Park, Western Australia |
| Collection period | 1995–2008 |

The dataset provides bounding-box annotations, individual identity labels, source-image metadata and viewpoint information.

The dataset includes photographic records representing left, right and other viewing orientations.

For this research, the processed COCO annotation file contained:

- 7,693 image records.
- 7,693 identity annotations.
- 543 unique individual identities.

The identity label was obtained from the annotation field `name` and joined with the corresponding image record using `image_id`.

The experimental dataset consists of the 7,693 annotated records used in the project, rather than the entire original collection of 7,888 photographs.

## 2.2 Individual Image-Count Distribution

The dataset exhibits a strongly imbalanced distribution in the number of photographs available per individual.

Important observations include:

| Observation | Count |
|---|---:|
| Singleton identities | 31 |
| Identities with exactly two photographs | 45 |
| Total identities | 543 |
| Total experimental image records | 7,693 |
| Maximum photographs associated with one identity | 154 |

This long-tailed distribution motivates the three dataset-inclusion experiments.

The presence of singleton and low-frequency identities is particularly important because these individuals cannot provide the same amount of positive photographic variation as frequently observed individuals.

---

# 🧪 3. Experimental Dataset Conditions

Three separate experimental conditions were established.

## 3.1 Condition A — Minimum 2 Photographs per Identity

The minimum-two condition removes identities with only one photograph.

- Singleton identities removed: 31.
- Remaining identities: 512.
- Remaining photographs: 7,662.

Every retained identity has at least two photographs, allowing positive leave-one-out retrieval queries.

## 3.2 Condition B — Minimum 3 Photographs per Identity

The minimum-three condition removes both singleton and two-image identities.

- Singleton identities removed: 31.
- Two-image identities removed: 45.
- Total excluded identities: 76.
- Total excluded photographs: 121.
- Remaining identities: 467.
- Remaining photographs: 7,572.

Every retained identity has at least three photographs.

## 3.3 Condition C — Complete Dataset

The complete condition retains all identities and photographs.

- Total identities: 543.
- Total photographs: 7,693.
- Singleton identities: 31.

The 31 singleton identities are included exclusively in the training partition.

Singleton identities cannot participate as positive LOO test identities because excluding their only photograph from the gallery would leave no positive reference photograph.

This condition therefore preserves all dataset records while ensuring that validation and test identities remain suitable for LOO evaluation.

---

## 3.4 Dataset Condition Summary

| Condition | Identities | Photographs | Inclusion rule |
|---|---:|---:|---|
| Minimum 2 | 512 | 7,662 | At least 2 photographs |
| Minimum 3 | 467 | 7,572 | At least 3 photographs |
| Complete | 543 | 7,693 | All identities retained |

### Dataset Partitioning

The following table presents the final identity-disjoint partition sizes.

| Condition | Partition | Identities | Photographs |
|---|---|---:|---:|
| Minimum 2 | Training | 358 | 5,410 |
| Minimum 2 | Validation | 77 | 1,197 |
| Minimum 2 | Testing | 77 | 1,055 |
| Minimum 3 | Training | 326 | 5,346 |
| Minimum 3 | Validation | 70 | 1,183 |
| Minimum 3 | Testing | 71 | 1,043 |
| Complete | Training | 389 | 5,441 |
| Complete | Validation | 77 | 1,197 |
| Complete | Testing | 77 | 1,055 |

The original assignments of retained multi-image identities were preserved across conditions.

For the complete condition, the 31 singleton identities were added to training without changing the assignments of the existing 512 multi-image identities.

### Dataset Comparison Visualization

The following visualisation should illustrate the differences in retained identities, photographs and partition sizes:

![Dataset composition and identity-disjoint partition sizes](docs/figures/dataset_conditions_and_splits.png)

*Replace this image path with the corresponding figure exported from the dataset preparation analysis.*

---

# 🔐 4. Identity-Disjoint Evaluation Protocol

Identity leakage is a major methodological concern in animal individual re-identification.

If photographs of the same individual appear in both training and testing, the model may learn identity-specific information during training. This can produce overly optimistic evaluation results.

To address this issue, the final experimental pipeline uses identity-disjoint training, validation and testing partitions.

## 4.1 Partition Roles

| Partition | Purpose |
|---|---|
| Training | EfficientNet-B0 training and fitting of refinement transformations |
| Validation | Checkpoint selection, hyperparameter selection and retrieval configuration selection |
| Testing | Final held-out retrieval evaluation |

Every identity belongs to exactly one partition.

All photographs belonging to an individual are retained within that individual's assigned partition.

## 4.2 Leakage Prevention

The final experimental pipeline checks:

- No identity overlap between training, validation and testing.
- No image-ID overlap between partitions.
- No image-path overlap between partitions.
- All fitted statistical transformations are estimated using training data only.
- Validation identities are used for checkpoint and configuration selection.
- Test identities are not used for model training or refinement-parameter selection.
- Every LOO query is excluded from its own gallery.

The test candidate identities are therefore unseen during classifier training.

## 4.3 Leave-One-Out Retrieval

The evaluation uses a closed-set leave-one-out (LOO) retrieval protocol.

For every held-out test photograph:

1. The photograph is selected as a query.
2. The query is excluded from its own gallery.
3. Remaining photographs from the held-out test cohort form the gallery.
4. Candidate identities are ranked according to similarity scores.
5. The correct identity's retrieval rank is recorded.

Other photographs of the same test identity remain in the gallery.

This allows positive reference photographs to exist for each evaluated query.

**Evaluation distinction:** This is closed-set LOO re-identification on identities unseen during classifier training. It is not open-set identification, and it does not evaluate rejection of completely unknown individuals absent from the gallery.

### Encounter-Level Limitation

Identity-, image-ID- and image-path-level separation were audited.

However, encounter/source-level independence was not established. Images from the same encounter may therefore be represented within a partition.

The results should consequently be described as identity-disjoint evaluation, not encounter-independent evaluation.

---

# 🧠 5. Deep Learning Methodology

## 5.1 EfficientNet-B0 Feature Extractor

All three dataset conditions use the same ImageNet-pretrained EfficientNet-B0 architecture.

The model serves as a supervised identity-discrimination feature extractor.

The pooled representation produces a 1,280-dimensional image embedding.

A dropout layer and a linear classification head are used for identity classification during training.

The number of classifier outputs depends on the number of training identities:

| Condition | Training identity classes |
|---|---:|
| Minimum 2 | 358 |
| Minimum 3 | 326 |
| Complete | 389 |

The classifier is used to learn discriminative identity representations. Image retrieval is subsequently performed using extracted features rather than relying only on the softmax classification decision.

## 5.2 Training Configuration

All three conditions use the same recorded training configuration.

| Training parameter | Configuration |
|---|---|
| Architecture | EfficientNet-B0 |
| Pretrained weights | ImageNet |
| Feature dimension | 1,280 |
| Classifier | Dropout + linear layer |
| Dropout probability | 0.20 |
| Input resolution | 224 × 224 RGB |
| Batch size | 16 |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Loss function | Cross-entropy |
| Maximum epochs | 10 |
| Early-stopping patience | 3 |
| Random seed | 42 |
| Training device | CPU |
| Horizontal flipping | Not used |

### Training Augmentation

The following training transformations were applied:

- Random rotation up to ±10 degrees.
- Brightness jitter of 0.2.
- Contrast jitter of 0.2.

Evaluation preprocessing used resizing to 224 × 224, tensor conversion and ImageNet normalization.

Horizontal flipping was not applied because left and right body-side appearance may carry different identity evidence.

## 5.3 Training Environment

Recorded environment:

| Component | Version |
|---|---|
| Python | 3.12.8 |
| PyTorch | 2.13.0+cpu |
| Execution device | CPU |
| Backbone | Torchvision EfficientNet-B0 |

All three training runs completed the maximum ten epochs.

Early stopping was not triggered.

The selected checkpoint was epoch 10 in all conditions.

Checkpoint selection prioritised validation macro Top-1, using validation MRR as the tie-breaker.

---

# 📈 6. Training Results

The training curves show declining training loss and improving validation macro Top-1 across all three conditions.

## 6.1 Training History Summary

| Condition | Training loss (E1 → E10) | Training accuracy (E1 → E10) | Best validation macro Top-1 | Selected epoch |
|---|---:|---:|---:|---:|
| Minimum 2 | 5.357 → 1.257 | 5.2% → 75.2% | 52.12% | 10 |
| Minimum 3 | 5.332 → 1.272 | 4.8% → 74.5% | 53.24% | 10 |
| Complete | 5.413 → 1.342 | 5.1% → 72.0% | 52.81% | 10 |

All runs exhibited continued validation improvement through the tenth epoch.

![EfficientNet-B0 training and validation curves](docs/figures/training_curves_three_conditions.png)

*Training loss and validation macro Top-1 across ten epochs.*

---

# 🔎 7. Raw Cosine-Similarity Retrieval

The first retrieval approach establishes the raw EfficientNet-B0 embedding baseline.

## 7.1 Retrieval Procedure

For every query photograph:

1. Extract the 1,280-dimensional EfficientNet-B0 embedding.
2. Apply L2 normalisation to the image embedding.
3. Calculate cosine similarity between query and gallery embeddings.
4. Exclude the query from its own gallery.
5. Aggregate image similarities at identity level using maximum gallery-image similarity.
6. Rank the candidate identities.

The identity-level similarity score is based on the most similar available gallery photograph belonging to each candidate identity.

This establishes a common retrieval baseline before applying discriminative refinement.

---

# 🧬 8. Discriminative and Viewpoint-Aware Feature Refinement

The second retrieval pipeline extends the raw EfficientNet-B0 representation through a multi-stream feature-refinement approach.

The objective is to investigate whether feature normalisation, dimensionality reduction, discriminative adaptation, LDA projections, viewpoint-conditioned evidence and query expansion improve the retrieval ranking.

All fitted transformations and learned refinement parameters are derived from training identities only.

## 8.1 Refinement Components

| Component | Implementation |
|---|---|
| Signed power normalisation | Exponents 0.38, 0.50 and 0.68 |
| Classifier-derived channel weighting | Channel importance derived from classifier weights |
| PCA | 512 components |
| Damped whitening | Training-fitted PCA and whitening |
| Residual cosine-margin adapter | Learned discriminative residual representation |
| Shrinkage LDA | Four projection streams |
| Centroid evidence | Global and viewpoint-conditioned centroids |
| Multi-stream scoring | Multiple feature and classifier-response streams |
| Query expansion | Four nearest gallery neighbours |

### Residual Cosine-Margin Adapter

| Parameter | Value |
|---|---:|
| Training epochs | 20 |
| Batch size | 128 |
| Learning rate | 0.0007 |
| Weight decay | 0.0001 |
| Cosine margin | 0.18 |
| Feature scale | 30 |
| Residual scale | 0.30 |

### Shrinkage LDA

Four LDA streams were implemented using the following shrinkage values:

```text
0.09
0.16
0.26
0.40
```

The corresponding stream weights were:

```text
1.25
1.40
1.35
1.10
```

### Master Feature Dimensions

The master representation dimensions differ because classifier-response profile dimensions depend on the number of training identity classes.

| Condition | Master representation |
|---|---:|
| Minimum 2 | 7,212 dimensions |
| Minimum 3 | 6,956 dimensions |
| Complete | 7,460 dimensions |

## 8.2 Validation-Based Configuration Selection

Four combinations of two optional retrieval settings were compared using validation identities:

- Explicit viewpoint score prior: enabled or disabled.
- Query expansion: enabled or disabled.

The selected configuration in all three conditions was:

```text
Viewpoint prior: False
Query expansion: True
```

The viewpoint-conditioned centroid representation remained part of the multi-stream feature system.

Configuration selection was performed using validation macro Top-1, with macro MRR as the tie-breaker.

The test set was not used to select the refinement configuration.

---

# 📊 9. Condition-Specific Test Results

The following results report the original held-out test evaluation for each condition using its respective test cohort.

These results are useful for understanding the performance of each complete experimental track.

However, because the test cohorts differ, these values should not be interpreted as a controlled comparison between conditions.

## 9.1 Condition-Specific Retrieval Performance

All values are percentages.

| Method | Test identities / images | Micro Top-1 | Macro Top-1 | Macro Top-5 | Macro MRR | Macro mAP | Pairwise AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Min2 Raw | 77 / 1,055 | 63.22 | 57.51 | 81.09 | 68.04 | 30.14 | 73.38 |
| Min2 Refined | 77 / 1,055 | 62.65 | 57.23 | 80.19 | 67.39 | 30.51 | 75.34 |
| Min3 Raw | 71 / 1,043 | 61.84 | 56.20 | 82.99 | 67.75 | 27.91 | 73.34 |
| Min3 Refined | 71 / 1,043 | 62.61 | 54.84 | 81.99 | 66.86 | 28.85 | 75.12 |
| Complete Raw | 77 / 1,055 | 60.09 | 55.69 | 80.35 | 66.51 | 30.42 | 74.07 |
| Complete Refined | 77 / 1,055 | 61.90 | 55.68 | 79.86 | 66.62 | 31.16 | 74.47 |

## 9.2 Interpretation of Condition-Specific Results

### Minimum 2

Raw retrieval achieved 63.22% micro Top-1 and 57.51% macro Top-1.

Refinement slightly reduced both Top-1 values but improved macro mAP and verification performance.

### Minimum 3

Raw retrieval achieved 61.84% micro Top-1 and 56.20% macro Top-1.

Refinement increased micro Top-1 to 62.61%, but reduced macro Top-1 to 54.84%.

Macro mAP and pairwise verification AUC improved.

### Complete Dataset

Raw retrieval achieved 60.09% micro Top-1 and 55.69% macro Top-1.

Refinement increased micro Top-1 to 61.90%, while macro Top-1 remained effectively unchanged at 55.68%.

Macro mAP increased from 30.42% to 31.16%.

Overall, these condition-specific results show that refinement changes the retrieval metric profile rather than consistently improving every evaluation metric.

![Condition-specific raw versus refined retrieval](docs/figures/condition_specific_raw_vs_refined.png)

---

# ⚖️ 10. Matched Three-Condition Comparison

## 10.1 Motivation

The original condition-specific test evaluations contain different test populations.

| Condition | Original test identities | Original test images |
|---|---:|---:|
| Minimum 2 | 77 | 1,055 |
| Minimum 3 | 71 | 1,043 |
| Complete | 77 | 1,055 |

A direct comparison of the original results could therefore mix retrieval-method differences with changes in evaluation-cohort composition.

To address this issue, a final matched evaluation was conducted.

The Minimum 3 test cohort was used as the common reference because it is a subset of the other two held-out test cohorts.

## 10.2 Common Evaluation Population

| Partition | Identities | Images |
|---|---:|---:|
| Common validation | 70 | 1,183 |
| Common test | 71 | 1,043 |

For Minimum 2 and Complete, six two-image test identities and their 12 photographs were excluded from the matched evaluation.

All six methods were evaluated with:

- Identical query photographs.
- Identical candidate identities.
- Identical candidate identity ordering.
- Identical per-identity gallery image counts.
- Query-to-self exclusion.

The matched comparison includes:

1. Minimum 2 Raw.
2. Minimum 2 Refined.
3. Minimum 3 Raw.
4. Minimum 3 Refined.
5. Complete Raw.
6. Complete Refined.

## 10.3 Matched Retrieval Metrics

All values are percentages.

| Method | Micro Top-1 | Macro Top-1 | Micro Top-5 | Macro Top-5 | Micro Top-10 | Macro Top-10 | Micro MRR | Macro MRR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Min2 Raw | 63.47 | **57.63** | 85.81 | 80.55 | 92.81 | 87.38 | 73.34 | 67.75 |
| Min2 Refined | 63.28 | 57.40 | 85.91 | 80.12 | **93.29** | **88.80** | 73.09 | 67.61 |
| Min3 Raw | 61.84 | 56.20 | **86.77** | **82.99** | 92.43 | 88.46 | 72.59 | **67.75** |
| Min3 Refined | 62.61 | 54.84 | 86.19 | 81.99 | 92.43 | 88.38 | **73.14** | 66.86 |
| Complete Raw | 60.12 | 54.15 | 84.37 | 79.43 | 91.37 | 85.63 | 70.77 | 65.24 |
| Complete Refined | 62.42 | 55.51 | 83.80 | 78.83 | 91.37 | 85.36 | 72.17 | 66.06 |

### Key Observations

- Minimum 2 Raw achieved the highest matched macro and micro Top-1 identification performance.
- Minimum 3 Raw achieved the highest matched macro and micro Top-5.
- Minimum 2 Refined achieved the highest macro and micro Top-10.
- Minimum 2 Raw and Minimum 3 Raw obtained equal macro MRR.
- Complete Refined improved its own matched micro and macro Top-1 relative to Complete Raw.
- No single condition or retrieval pipeline dominated all metrics.

![Matched cohort Top-1 comparison](docs/figures/matched_top1_comparison.png)

![Matched macro retrieval metrics](docs/figures/matched_macro_retrieval_metrics.png)

## 10.4 Matched Image Retrieval and Verification Metrics

| Method | Image mAP Micro | Image mAP Macro | Identity OVR AUC Macro | Identity OVR AUC Micro | Pairwise Verification AUC |
|---|---:|---:|---:|---:|---:|
| Min2 Raw | 23.22 | 26.69 | 94.50 | 95.65 | 73.31 |
| Min2 Refined | 25.00 | 28.63 | 95.72 | 96.85 | 75.33 |
| Min3 Raw | 23.30 | 27.91 | 94.33 | 95.79 | 73.34 |
| Min3 Refined | 24.92 | **28.85** | 95.76 | **96.87** | 75.12 |
| Complete Raw | 22.71 | 26.15 | 92.99 | 95.03 | 74.08 |
| Complete Refined | 24.14 | 27.53 | 94.66 | 96.30 | 74.47 |

### Important Finding: Refinement and Average Precision

Refinement increased macro image-level mAP in all three dataset conditions:

| Condition | Raw Macro mAP | Refined Macro mAP | Difference |
|---|---:|---:|---:|
| Minimum 2 | 26.69% | 28.63% | +1.94 pp |
| Minimum 3 | 27.91% | 28.85% | +0.94 pp |
| Complete | 26.15% | 27.53% | +1.38 pp |

This indicates that the refinement procedure improved average precision in the matched evaluation, although the corresponding Top-1 and Top-5 changes were not uniformly positive.

---

# 📐 11. Statistical Analysis

## 11.1 Paired Identity-Cluster Bootstrap

To estimate uncertainty in the matched comparison, an identity-cluster bootstrap procedure was used.

Configuration:

| Setting | Value |
|---|---|
| Bootstrap replicates | 5,000 |
| Sampling unit | Test identity |
| Number of test identities | 71 |
| Confidence interval | 95% percentile interval |
| Compared metrics | Five macro retrieval metrics |
| Multiple-comparison correction | Not applied |

Identity-level resampling preserves the grouping of query outcomes belonging to the same individual.

This is more appropriate for the primary matched retrieval comparison than treating every query or pairwise image comparison as an independent observation.

## 11.2 Bootstrap Results

Seven of the 45 unadjusted confidence intervals excluded zero.

| Contrast | Metric | Difference (percentage points) | Unadjusted 95% CI |
|---|---|---:|---:|
| Complete Raw − Min3 Raw | Macro Top-5 | -3.56 | [-6.68, -0.44] |
| Complete Raw − Min3 Raw | Macro mAP | -1.75 | [-3.38, -0.17] |
| Complete Refined − Min2 Refined | Macro Top-10 | -3.44 | [-6.15, -0.88] |
| Complete Refined − Min3 Refined | Macro Top-5 | -3.16 | [-6.59, -0.02] |
| Complete Refined − Min3 Refined | Macro Top-10 | -3.02 | [-5.51, -0.60] |
| Min2 Refined − Min2 Raw | Macro mAP | +1.94 | [+0.80, +3.30] |
| Complete Refined − Complete Raw | Macro mAP | +1.38 | [+0.12, +2.65] |

**Statistical interpretation:** These are exploratory signals because 45 comparisons were examined without multiple-comparison correction. They should not be presented as definitive evidence of condition-wide improvement.

![Paired identity-bootstrap confidence intervals](docs/figures/paired_identity_bootstrap.png)

## 11.3 Viewpoint-Wise Evaluation

The matched test population contained:

| Viewpoint | Query photographs | Represented identities |
|---|---:|---:|
| Back | 27 | 15 |
| Left | 588 | 71 |
| Right | 428 | 67 |

The back-view subgroup has substantially fewer observations than the left and right groups.

Back-view macro Top-1 values ranged from 32.78% to 40.56% across the six methods.

Because the subgroup contains only 27 query photographs from 15 individuals, viewpoint-specific findings should be interpreted cautiously.

![Matched viewpoint-wise identification performance](docs/figures/viewpoint_performance.png)

---

# 🧩 12. Main Research Findings

The completed experiments support several observations.

### 1. Dataset Inclusion Does Not Guarantee Better Re-Identification

The complete dataset contained the largest number of identities and photographs, but it did not produce the strongest results across the matched retrieval metrics.

### 2. Minimum-Two Filtering Produced Strong Top-1 Retrieval

Minimum 2 Raw obtained:

- 63.47% matched micro Top-1.
- 57.63% matched macro Top-1.

These were the highest Top-1 results among the six compared methods.

### 3. Minimum-Three Filtering Showed Strength in Top-Five Retrieval

Minimum 3 Raw achieved the highest matched Top-5 performance:

- 86.77% micro Top-5.
- 82.99% macro Top-5.

This indicates stronger candidate coverage within the first five retrieved identities in the matched evaluation.

### 4. Discriminative Refinement Improved Macro mAP

Macro image-level mAP increased after refinement in all three conditions.

However, this did not translate into consistent improvements in Top-1 or Top-5.

### 5. Singleton Inclusion Requires Careful Interpretation

The complete condition added 31 singleton identities to the classifier-training population.

These identities contributed supervised classification examples but could not provide positive LOO image pairs.

The complete-condition LDA fitting also produced single-sample covariance warnings, which should be considered when interpreting the refinement results.

### 6. Metric Selection Changes the Apparent Best Condition

Minimum 2 Raw was strongest for Top-1, Minimum 3 Raw was strongest for Top-5, and Minimum 3 Refined was strongest for macro mAP.

Consequently, selecting a dataset-inclusion policy based on only one retrieval metric may lead to incomplete conclusions.

---

# ⚠️ 13. Limitations and Research Considerations

The following limitations are important for interpreting the results.

## 13.1 Encounter-Level Independence

The experiments enforce identity-, image-ID- and path-level separation.

Encounter/source-level independence was not established. The study therefore does not demonstrate encounter-independent generalisation.

## 13.2 Post-Hoc Matched Comparison

The test populations were evaluated in earlier condition-specific experiments.

Notebook 31 therefore provides a matched post-hoc comparison rather than a new untouched confirmatory evaluation.

## 13.3 Different Training Identity Populations

The three conditions contain different numbers of training identities:

- Minimum 2: 358.
- Minimum 3: 326.
- Complete: 389.

Matching the test population does not make these training populations identical.

The results therefore describe associations with dataset-inclusion conditions; they do not isolate a causal effect of singleton inclusion or minimum-image threshold.

## 13.4 Singleton LDA Covariance Warnings

The complete-condition refinement produced 124 single-sample covariance warnings across four LDA models and 31 singleton identities.

Although the models fitted successfully, covariance information for singleton classes is inherently limited.

## 13.5 Single Training Seed

Each EfficientNet-B0 condition used the recorded random seed 42.

The current results do not quantify across-seed variability.

## 13.6 Closed-Set Evaluation

The LOO evaluation assumes that the correct candidate identity is represented in the gallery.

Unknown-individual rejection and open-set recognition were not evaluated.

## 13.7 Query Expansion

Query expansion was applied as an unsupervised retrieval-time operation using the common unlabeled gallery features.

It is therefore a transductive retrieval operation, not a transformation fitted independently of the evaluation gallery.

## 13.8 Viewpoint Sample Size

The back-view subgroup has limited support and does not justify strong subgroup comparisons.

## 13.9 Statistical Multiplicity

The 45 paired bootstrap contrasts were not adjusted for multiple comparisons. The seven intervals excluding zero should be interpreted as exploratory.

## 13.10 Conservation Outcomes

The experiments assess photographic individual re-identification performance.

They do not directly measure population abundance, migration, survival, residency or conservation effectiveness.

---

# 🗂️ 14. Experimental Notebook Guide

The project is organised into sequential notebook-based experiments.

The following notebooks constitute the completed identity-disjoint experimental programme.

## Minimum-Two Condition

| Notebook | Purpose |
|---|---|
| Notebooks 17–20 | Minimum-two identity-disjoint training, feature extraction, raw retrieval and discriminative refinement workflow |
| Notebook 21 | Image-availability impact analysis and model comparison |

## Minimum-Three Condition

| Notebook | Purpose |
|---|---|
| Notebook 22 | Minimum-three dataset preparation and identity-disjoint manifests |
| Notebook 23 | EfficientNet-B0 training |
| Notebook 24 | Raw cosine-similarity LOO retrieval |
| Notebook 25 | Discriminative refinement |
| Notebook 26 | Matched minimum-two versus minimum-three comparison |

## Complete-Dataset Condition

| Notebook | Purpose |
|---|---|
| Notebook 27 | Complete dataset preparation and identity-disjoint manifests |
| Notebook 28 | EfficientNet-B0 training |
| Notebook 29 | Raw cosine-similarity LOO retrieval |
| Notebook 30 | Discriminative refinement |

## Final Comparative Evaluation

| Notebook | Purpose |
|---|---|
| Notebook 31 | Matched three-condition comparison, six-method evaluation, bootstrap analysis and visualisations |

### Important Experimental History

Earlier exploratory notebooks (including the initial image-level split experiments) are retained as part of the research-development history.

The final comparative research results are based on the identity-disjoint experimental programme described above, not on the earlier identity-overlapping exploratory evaluations.

---

# 🔁 15. Reproducibility and Execution

The project uses Jupyter notebooks and locally stored dataset files.

## 15.1 Dataset Preparation

1. Obtain the Whale Shark ID dataset from the official LILA BC source.
2. Extract the COCO annotation file and associated images.
3. Prepare the processed/cropped image directory required by the notebooks.
4. Configure the project and data paths in the notebook configuration cells.
5. Execute the dataset preparation notebook for the relevant condition.
6. Verify the exported manifests before training.

## 15.2 Experimental Execution Order

### Minimum 2

Execute the identity-disjoint minimum-two workflow and Notebook 21 analysis.

### Minimum 3

Execute:

```text
Notebook 22 → Notebook 23 → Notebook 24 → Notebook 25 → Notebook 26
```

### Complete Dataset

Execute:

```text
Notebook 27 → Notebook 28 → Notebook 29 → Notebook 30
```

### Final Comparison

Execute:

```text
Notebook 31
```

The final comparison requires the saved manifests, checkpoints, feature caches, refinement bundles and score outputs from all three conditions.

## 15.3 Reproducibility Requirements

For meaningful reproduction, preserve:

- Original annotation file.
- Cropped-image dataset.
- Dataset manifests.
- Identity-label mappings.
- Model checkpoints.
- Training configuration.
- Feature caches and metadata.
- Refinement bundles.
- Score matrices.
- Evaluation outputs.
- Random seed.
- Software environment.

Do not modify the training/validation/test assignments when reproducing the completed experiments.

---

# 💻 16. Computational Environment

The recorded primary training experiments were executed using:

| Component | Recorded configuration |
|---|---|
| Programming language | Python |
| Python version | 3.12.8 |
| Deep-learning framework | PyTorch 2.13.0+cpu |
| Architecture | Torchvision EfficientNet-B0 |
| Training device | CPU |
| Input resolution | 224 × 224 |
| Feature dimension | 1,280 |
| Training batch size | 16 |
| Random seed | 42 |

The complete dataset and associated image files are relatively large.

The raw dataset is not required to be uploaded to GitHub to make the research code available.

Install compatible package versions using the dependency files provided in the repository, if included. For exact reproduction, use the recorded notebook configurations and saved experiment artifacts.

---

# 📁 17. Repository Organisation

The repository contains the research notebooks, experimental code and supporting documentation.

A recommended logical structure is:

```text
whale-shark-individual-reidentification/
│
├── README.md
│
├── notebooks/
│   ├── 17-21_minimum_two/
│   ├── 22-26_minimum_three/
│   ├── 27-30_complete_dataset/
│   └── 31_matched_comparison/
│
├── data/
│   └── README.md
│
├── results/
│   ├── minimum_two/
│   ├── minimum_three/
│   ├── complete_dataset/
│   └── matched_comparison/
│
├── models/
│
├── docs/
│   ├── experimental_report/
│   └── figures/
│
├── requirements.txt
│
└── LICENSE
```

*This is a suggested logical organisation. Directory names should be aligned with the actual repository layout.*

### Main Experimental Artifacts

The completed experiments produce:

- Dataset manifests.
- Training and validation histories.
- EfficientNet-B0 checkpoints.
- Training, validation and test embeddings.
- Classifier-response profiles.
- Raw cosine similarity matrices.
- Refined identity and pairwise score matrices.
- Per-query retrieval rankings.
- Per-identity performance tables.
- CMC and ROC visualisations.
- Matched comparison tables.
- Paired identity-bootstrap confidence intervals.
- Experiment summary JSON files.

---

# 📊 18. Metrics and Evaluation Definitions

The research uses several complementary metrics.

| Metric | Description |
|---|---|
| Top-1 | Proportion of queries with the correct identity ranked first |
| Top-5 | Proportion of queries with the correct identity within the first five candidates |
| Top-10 | Proportion of queries with the correct identity within the first ten candidates |
| MRR | Mean Reciprocal Rank of the correct identity |
| Image-level mAP | Average precision over gallery photographs for each query |
| Identity OVR ROC-AUC | Ability of identity-level scores to distinguish the true identity from other candidates |
| Pairwise verification ROC-AUC | Ability of pairwise image similarities to distinguish same-individual from different-individual image pairs |
| CMC | Cumulative identification performance across retrieval ranks |

### Micro and Macro Metrics

**Micro metrics** aggregate over individual query photographs. Identities with more query photographs consequently contribute more to the metric.

**Macro metrics** calculate the metric for each identity first and then average across identities.

Macro metrics therefore give each identity equal contribution, which is particularly useful when the number of photographs per individual is highly imbalanced.

### Important Metric Distinction

Identity one-vs-rest ROC-AUC, pairwise verification ROC-AUC and identity-ranking accuracy measure different aspects of performance.

They should not be treated as interchangeable indicators of retrieval quality.

---

# 🌊 19. Biological and Conservation Relevance

Individual whale shark re-identification can provide a foundation for photographic cataloguing and repeated individual observations.

In a practical wildlife-monitoring environment, a reliable individual identification system could potentially support:

- Automated photographic cataloguing.
- Individual sighting-history construction.
- Retrieval of previously documented animals.
- Research into residency and movement patterns.
- Large-scale photographic database management.
- Supporting evidence for population-monitoring studies.

However, these applications depend on reliable identification, appropriate encounter-level validation and integration with biological observation metadata.

The current research provides an evaluation of dataset inclusion policies and retrieval performance. Further validation would be required before applying the system to actual conservation decisions or biological population estimation.

---

# 📚 20. Related Research and References

The following publications provide the biological and methodological context for this project.

### Whale Shark Photo-Identification

**Holmberg, J., Norman, B., & Arzoumanian, Z. (2009).**

Estimating population size, structure, and residency time for whale sharks Rhincodon typus through collaborative photo-identification.

*Endangered Species Research, 7*, 39–53.

https://doi.org/10.3354/esr00186

### Deep Local-Feature Animal Re-Identification

**Nepovinnykh, E., et al. (2024).**

Species-Agnostic Patterned Animal Re-identification by Aggregating Deep Local Features.

*International Journal of Computer Vision, 132*, 4003–4018.

https://doi.org/10.1007/s11263-024-02071-1

### Multi-Image Feature Aggregation and Geometric Similarity

**Nepovinnykh, E., et al. (2025).**

Re-identification of patterned animals by multi-image feature aggregation and geometric similarity.

*IET Computer Vision.*

https://doi.org/10.1049/cvi2.12337

### Animal Re-Identification with Small Datasets

**Algasov, A., Nepovinnykh, E., Zolotarev, F., et al. (2026).**

On Combining Animal Re-Identification Models to Address Small Datasets.

*International Journal of Computer Vision, 134*, Article 96.

https://doi.org/10.1007/s11263-025-02708-9

### Dataset

**LILA BC – Whale Shark ID**

https://lila.science/datasets/whale-shark-id

---

# 📄 21. Research Documentation

The experimental progress report consolidates the completed three-condition programme, including:

- Dataset construction.
- Model training.
- Raw retrieval.
- Discriminative refinement.
- Matched comparison.
- Statistical evaluation.
- Limitations.
- Notebook lineage.

The manuscript is currently under development.

Relevant documentation can be maintained in the repository's `docs/` directory.

---

# ⚠️ 22. Research Status

<details>
<summary><b>Completed experimental programme</b></summary>

| Experimental stage | Status |
|---|---|
| Minimum-two dataset preparation | ✅ Completed |
| Minimum-two EfficientNet-B0 training | ✅ Completed |
| Minimum-two raw retrieval | ✅ Completed |
| Minimum-two refinement | ✅ Completed |
| Minimum-three dataset preparation | ✅ Completed |
| Minimum-three EfficientNet-B0 training | ✅ Completed |
| Minimum-three raw retrieval | ✅ Completed |
| Minimum-three refinement | ✅ Completed |
| Complete dataset preparation | ✅ Completed |
| Complete EfficientNet-B0 training | ✅ Completed |
| Complete raw retrieval | ✅ Completed |
| Complete refinement | ✅ Completed |
| Matched minimum-two/minimum-three comparison | ✅ Completed |
| Matched three-condition comparison | ✅ Completed |
| Research progress report | ✅ Completed |
| Journal manuscript draft | 📝 In preparation |

</details>

<details>
<summary><b>Important outstanding research limitations</b></summary>

- Encounter/source-level independent evaluation has not been established.
- Only one recorded EfficientNet-B0 training seed was used per condition.
- Multiple-comparison correction was not applied to the 45 bootstrap contrasts.
- The complete-condition LDA pipeline generated 124 single-sample covariance warnings.
- Open-set recognition has not been evaluated.
- The test data were examined in earlier condition-specific experiments; the final comparison is post-hoc.
- The three conditions have different training identity populations.
- Independent external validation is not yet available.

These limitations must remain visible when interpreting the results and preparing scientific publications.

</details>

---

# 📝 23. Publication and Research Ethics

The repository supports academic research into wildlife individual re-identification.

Any scientific publication based on these experiments should:

1. Cite the original LILA BC dataset and relevant underlying photo-identification work.
2. Clearly describe all dataset-inclusion conditions.
3. Report the identity-disjoint evaluation protocol.
4. Distinguish closed-set retrieval from open-set recognition.
5. Report macro and micro metrics separately.
6. Disclose the post-hoc nature of the matched test comparison.
7. Document the limitations of encounter-level independence and single-seed training.
8. Avoid claiming direct conservation or population-estimation outcomes that were not experimentally evaluated.

Dataset licensing and repository software licensing are separate matters.

The LILA BC dataset is distributed under the Community Data License Agreement (permissive variant). Users should consult the original dataset documentation for the applicable terms.

The software license for this repository is governed separately by the repository's `LICENSE` file.

---

# 🤝 24. Acknowledgements

We acknowledge the contributors to the LILA BC Whale Shark ID dataset, including the researchers, wildlife observers, tourism operators and citizen-science contributors whose photographic records support whale shark research.

We also acknowledge the research supervision and guidance provided during the development of the three-condition experimental programme.

The work builds upon established research in whale shark photo-identification, animal re-identification, deep feature learning and wildlife conservation technology.

---



---


---

<p align="center">
  <b>Advancing Wildlife Research Through Artificial Intelligence</b>
  <br/>
  <i>Computer Vision for Marine Biology and Conservation</i>
  <br/><br/>
  🦈
</p>
