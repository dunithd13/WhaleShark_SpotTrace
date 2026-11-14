# 🐋 Whale Shark Re-Identification Using Deep Learning

A research project exploring individual whale shark identification from photographic spot patterns using deep learning, embedding-based retrieval, metric learning, discriminant subspace projection, and controlled dataset experiments.

**Research status:** In progress. The original baseline models have been implemented alongside additional full-dataset architecture and metric-space experiments. The project is investigating both controlled image-count subset performance and contamination-free metric learning extensions on the full 543-identity dataset.

---

## 📌 Project Overview

Whale sharks (*Rhincodon typus*) have distinctive body spot patterns that can help researchers recognize individuals across encounters. This project investigates computer-vision methods for matching whale shark photographs to previously recorded individuals. The long-term motivation is to support non-invasive wildlife monitoring and marine conservation by making photographic re-identification more efficient for researchers.

The project began with dataset exploration, image cropping, and metadata preparation. Four primary modeling paradigms have been explored on the prepared dataset:
1. **EfficientNet-B0 classification** — predicts an identity from the known classes.
2. **Embedding-based retrieval** — converts each image into a numerical feature vector and retrieves the most similar known identities.
3. **Triplet-Loss metric learning** — trains an embedding network to bring images of the same shark closer together and push images of different sharks farther apart.
4. **Discriminant metric learning & viewpoint-aware re-ranking** — refines contamination-free EfficientNet-B0 representations using power-law normalization, multi-shrinkage Fisher Linear Discriminant Analysis (LDA), residual cosine-margin adaptation, and anatomical viewpoint priors.

The initial experiments showed that performance may be affected by the highly uneven number of images available for different individuals, as well as ambient underwater background variations and anatomical viewpoint differences (`left`, `right`, `back`). Following supervisor feedback, one branch of the project creates six experimental subsets by selecting individuals according to their total image counts, while the full-dataset branch investigates pretrained architectures, benchmark-contamination risks, and discriminant metric space post-processing.

---

## 🎯 Research Objectives

- Explore the Whale Shark ID image and annotation dataset and verify the identity metadata.
- Prepare cropped images and reproducible train/test metadata.
- Establish baseline results for classification, embedding retrieval, and Triplet Loss.
- Investigate the effect of the available number of images per individual on model performance across six controlled image-count ranges.
- Evaluate additional pretrained backbones (`MobileNetV3-Large`, `MegaDescriptor-T-224`) while auditing potential pretraining dataset overlap[cite: 10, 11].
- Develop contamination-free metric learning and subspace projection pipelines on pure `EfficientNet-B0` representations to improve identity-level retrieval without pretraining leakage.
- Support a transparent, reproducible workflow that may contribute to future marine-conservation applications.

---

## 🗂️ Notebook Guide

The notebooks form a sequential workflow. The names below are the recommended repository names; update the links if the actual notebook filenames differ.

| Notebook | Purpose | Main outputs |
| :--- | :--- | :--- |
| `01_Dataset_Understanding_EDA.ipynb` | Introduces the dataset, its folder structure, COCO JSON format, image metadata, annotation fields, and identity field. | Initial data checks and dataset-understanding notes. |
| `02_Advanced_EDA_Identity_Distribution.ipynb` | Explores individual-image counts, class imbalance, viewpoints, image dimensions, missing information, and relevant visual patterns. | EDA tables and plots that motivate controlled experiments. |
| `03_Image_Cropping_and_Preprocessing.ipynb` | Uses the annotations to prepare cropped whale-shark images and checks that images and metadata correspond. | Cropped images and preprocessing checks. |
| `04_Dataset_Preparation.ipynb` | Builds the modelling metadata, associates each row with an image path and identity, encodes labels, and creates the original train/test split. | Prepared CSV metadata and original baseline split. |
| `05_Model1_EfficientNet_Classification.ipynb` | Trains an EfficientNet-B0 multi-class classifier on the original prepared dataset. | Classification checkpoint, training curves, and classification metrics. |
| `06_Model2_Embedding_Retrieval.ipynb` | Uses the trained EfficientNet-B0 as a feature extractor, calculates image embeddings, and searches for similar identities with cosine similarity. Results are aggregated to rank unique identities. | Saved embeddings, Top-K retrieval scores, MRR, CMC and retrieval examples. |
| `07_Model3_TripletLoss_ReID.ipynb` | Fine-tunes an embedding model with Triplet Loss and anchor-positive-negative relationships to learn a more discriminative feature space. | Triplet-loss curve, embeddings, retrieval metrics and model comparisons. |
| `08_Experimental_Dataset_Subsets.ipynb` | Implements the supervisor-guided experimental design. It counts images per individual, selects whole identities that fall within each requested inclusive range, creates stratified train/test splits, and summarizes each subset. | Six subsets under `balanced_experiments/`, each with `dataset.csv`, `train.csv`, and `test.csv`, plus summary tables and distribution plots. |
| `09_Model1_Balanced_Dataset_Experiments.ipynb` | Trains the same EfficientNet-B0 classification baseline on each of the six experimental subsets, using a consistent initial configuration. | Per-range model checkpoints, metrics, loss/accuracy curves, ROC curves where valid, and a combined comparison table. |
| `10_KerasHub_EfficientNetB1_Experiment.ipynb` | Investigates a KerasHub EfficientNet-B1 pretrained model on the full prepared dataset as an additional architecture experiment. Treated as an attempted implementation rather than a completed benchmark due to custom data-sequence compatibility issues. | Environment/dependency checks, model configuration and training diagnostics. |
| `11_MobileNetV3_Large_Whale_Shark_FullDataset.ipynb` | Trains a pretrained Torchvision MobileNetV3-Large model on the full 543-identity prepared dataset using a train/validation split drawn from training data, classifier-head training followed by fine-tuning, and evaluates classification and retrieval. | Best model checkpoint, training history and curves, classification metrics, extracted embeddings, Top-K retrieval metrics and CMC results. |
| `12_MegaDescriptor_T224_Whale_Shark_ReID.ipynb` | Evaluates the pretrained MegaDescriptor-T-224 model from the Hugging Face Hub as a frozen feature extractor on the full prepared dataset, ranking candidate identities via cosine similarity. | Cached 768-dimensional embeddings, Top-1/Top-5/Top-10 retrieval scores, MRR, CMC and qualitative retrieval examples. |
| `13_MegaDescriptor_Adapted_Whale_Shark_ReID.ipynb` | Extends Notebook 12 by adapting MegaDescriptor embeddings with a trainable projection/classification head, batch-hard Triplet Loss, and a cosine classifier selected via validation retrieval performance. | Cached embeddings, adapted model checkpoint, training history, validation retrieval metrics, and comparison framework (final run pending kernel memory optimization). |
| `14_Pure_EfficientNetB0_Discriminant_ReID.ipynb` | Implements a contamination-free metric space optimization pipeline strictly on the fine-tuned EfficientNet-B0 representations from Notebooks 5–6. Evaluates power-law feature de-bursting, multi-shrinkage Fisher LDA subspace projection, a 1280-D residual cosine-margin adapter, anatomical viewpoint priors (`left`/`right`/`back`), and reciprocal query expansion. | Step-by-step ablation study table, adapted checkpoint, Top-1/Top-5/Top-10 and MRR scores, CMC progression curves, and per-query rankings[cite: 10, 11]. |

---

## 📊 Dataset

The project uses the **Whale Shark ID** dataset listed by **LILA BC**. The local working annotations are in COCO-style JSON format and include image records, bounding boxes, viewpoints, and individual identity metadata.

### Local working dataset
The current prepared metadata has been observed to contain:
- **7,693 annotated image records** in the local working set (`6,160` training gallery images and `1,533` test query images in the Notebook 4 split)
- **543 unique whale-shark identities** (`460` represented in the test query split)
- **Bounding-box and anatomical viewpoint fields** (`left`, `right`, `back`)
- **Cropped whale-shark images** used as model inputs

Counts can differ between the complete dataset release and a particular local processed version. The counts above describe this project's current working metadata, not a claim about every version of the source dataset.

### Data access and responsible use
The original images, cropped images, and large annotation archives are **not included in this Git repository**. Users must obtain the dataset from its source and comply with the source dataset's terms. Do not redistribute the image collection unless its licence and permissions explicitly allow this.

The notebooks were initially developed using local Windows paths. To run them on another computer, update the project-root configuration or adapt the code to use relative paths. CSV files containing absolute paths such as `D:\...` will not work automatically on another machine[cite: 10, 11].

---

## ⚖️ Experimental Design: Image-Count Ranges

The original dataset is highly imbalanced: some individuals have few images, while others have many. Following supervisor feedback, six datasets are being created by selecting **whole individuals** according to how many images each identity has in the source metadata.

| Experiment ID | Inclusive image-count range per individual |
| :--- | :--- |
| `20_40` | 20–40 images |
| `20_60` | 20–60 images |
| `20_100` | 20–100 images |
| `10_20` | 10–20 images |
| `10_60` | 10–60 images |
| `10_100` | 10–100 images |

**Selection rule:** an identity is included only if its total image count in the source dataset falls within the requested inclusive range. All images belonging to a selected identity are retained; images are not randomly discarded just to force every class to have the same number. As a result, these are controlled identity subsets, not perfectly equal-sized classes. The ranges overlap and are separate experiments, not mutually exclusive partitions.

Notebook 8 performs selection **before** splitting each subset into training and test data. The current design uses a stratified 80:20 image split so the same eligible identities appear in both sets. This evaluates **closed-set identification/retrieval** for known identities. It does not by itself establish performance on completely unseen identities.

### Output structure
```text
balanced_experiments/
├── 20_40/
│   ├── dataset.csv
│   ├── train.csv
│   └── test.csv
├── 20_60/
│   ├── dataset.csv
│   ├── train.csv
│   └── test.csv
├── 20_100/
│   ├── dataset.csv
│   ├── train.csv
│   └── test.csv
├── 10_20/
│   ├── dataset.csv
│   ├── train.csv
│   └── test.csv
├── 10_60/
│   ├── dataset.csv
│   ├── train.csv
│   └── test.csv
├── 10_100/
│   ├── dataset.csv
│   ├── train.csv
│   └── test.csv
├── experiment_summary.csv
└── split_summary.csv
