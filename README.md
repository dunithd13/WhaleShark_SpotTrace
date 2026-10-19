# 🐋 Whale Shark Re-Identification Using Deep Learning

**A research project exploring individual whale shark identification from photographic spot patterns using deep learning, embedding-based retrieval, metric learning, and controlled dataset experiments.**

> **Research status:** In progress. The original baseline models have been implemented. The project is now investigating whether selecting individuals by their available image counts improves performance, followed by experiments with additional pretrained models.

## 📌 Project Overview

Whale sharks (*Rhincodon typus*) have distinctive body spot patterns that can help researchers recognize individuals across encounters. This project investigates computer-vision methods for matching whale shark photographs to previously recorded individuals. The long-term motivation is to support non-invasive wildlife monitoring and marine conservation by making photographic re-identification more efficient for researchers.

The project began with dataset exploration, image cropping and metadata preparation. Three model approaches were then developed:

1. **EfficientNet-B0 classification** — predicts an identity from the known classes.
2. **Embedding-based retrieval** — converts each image into a numerical feature vector and retrieves the most similar known identities.
3. **Triplet-Loss metric learning** — trains an embedding network to bring images of the same shark closer together and push images of different sharks farther apart.

The initial experiments showed that performance may be affected by the highly uneven number of images available for different individuals. Following supervisor feedback, the next phase creates six experimental subsets by selecting individuals according to their total image counts, then trains and evaluates the same models on those subsets.

## 🎯 Research Objectives

- Explore the Whale Shark ID image and annotation dataset and verify the identity metadata.
- Prepare cropped images and reproducible train/test metadata.
- Establish baseline results for classification, embedding retrieval, and Triplet Loss.
- Investigate the effect of the available number of images per individual on model performance.
- Compare results across six image-count ranges while keeping model settings consistent within each comparison.
- Investigate pretrained model presets from [KerasHub](https://keras.io/keras_hub/presets/) as a planned extension.
- Support a transparent, reproducible workflow that may contribute to future marine-conservation applications.

## 🗂️ Notebook Guide

The notebooks form a sequential workflow. The names below are the recommended repository names; update the links if the actual notebook filenames differ.

| Notebook | Purpose | Main outputs |
|---|---|---|
| [`01_Dataset_Understanding_EDA.ipynb`](notebooks/01_Dataset_Understanding_EDA.ipynb) | Introduces the dataset, its folder structure, COCO JSON format, image metadata, annotation fields, and identity field. | Initial data checks and dataset-understanding notes. |
| [`02_Advanced_EDA_Identity_Distribution.ipynb`](notebooks/02_Advanced_EDA_Identity_Distribution.ipynb) | Explores individual-image counts, class imbalance, viewpoints, image dimensions, missing information, and relevant visual patterns. | EDA tables and plots that motivate controlled experiments. |
| [`03_Image_Cropping_and_Preprocessing.ipynb`](notebooks/03_Image_Cropping_and_Preprocessing.ipynb) | Uses the annotations to prepare cropped whale-shark images and checks that images and metadata correspond. | Cropped images and preprocessing checks. |
| [`04_Dataset_Preparation.ipynb`](notebooks/04_Dataset_Preparation.ipynb) | Builds the modelling metadata, associates each row with an image path and identity, encodes labels, and creates the original train/test split. | Prepared CSV metadata and original baseline split. |
| [`05_Model1_EfficientNet_Classification.ipynb`](notebooks/05_Model1_EfficientNet_Classification.ipynb) | Trains an EfficientNet-B0 multi-class classifier on the original prepared dataset. | Classification checkpoint, training curves, and classification metrics. |
| [`06_Model2_Embedding_Retrieval.ipynb`](notebooks/06_Model2_Embedding_Retrieval.ipynb) | Uses the trained EfficientNet-B0 as a feature extractor, calculates image embeddings, and searches for similar identities with cosine similarity. Results are aggregated to rank unique identities. | Saved embeddings, Top-K retrieval scores, MRR, CMC and retrieval examples. |
| [`07_Model3_TripletLoss_ReID.ipynb`](notebooks/07_Model3_TripletLoss_ReID.ipynb) | Fine-tunes an embedding model with Triplet Loss and anchor-positive-negative relationships to learn a more discriminative feature space. | Triplet-loss curve, embeddings, retrieval metrics and model comparisons. |
| [`08_Experimental_Dataset_Subsets.ipynb`](notebooks/08_Experimental_Dataset_Subsets.ipynb) | Implements the new supervisor-guided experimental design. It counts images per individual, selects whole identities that fall within each requested inclusive range, creates stratified train/test splits, and summarizes each subset. | Six subsets under `balanced_experiments/`, each with `dataset.csv`, `train.csv`, and `test.csv`, plus summary tables and distribution plots. |
| [`09_Model1_Balanced_Dataset_Experiments.ipynb`](notebooks/09_Model1_Balanced_Dataset_Experiments.ipynb) | Trains the same EfficientNet-B0 classification baseline on each of the six experimental subsets, using a consistent initial configuration. | Per-range model checkpoints, metrics, loss/accuracy curves, ROC curves where valid, and a combined comparison table. |

## 📊 Dataset

The project uses the **Whale Shark ID** dataset listed by [LILA BC](https://lila.science/datasets). The local working annotations are in COCO-style JSON format and include image records, bounding boxes, viewpoints, and individual identity metadata.

### Local working dataset

The current prepared metadata has been observed to contain:

- **7,693 annotated image records** in the local working set
- **543 unique whale-shark identities**
- Bounding-box and viewpoint fields
- Cropped whale-shark images used as model inputs

Counts can differ between the complete dataset release and a particular local processed version. The counts above describe this project's current working metadata, not a claim about every version of the source dataset.

### Data access and responsible use

The original images, cropped images, and large annotation archives are **not included in this Git repository**. Users must obtain the dataset from its source and comply with the source dataset's terms. Do not redistribute the image collection unless its licence and permissions explicitly allow this.

The notebooks were initially developed using local Windows paths. To run them on another computer, update the project-root configuration or adapt the code to use relative paths. CSV files containing absolute paths such as `D:\...` will not work automatically on another machine.

## ⚖️ Experimental Design: Image-Count Ranges

The original dataset is highly imbalanced: some individuals have few images, while others have many. Following supervisor feedback, six datasets are being created by selecting **whole individuals** according to how many images each identity has in the source metadata.

| Experiment ID | Inclusive image-count range per individual |
|---|---:|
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
```

Notebook 8 also produces summaries and plots comparing the number of included identities, total images, and actual per-identity image-count distributions.

## 🤖 Model Approaches

### Model 1 — EfficientNet-B0 Classification

A pretrained EfficientNet-B0 backbone is adapted to predict the selected identity classes. This acts as a conventional classification baseline. The classifier head must be sized and labels re-encoded separately for each experimental subset because each subset can contain a different set and number of identities.

### Model 2 — Embedding-Based Retrieval

The trained classification network is used as a feature extractor. Each image is mapped to a numerical embedding and compared with the training-image database using cosine similarity. Scores are aggregated by identity so the ranked output contains unique whale-shark identities rather than repeated images of the same identity.

### Model 3 — Triplet-Loss Re-Identification

The network is trained with anchor, positive, and negative images. The training objective brings embeddings from the same identity closer together and pushes embeddings from different identities farther apart. Identities with only one training image cannot provide an anchor-positive pair; those images can remain in the broader catalogue but are not eligible for triplet formation.

### Planned pretrained-model extension

After the image-count experiments are compared, the project plans to investigate additional pretrained image models from [KerasHub Presets](https://keras.io/keras_hub/presets/). This is a planned extension, not a completed result in the current baseline table. Model architecture, preprocessing, input resolution, and fine-tuning settings must be documented for fair comparisons.

## 📈 Preliminary Baseline Results

The following values are the results observed in the initial original-dataset experiments. They are preliminary and should not be interpreted as the results of the new six-range experiments.

| Model | Top-1 | Top-5 | Top-10 | MRR |
|---|---:|---:|---:|---:|
| Model 1 — EfficientNet-B0 classification | 48.47% classification accuracy | 68.56% Top-5 accuracy | — | — |
| Model 2 — Embedding retrieval, unique-identity ranking | 53.16% | 72.67% | 78.93% | 0.6192 |
| Model 3 — Triplet Loss retrieval | 49.45% | 69.93% | 76.52% | 0.5899 |

Additional preliminary Model 1 metrics were macro Precision **36.24%**, macro Recall **37.20%**, and macro F1 **34.83%**. For Model 3, the reported top-1-based Precision was **0.4092**, Recall **0.4454**, and F1 **0.4064**.

**Metric note:** Model 1 classification accuracy and retrieval Top-1 are related but are not identical evaluation procedures. Keep the metric definitions explicit when comparing results. Model 2's final figures above use identity-level ranking; the correct identity is scored once per candidate ranking.

## 🧪 Notebook 9 — Model 1 on the Six Experimental Sets

Notebook 9 runs an EfficientNet-B0 classifier separately on `20_40`, `20_60`, `20_100`, `10_20`, `10_60`, and `10_100`.

The initial comparison is intended to keep the following training settings fixed across ranges:

- Input size: `224 × 224`
- Batch size: `16`
- Optimizer: AdamW
- Learning rate: `1e-4`
- Weight decay: `1e-4`
- Initial training budget: `10` epochs
- Random seed: `42`
- Consistent image augmentation and normalization

Each subset receives its own contiguous label mapping (`0` through `number_of_classes - 1`) and its own saved checkpoint. The notebook calculates Accuracy, macro Precision, macro Recall, macro F1, Top-5 Accuracy and multiclass ROC-AUC when the data supports a valid calculation. It also creates training/testing loss and accuracy plots, metric charts, and an aggregate range-comparison table.

### Evaluation safeguards

For publishable results, use a separate validation set to select checkpoints and hyperparameters, then evaluate on the test set only for final reporting. Do not select the best epoch using test-set performance. Record the number of identities and images for every range, because the number of classes differs between experiments and this affects how accuracy should be interpreted. Consider repeating promising runs with multiple seeds and reporting variability before drawing strong conclusions.

## 📏 Evaluation Metrics

The project uses metrics appropriate to each task:

**Classification (Model 1):**
- Top-1 accuracy
- Top-5 accuracy
- Macro Precision, Recall, and F1
- Multiclass ROC-AUC when it is mathematically defined for the split
- Training and evaluation loss/accuracy curves

**Retrieval and re-identification (Models 2 and 3):**
- Top-1, Top-5, and Top-10 retrieval accuracy
- Mean Reciprocal Rank (MRR)
- Precision, Recall, and F1 derived from top-1 identity predictions, when reported
- Cumulative Match Characteristic (CMC) curve
- Qualitative examples of retrieved identities and similarity scores

ROC-AUC is not the primary metric for the embedding-retrieval models; rank-based retrieval metrics better reflect the task of returning the correct identity near the top of a candidate list.

## 🛠️ Technology Stack

- Python and Jupyter Notebook
- PyTorch and Torchvision
- EfficientNet-B0 pretrained weights
- NumPy and Pandas
- Matplotlib
- scikit-learn
- Pillow
- tqdm
- KerasHub (planned for subsequent pretrained-model experiments)

## 🚀 Running the Project

1. Clone this repository.
2. Obtain the Whale Shark ID dataset from the [LILA BC dataset page](https://lila.science/datasets) and place the files in a local data directory. The data itself is not included in this repository.
3. Install the Python packages used by the notebook you intend to run.
4. Update the project-root and image-path configuration in the notebook for your computer. The original development environment used Windows paths on a local `D:` drive.
5. Run notebooks in numerical order. Notebook 8 should be run before Notebook 9 because it creates the six experimental subsets used for the range experiments.
6. Store newly produced checkpoints, embeddings, metrics, and figures in the corresponding output directories.

A minimal starting environment for the PyTorch notebooks can be installed with:

```bash
pip install torch torchvision numpy pandas matplotlib scikit-learn pillow tqdm jupyter
```

KerasHub/TensorFlow dependencies should be installed separately when that planned experiment is implemented; package versions should then be recorded for reproducibility.

## 🗃️ Recommended Repository Structure

```text
whale-shark-reidentification/
├── notebooks/
│   ├── 01_Dataset_Understanding_EDA.ipynb
│   ├── 02_Advanced_EDA_Identity_Distribution.ipynb
│   ├── 03_Image_Cropping_and_Preprocessing.ipynb
│   ├── 04_Dataset_Preparation.ipynb
│   ├── 05_Model1_EfficientNet_Classification.ipynb
│   ├── 06_Model2_Embedding_Retrieval.ipynb
│   ├── 07_Model3_TripletLoss_ReID.ipynb
│   ├── 08_Experimental_Dataset_Subsets.ipynb
│   └── 09_Model1_Balanced_Dataset_Experiments.ipynb
├── data/
│   └── README.md                 # Instructions only; do not commit the image archive
├── prepared_dataset/             # Small metadata CSVs, where appropriate
├── balanced_experiments/         # Generated subsets and train/test CSVs
├── saved_models/                 # Usually kept out of Git due to size
├── results/
│   ├── model1/
│   ├── model2/
│   └── model3/
├── docs/                         # Proposal, methodology, paper drafts
├── requirements.txt
├── .gitignore
└── README.md
```

Git does not preserve empty directories. Add a small `README.md` file inside a folder if the folder needs to exist in the repository before it has outputs.

## 🔒 Data, Models, and Git Hygiene

Large image collections, cropped image folders, model checkpoints (`*.pth`, `*.pt`), and embedding arrays (`*.npy`) should generally stay out of Git. They can consume repository storage quickly. Track code, notebook explanations, relatively small metadata tables, aggregate metrics, and research figures where sharing is permitted.

Suggested `.gitignore` entries:

```gitignore
__pycache__/
.ipynb_checkpoints/
.venv/
venv/
.env

# Dataset images and generated image folders
data/raw/
images/
processed_dataset/
cropped_images/

# Model weights and embedding arrays
*.pth
*.pt
*.ckpt
*.npy

# Local editor/system files
.vscode/
.idea/
.DS_Store
Thumbs.db
```

Check that the source dataset's terms permit any metadata or image-derived artefacts before publishing them. A private repository is not a substitute for dataset licensing compliance.

## 🌊 Potential Impact

The longer-term motivation is a human-supported conservation workflow in which AI suggests likely matches from previous photographic sightings. Human review should remain part of the process, especially for uncertain matches or possible new individuals. The project does not yet claim to be a validated field system or to deliver population estimates; those would require broader validation and collaboration with relevant conservation experts.

## 🗺️ Current Roadmap

- [x] Explore the source annotations and prepare cropped image data.
- [x] Build the original EfficientNet-B0 classification baseline.
- [x] Build embedding-based retrieval and evaluate unique-identity rankings.
- [x] Implement an initial Triplet-Loss experiment.
- [x] Create the six image-count-range dataset subsets.
- [ ] Run Model 1 on all six subsets using a leakage-safe validation/test protocol.
- [ ] Run Model 2 retrieval on all six subsets.
- [ ] Run Model 3 Triplet Loss on the most useful/selected subsets.
- [ ] Compare results with consistent definitions and, where practical, multiple random seeds.
- [ ] Test selected KerasHub pretrained models.
- [ ] Consolidate figures, methodology, limitations, and final results for a research paper.

## 🎓 Conference Direction

The project is being developed with **ICARC 2027 — 7th International Conference on Advanced Research in Computing** in mind, particularly the **Artificial Intelligence and Machine Learning** track. The conference theme is *“Human-Centered Intelligent Systems for a Sustainable Digital Future.”* Conference details and submission requirements may change; refer to the [official ICARC 2027 website](https://www.icarc.lk/) and [call for papers](https://icarc.lk/call-for-papers) for the latest information. Acceptance or inclusion in IEEE Xplore is not guaranteed and is subject to the conference and IEEE requirements.



## 📚 References and Useful Resources

- LILA BC — [Datasets](https://lila.science/datasets)
- KerasHub — [Pretrained model presets](https://keras.io/keras_hub/presets/)
- KerasHub — [EfficientNet image classifier documentation](https://keras.io/keras_hub/api/models/efficientnet/efficientnet_image_classifier/)
- ICARC 2027 — [Official website](https://www.icarc.lk/)
- ICARC 2027 — [Call for papers](https://icarc.lk/call-for-papers)

---

*This repository is an ongoing research project. Reported scores are experimental observations from the current implementation, not guarantees of performance in real-world deployments. Please refer to the notebooks and saved result tables for the exact configurations used in each run.*
