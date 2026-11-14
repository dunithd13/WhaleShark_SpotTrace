# 🐋 Whale Shark Re-Identification Using Deep Learning

**A research project exploring individual whale shark identification from photographic spot patterns using deep learning, embedding-based retrieval, metric learning, and controlled dataset experiments.**

> **Research status:** In progress. The original baseline models have been implemented. The project is now investigating whether selecting individuals by their available image counts improves performance, followed by experiments with additional pretrained models.

## 📌 Project Overview

Whale sharks (*Rhincodon typus*) have distinctive body spot patterns that can help researchers recognize individuals across encounters. This project investigates computer-vision methods for matching whale shark photographs to previously recorded individuals. The long-term motivation is to support non-invasive wildlife monitoring and marine conservation by making photographic re-identification more efficient for researchers.

The project began with dataset exploration, image cropping and metadata preparation. Three model approaches were then developed:

1. **EfficientNet-B0 classification** — predicts an identity from the known classes.
2. **Embedding-based retrieval** — converts each image into a numerical feature vector and retrieves the most similar known identities.
3. **Triplet-Loss metric learning** — trains an embedding network to bring images of the same shark closer together and push images of different sharks farther apart.

The initial experiments showed that performance may be affected by the highly uneven number of images available for different individuals. Following supervisor feedback, the next phase creates six experimental subsets by selecting individuals according to their total image counts, then trains and evaluates the same models on those subsets.

## 🎯 Research Objectives

- Explore the Whale Shark ID image and annotation dataset and verify the identity metadata.
- Prepare cropped images and reproducible train/test metadata.
- Establish baseline results for classification, embedding retrieval, and Triplet Loss.
- Investigate the effect of the available number of images per individual on model performance.
- Compare results across six image-count ranges while keeping model settings consistent within each comparison.
- Investigate pretrained model presets from [KerasHub](https://keras.io/keras_hub/presets/) as a planned extension.
- Support a transparent, reproducible workflow that may contribute to future marine-conservation applications.

## 🗂️ Notebook Guide

The notebooks form a sequential workflow. The names below are the recommended repository names; update the links if the actual notebook filenames differ.

| **Notebook**                                                                                                                                                             | **Purpose**                                                                                                                                                                                                                            | **Main outputs**                                                                                                                             |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| [`01_Dataset_Understanding_EDA.ipynb`](https://github.com/dunithd13/WhaleShark-ReID-Research/blob/main/notebooks/01_Dataset_Understanding_EDA.ipynb)                     | Introduces the dataset, its folder structure, COCO JSON format, image metadata, annotation fields, and identity field.                                                                                                                 | Initial data checks and dataset-understanding notes.                                                                                         |
| [`02_Advanced_EDA_Identity_Distribution.ipynb`](https://github.com/dunithd13/WhaleShark-ReID-Research/blob/main/notebooks/02_Advanced_EDA_Identity_Distribution.ipynb)   | Explores individual-image counts, class imbalance, viewpoints, image dimensions, missing information, and relevant visual patterns.                                                                                                    | EDA tables and plots that motivate controlled experiments.                                                                                   |
| [`03_Image_Cropping_and_Preprocessing.ipynb`](https://github.com/dunithd13/WhaleShark-ReID-Research/blob/main/notebooks/03_Image_Cropping_and_Preprocessing.ipynb)       | Uses the annotations to prepare cropped whale-shark images and checks that images and metadata correspond.                                                                                                                             | Cropped images and preprocessing checks.                                                                                                     |
| [`04_Dataset_Preparation.ipynb`](https://github.com/dunithd13/WhaleShark-ReID-Research/blob/main/notebooks/04_Dataset_Preparation.ipynb)                                 | Builds the modelling metadata, associates each row with an image path and identity, encodes labels, and creates the original train/test split.                                                                                         | Prepared CSV metadata and original baseline split.                                                                                           |
| [`05_Model1_EfficientNet_Classification.ipynb`](https://github.com/dunithd13/WhaleShark-ReID-Research/blob/main/notebooks/05_Model1_EfficientNet_Classification.ipynb)   | Trains an EfficientNet-B0 multi-class classifier on the original prepared dataset.                                                                                                                                                     | Classification checkpoint, training curves, and classification metrics.                                                                      |
| [`06_Model2_Embedding_Retrieval.ipynb`](https://github.com/dunithd13/WhaleShark-ReID-Research/blob/main/notebooks/06_Model2_Embedding_Retrieval.ipynb)                   | Uses the trained EfficientNet-B0 as a feature extractor, calculates image embeddings, and searches for similar identities with cosine similarity. Results are aggregated to rank unique identities.                                    | Saved embeddings, Top-K retrieval scores, MRR, CMC and retrieval examples.                                                                   |
| [`07_Model3_TripletLoss_ReID.ipynb`](https://github.com/dunithd13/WhaleShark-ReID-Research/blob/main/notebooks/07_Model3_TripletLoss_ReID.ipynb)                         | Fine-tunes an embedding model with Triplet Loss and anchor-positive-negative relationships to learn a more discriminative feature space.                                                                                               | Triplet-loss curve, embeddings, retrieval metrics and model comparisons.                                                                     |
| [`08_Experimental_Dataset_Subsets.ipynb`](https://github.com/dunithd13/WhaleShark-ReID-Research/blob/main/notebooks/08_Experimental_Dataset_Subsets.ipynb)               | Implements the new supervisor-guided experimental design. It counts images per individual, selects whole identities that fall within each requested inclusive range, creates stratified train/test splits, and summarizes each subset. | Six subsets under `balanced_experiments/`, each with `dataset.csv`, `train.csv`, and `test.csv`, plus summary tables and distribution plots. |
| [`09_Model1_Balanced_Dataset_Experiments.ipynb`](https://github.com/dunithd13/WhaleShark-ReID-Research/blob/main/notebooks/09_Model1_Balanced_Dataset_Experiments.ipynb) | Trains the same EfficientNet-B0 classification baseline on each of the six experimental subsets, using a consistent initial configuration.                                                                                             | Per-range model checkpoints, metrics, loss/accuracy curves, ROC curves where valid, and a combined comparison table.                         |
| [`10_KerasHub_EfficientNetB1_Experiment.ipynb`](https://github.com/dunithd13/WhaleShark-ReID-Research/blob/main/notebooks/10_KerasHub_EfficientNetB1_Experiment.ipynb) | Investigates a KerasHub EfficientNet-B1 pretrained model on the full prepared dataset as an additional architecture experiment. The experiment exposed dependency and custom data-sequence compatibility issues during model training, so it should be treated as an attempted implementation rather than a completed benchmark. | Environment/dependency checks, model configuration and training diagnostics. |
| [`11_MobileNetV3_Large_Whale_Shark_FullDataset.ipynb`](https://github.com/dunithd13/WhaleShark-ReID-Research/blob/main/notebooks/11_MobileNetV3_Large_Whale_Shark_FullDataset.ipynb) | Trains a pretrained Torchvision MobileNetV3-Large model on the full 543-identity prepared dataset. It uses a train/validation split drawn from the training data, classifier-head training followed by fine-tuning, and evaluates both classification and identity-level embedding retrieval. | Best model checkpoint, training history and curves, classification metrics, extracted embeddings, identity-level Top-K retrieval metrics and CMC results. |
| [`12_MegaDescriptor_T224_Whale_Shark_ReID.ipynb`](https://github.com/dunithd13/WhaleShark-ReID-Research/blob/main/notebooks/12_MegaDescriptor_T224_Whale_Shark_ReID.ipynb) | Evaluates the pretrained MegaDescriptor-T-224 model from the Hugging Face Hub as a frozen feature extractor on the full prepared dataset. It extracts gallery and query embeddings and ranks candidate identities using cosine similarity aggregated at identity level. | Cached 768-dimensional embeddings, Top-1/Top-5/Top-10 retrieval scores, MRR, CMC and qualitative retrieval examples. |
| [`13_MegaDescriptor_Adapted_Whale_Shark_ReID.ipynb`](https://github.com/dunithd13/WhaleShark-ReID-Research/blob/main/notebooks/13_MegaDescriptor_Adapted_Whale_Shark_ReID.ipynb) | Extends Notebook 12 by adapting MegaDescriptor embeddings to the whale-shark identity task with a trainable projection/classification head and metric-learning objectives, including batch-hard Triplet Loss and a cosine classifier. It creates validation data from the training split and selects the adapted checkpoint using validation retrieval performance. | Cached embeddings, adapted model checkpoint, training history, validation retrieval metrics, final test retrieval metrics and a comparison with earlier experiments. The current run encountered a kernel interruption during the identity-level retrieval metrics section; final Notebook 13 results are therefore pending. |

## 📊 Dataset

The project uses the **Whale Shark ID** dataset listed by [LILA BC](https://lila.science/datasets). The local working annotations are in COCO-style JSON format and include image records, bounding boxes, viewpoints, and individual identity metadata.

### Local working dataset

The current prepared metadata has been observed to contain:

- **7,693 annotated image records** in the local working set
- **543 unique whale-shark identities**
- Bounding-box and viewpoint fields
- Cropped whale-shark images used as model inputs

Counts can differ between the complete dataset release and a particular local processed version. The counts above describe this project's current working metadata, not a claim about every version of the source dataset.

### Data access and responsible use

The original images, cropped images, and large annotation archives are **not included in this Git repository**. Users must obtain the dataset from its source and comply with the source dataset's terms. Do not redistribute the image collection unless its licence and permissions explicitly allow this.

The notebooks were initially developed using local Windows paths. To run them on another computer, update the project-root configuration or adapt the code to use relative paths. CSV files containing absolute paths such as `D:\...` will not work automatically on another machine.

## ⚖️ Experimental Design: Image-Count Ranges

The original dataset is highly imbalanced: some individuals have few images, while others have many. Following supervisor feedback, six datasets are being created by selecting **whole individuals** according to how many images each identity has in the source metadata.

| **Experiment ID** | **Inclusive image-count range per individual** |
| ----------------- | ---------------------------------------------- |
| `20_40`           | 20–40 images                                   |
| `20_60`           | 20–60 images                                   |
| `20_100`          | 20–100 images                                  |
| `10_20`           | 10–20 images                                   |
| `10_60`           | 10–60 images                                   |
| `10_100`          | 10–100 images                                  |

**Selection rule:** an identity is included only if its total image count in the source dataset falls within the requested inclusive range. All images belonging to a selected identity are retained; images are not randomly discarded just to force every class to have the same number. As a result, these are controlled identity subsets, not perfectly equal-sized classes. The ranges overlap and are separate experiments, not mutually exclusive partitions.

Notebook 8 performs selection **before** splitting each subset into training and test data. The current design uses a stratified 80:20 image split so the same eligible identities appear in both sets. This evaluates **closed-set identification/retrieval** for known identities. It does not by itself establish performance on completely unseen identities.

### Output structure

```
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

After the image-count experiments are compared, the project plans to investigate additional pretrained image models from [KerasHub Presets](https://keras.io/keras_hub/presets/). This is a planned extension, not a completed result in the current baseline table. Model architecture, preprocessing, input resolution, and fine-tuning settings must be documented for fair comparisons.

## 📈 Preliminary Baseline Results

The following values are the results observed in the initial original-dataset experiments. They are preliminary and should not be interpreted as the results of the new six-range experiments.

| **Model**                                              | **Top-1**                      | **Top-5**             | **Top-10** | **MRR** |
| ------------------------------------------------------ | ------------------------------ | --------------------- | ---------- | ------- |
| Model 1 — EfficientNet-B0 classification               | 48.47% classification accuracy | 68.56% Top-5 accuracy | —          | —       |
| Model 2 — Embedding retrieval, unique-identity ranking | 53.16%                         | 72.67%                | 78.93%     | 0.6192  |
| Model 3 — Triplet Loss retrieval                       | 49.45%                         | 69.93%                | 76.52%     | 0.5899  |

Additional preliminary Model 1 metrics were macro Precision **36.24%**, macro Recall **37.20%**, and macro F1 **34.83%**. For Model 3, the reported top-1-based Precision was **0.4092**, Recall **0.4454**, and F1 **0.4064**.

**Metric note:** Model 1 classification accuracy and retrieval Top-1 are related but are not identical evaluation procedures. Keep the metric definitions explicit when comparing results. Model 2's final figures above use identity-level ranking; the correct identity is scored once per candidate ranking.

## 🧪 Notebook 9 — Model 1 on the Six Experimental Sets

Notebook 9 runs an EfficientNet-B0 classifier separately on `20_40`, `20_60`, `20_100`, `10_20`, `10_60`, and `10_100`.

The initial comparison is intended to keep the following training settings fixed across ranges:

- Input size: `224 × 224`
- Batch size: `16`
- Optimizer: AdamW
- Learning rate: `1e-4`
- Weight decay: `1e-4`
- Initial training budget: `10` epochs
- Random seed: `42`
- Consistent image augmentation and normalization

Each subset receives its own contiguous label mapping (`0` through `number_of_classes - 1`) and its own saved checkpoint. The notebook calculates Accuracy, macro Precision, macro Recall, macro F1, Top-5 Accuracy and multiclass ROC-AUC when the data supports a valid calculation. It also creates training/testing loss and accuracy plots, metric charts, and an aggregate range-comparison table.

### Evaluation safeguards

For publishable results, use a separate validation set to select checkpoints and hyperparameters, then evaluate on the test set only for final reporting. Do not select the best epoch using test-set performance. Record the number of identities and images for every range, because the number of classes differs between experiments and this affects how accuracy should be interpreted. Consider repeating promising runs with multiple seeds and reporting variability before drawing strong conclusions.

## 🧬 Additional Full-Dataset Architecture Experiments (Notebooks 10–13)

After establishing the original EfficientNet-B0 and Triplet-Loss baselines, the project expanded to additional pretrained architectures using the full prepared dataset from Notebook 4. These experiments are separate from the six image-count-range experiments in Notebooks 8–9.

### Notebook 10 — KerasHub EfficientNet-B1

Notebook 10 investigated a KerasHub EfficientNet-B1 model. The environment required additional preprocessing dependencies, and the custom `WhaleSharkImageSequence` encountered a compatibility issue with the KerasHub training pipeline. A training run with valid, reproducible final metrics was not established. This experiment is documented as an implementation attempt, not as a result that can be compared with the completed models.

### Notebook 11 — MobileNetV3-Large

Notebook 11 trained a pretrained Torchvision MobileNetV3-Large model on the full prepared dataset. The model was trained in two stages: classifier training with the backbone frozen, followed by fine-tuning of the final feature blocks and classifier. Checkpoint selection used validation loss, with early stopping.

Observed test-set classification results:

| Metric | Result |
|---|---:|
| Accuracy | 23.29% |
| Macro Precision | 18.76% |
| Macro Recall | 18.99% |
| Macro F1-score | 17.72% |
| Test images | 1,533 |

The model's classification accuracy was lower than the original EfficientNet-B0 baseline (48.47%). Classification results alone do not determine the quality of its embedding-based retrieval, so the notebook also extracts image embeddings and evaluates identity-level retrieval separately. Any retrieval comparison should use the same gallery/query protocol and eligible-query definition.

### Notebook 12 — Frozen MegaDescriptor-T-224

Notebook 12 evaluated `BVRA/MegaDescriptor-T-224` as a frozen pretrained feature extractor. It extracted 768-dimensional embeddings for the gallery and query images and ranked candidate identities using cosine similarity. Image similarities were aggregated by identity so that each candidate whale shark appeared only once in the ranked list.

Observed identity-level retrieval results:

| Metric | EfficientNet-B0 embedding retrieval (Notebook 6) | Frozen MegaDescriptor-T-224 (Notebook 12) |
|---|---:|---:|
| Top-1 | 53.16% | 32.09% |
| Top-5 | 72.67% | 50.62% |
| Top-10 | 78.93% | 58.45% |
| MRR | 0.6192 | 0.4121 |

MegaDescriptor-T-224 did not outperform the existing EfficientNet-B0 retrieval baseline in this frozen-feature experiment. This is an observed result for the tested configuration; it does not establish that the architecture is inherently unsuitable for whale-shark re-identification.

The feature extraction run produced a gallery embedding matrix of shape `(6160, 768)` and a query embedding matrix of shape `(1533, 768)`. The recorded feature-extraction time was approximately 46.44 minutes on the development machine.

### Notebook 13 — Adapted MegaDescriptor-T-224

Notebook 13 is the next experiment in the MegaDescriptor line. Instead of using the frozen embeddings directly as the final representation, it trains a lightweight adaptation head on top of the pretrained 768-dimensional features. The design includes a projection head, a cosine-based identity classifier, batch-hard Triplet Loss, and a P×K sampling strategy. A validation split is created from the training data, and validation retrieval performance is used for checkpoint selection and early stopping.

The intended final evaluation reports identity-level Top-1, Top-5 and Top-10 retrieval accuracy, MRR and a CMC curve, using the original test set only after model selection is complete.

**Current status:** the Notebook 13 run was interrupted by a Jupyter kernel termination at the identity-level retrieval metrics section. No final Notebook 13 test metrics should be reported until that section has completed successfully. The retrieval calculation is being made more memory-efficient by computing query-to-gallery similarities in smaller query batches. This should preserve the metric definitions while reducing peak memory use.

### Important comparison and reproducibility notes

- Classification accuracy and identity-level retrieval accuracy are different tasks and must be reported in separate columns or tables.
- Compare retrieval models only when the gallery, query split, identity eligibility rules, similarity aggregation and metric implementation are consistent.
- In the original prepared split, test queries should be evaluated only when their identity is represented in the training gallery. This is a closed-set retrieval evaluation; it does not measure recognition of entirely unseen identities.
- The number of eligible query images and gallery identities should accompany reported retrieval metrics.
- MegaDescriptor is pretrained for animal re-identification. Its pretraining data and possible overlap with the Whale Shark ID dataset must be investigated and disclosed before making claims about independent generalization. A pretrained model's strong result, if obtained, would not by itself demonstrate that it learned whale-shark-specific identity cues without possible dataset overlap.
- No experiment in this repository currently guarantees or establishes 90% identification accuracy. The research goal is to improve performance through controlled experiments and sound evaluation, not to target a score at the expense of methodological validity.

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
- KerasHub (used in the attempted EfficientNet-B1 experiment)
- Torchvision MobileNetV3-Large pretrained weights
- `timm` for loading the MegaDescriptor-T-224 model
- Hugging Face Hub and `safetensors` for pretrained model access and weights
- PyTorch-based embedding extraction, cosine-similarity retrieval and metric-learning experiments

## 🚀 Running the Project

1. Clone this repository.
2. Obtain the Whale Shark ID dataset from the [LILA BC dataset page](https://lila.science/datasets) and place the files in a local data directory. The data itself is not included in this repository.
3. Install the Python packages used by the notebook you intend to run.
4. Update the project-root and image-path configuration in the notebook for your computer. The original development environment used Windows paths on a local `D:` drive.
5. Run notebooks in numerical order. Notebook 8 should be run before Notebook 9 because it creates the six experimental subsets used for the range experiments.
6. Store newly produced checkpoints, embeddings, metrics, and figures in the corresponding output directories.
7. Notebooks 10–13 are additional full-dataset architecture experiments that start from the prepared metadata created by Notebook 4. They do not depend on running Notebooks 8–9 first.
8. For Notebook 10, install the KerasHub and backend dependencies specified in that notebook and restart the kernel after installation. The recorded custom-sequence compatibility issue means the notebook may require further environment or data-loader adjustments before it can be treated as a completed training run.
9. For Notebook 11, use a PyTorch/Torchvision environment. Training is computationally expensive on CPU; the notebook uses conservative batch-size and worker settings for limited hardware.
10. For Notebooks 12–13, install `timm`, `huggingface_hub`, `safetensors`, and the other packages listed in the notebook's setup cell. The first run downloads the pretrained MegaDescriptor weights. Feature extraction can take a substantial amount of time and memory; use a smaller batch size if the kernel becomes unstable.
11. Notebook 13 reuses the prepared train/test CSV files and creates its validation split from training data. If the kernel stops during retrieval-metric calculation, restart the kernel and rerun the required cells after reducing the query batch size in the retrieval calculation; do not change the test set or tune model settings against test results.

A minimal starting environment for the PyTorch notebooks can be installed with:

```
pip install torch torchvision numpy pandas matplotlib scikit-learn pillow tqdm jupyter
```

KerasHub/TensorFlow dependencies should be installed separately when that planned experiment is implemented; package versions should then be recorded for reproducibility.

## 🗃️ Recommended Repository Structure

```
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
│   ├── 09_Model1_Balanced_Dataset_Experiments.ipynb
│   ├── 10_KerasHub_EfficientNetB1_Experiment.ipynb
│   ├── 11_MobileNetV3_Large_Whale_Shark_FullDataset.ipynb
│   ├── 12_MegaDescriptor_T224_Whale_Shark_ReID.ipynb
│   └── 13_MegaDescriptor_Adapted_Whale_Shark_ReID.ipynb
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


The later full-dataset experiments may additionally create:

- `saved_models/notebook11_mobilenetv3/` — MobileNetV3-Large checkpoints.
- `feature_cache/` — cached MegaDescriptor gallery/query embeddings used by Notebook 13.
- `saved_models/notebook13_megadescriptor_adapted/` — adapted MegaDescriptor checkpoints.
- `results/notebook13_megadescriptor_adapted/` — Notebook 13 metrics, history and comparison outputs.

These are generated local outputs; keep large checkpoints and embedding caches out of Git unless there is a clear reason and sufficient repository storage.
\nGit does not preserve empty directories. Add a small `README.md` file inside a folder if the folder needs to exist in the repository before it has outputs.

## 🔒 Data, Models, and Git Hygiene

Large image collections, cropped image folders, model checkpoints (`*.pth`, `*.pt`), and embedding arrays (`*.npy`) should generally stay out of Git. They can consume repository storage quickly. Track code, notebook explanations, relatively small metadata tables, aggregate metrics, and research figures where sharing is permitted.

Suggested `.gitignore` entries:

```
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

-  Explore the source annotations and prepare cropped image data.
-  Build the original EfficientNet-B0 classification baseline.
-  Build embedding-based retrieval and evaluate unique-identity rankings.
-  Implement an initial Triplet-Loss experiment.
-  Create the six image-count-range dataset subsets.
-  Run Model 1 on all six subsets using a leakage-safe validation/test protocol.
-  Run Model 2 retrieval on all six subsets.
-  Run Model 3 Triplet Loss on the most useful/selected subsets.
-  Compare results with consistent definitions and, where practical, multiple random seeds.
-  Test selected KerasHub pretrained models.
-  Consolidate figures, methodology, limitations, and final results for a research paper.

## 🎓 Conference Direction

The project is being developed with **ICARC 2027 — 7th International Conference on Advanced Research in Computing** in mind, particularly the **Artificial Intelligence and Machine Learning** track. The conference theme is *“Human-Centered Intelligent Systems for a Sustainable Digital Future.”* Conference details and submission requirements may change; refer to the [official ICARC 2027 website](https://www.icarc.lk/) and [call for papers](https://icarc.lk/call-for-papers) for the latest information. Acceptance or inclusion in IEEE Xplore is not guaranteed and is subject to the conference and IEEE requirements.

## 📚 References and Useful Resources

- LILA BC — [Datasets](https://lila.science/datasets)
- KerasHub — [Pretrained model presets](https://keras.io/keras_hub/presets/)
- KerasHub — [EfficientNet image classifier documentation](https://keras.io/keras_hub/api/models/efficientnet/efficientnet_image_classifier/)
- ICARC 2027 — [Official website](https://www.icarc.lk/)
- ICARC 2027 — [Call for papers](https://icarc.lk/call-for-papers)

---

*This repository is an ongoing research project. Reported scores are experimental observations from the current implementation, not guarantees of performance in real-world deployments. Please refer to the notebooks and saved result tables for the exact configurations used in each run.*
