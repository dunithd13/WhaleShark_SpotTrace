# 🐋 Whale Shark Re-Identification Using Deep Learning

## 📌 Overview

This project focuses on automatic whale shark re-identification using deep learning techniques.

Every whale shark possesses a unique spot pattern, similar to a human fingerprint. By analyzing these patterns, researchers can identify individual whale sharks across multiple encounters without invasive tagging.

This project investigates multiple deep learning approaches for identifying whale sharks from photographs and compares their performance for real-world conservation applications.

---

## 🎯 Objectives

- Build an automated whale shark identification system.
- Analyze whale shark image datasets.
- Develop deep learning models for re-identification.
- Compare classification and retrieval-based approaches.
- Support marine conservation and wildlife monitoring.

---

## 📊 Dataset

Dataset Used:

**Whale Shark ID Dataset**

Source:
- Wild Me
- LILA BC

Dataset Characteristics:

- 7693 images
- 543 identified whale sharks
- Multiple viewpoints
- Bounding box annotations
- Individual identities available

---

## 🔬 Research Workflow

### Phase 1 - Dataset Understanding

Understand:

- Dataset structure
- Annotation format
- Individual distribution
- Image resolutions
- Viewpoint information

Notebook: 1

```text
01_EDA.ipynb
```

---

### Phase 2 – Individual Analysis

Analyze:

- Number of images per individual
- Class imbalance
- Rare individuals
- Frequently observed individuals

Notebook:2

```text
02_Individual_Analysis.ipynb
```

---

### Phase 3 – Data Preprocessing

Tasks:

- Verify image availability
- Create image paths
- Label encoding
- Dataset cleaning
- Train/Test split

Notebook:3 , 4

```text
03_Preprocessing.ipynb
```

Outputs:

```text
train.csv
test.csv
label_mapping.csv
dataset_summary.csv
```

---

## 🤖 Models

### Model 1 – EfficientNet-B0 Classification

Approach:

Treat whale shark identification as a multi-class image classification problem.

Pipeline:

Image
→ EfficientNet-B0
→ Fully Connected Layer
→ Whale Shark Identity

Evaluation:

- Accuracy
- Precision
- Recall
- F1 Score
- Top-5 Accuracy

Notebook:5

```text
04_Model1_Classification.ipynb
```

---

### Model 2 – Embedding-Based Retrieval

Approach:

Convert whale shark images into embedding vectors and retrieve the most similar individuals using cosine similarity.

Pipeline:

Image
→ EfficientNet
→ Embedding Vector
→ Similarity Search

Evaluation:

- Top-1 Retrieval
- Top-5 Retrieval
- Top-10 Retrieval

Notebook:

```text
05_Model2_Embedding_Retrieval.ipynb
```



---

## 📈 Current Results

### Model 1

| Metric | Score |
|----------|----------|
| Accuracy | 48.47% |
| Precision | 36.24% |
| Recall | 37.20% |
| F1 Score | 34.83% |
| Top-5 Accuracy | 68.56% |

---

## 🌊 Real-World Impact

Potential applications:

- Whale shark population monitoring
- Migration tracking
- Ecotourism management
- Marine biodiversity conservation
- Citizen science platforms

---

## 🛠 Technologies Used

- Python
- Jupyter Notebook
- PyTorch
- NumPy
- Pandas
- OpenCV
- Matplotlib
- Scikit-Learn
- EfficientNet-B0

---

## 👨‍💻 Contributors

### Dunith Desitha Rananwansha
### Nilmini Nisansala Wakishta

Undergraduates
SLIIT – Sri Lanka Institute of Information Technology

---



---

## ⭐ Future Work

- Triplet Loss Training
- Metric Learning
- Explainable AI (XAI)
- Cross-Dataset Evaluation
- Real-Time Whale Shark Identification System

---


