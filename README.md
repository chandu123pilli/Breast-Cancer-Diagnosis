# 🔬 Breast Cancer Diagnosis — Complete ML Pipeline

An end-to-end machine learning pipeline that classifies breast tumors as **Malignant** or **Benign** using the Wisconsin Breast Cancer Dataset. Seven classifiers are trained, cross-validated, and compared across multiple metrics with five publication-quality visualizations.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Pipeline Stages](#pipeline-stages)
- [Models](#models)
- [Results](#results)
- [Visualizations](#visualizations)
- [Requirements](#requirements)
- [Usage](#usage)
- [Key Findings](#key-findings)
- [Acknowledgements](#acknowledgements)

---

## Overview

Breast cancer is one of the leading causes of cancer-related mortality worldwide. Accurate early diagnosis dramatically improves patient outcomes. This project builds a robust ML pipeline that:

- Loads and explores the 30-feature Wisconsin Breast Cancer Dataset
- Applies StandardScaler preprocessing and stratified train/test splitting
- Trains **7 classifiers** with 5-Fold Stratified Cross-Validation
- Evaluates models on Accuracy, Precision, Recall, F1, and ROC-AUC
- Identifies the most diagnostically important features
- Produces 5 publication-quality figures covering EDA, comparison, and deep-dive analysis

---

## Dataset

**Source:** `sklearn.datasets.load_breast_cancer` (Wisconsin Breast Cancer Diagnostic Dataset)

| Property        | Value                                |
|----------------|--------------------------------------|
| Samples         | 569                                  |
| Features        | 30 (numeric, real-valued)            |
| Benign (1)      | 357 (62.7%)                          |
| Malignant (0)   | 212 (37.3%)                          |
| Missing Values  | None                                 |
| Duplicate Rows  | None                                 |

### Feature Groups

Each of the 10 base measurements is captured in three statistical forms — giving 30 features total:

| Group      | Description                              |
|-----------|------------------------------------------|
| `mean`     | Mean of the measurement across the image |
| `se`       | Standard error                           |
| `worst`    | Mean of the three largest values         |

**Base measurements:** radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension

---

## Project Structure

```
breast-cancer-diagnosis/
│
├── breast_cancer_ml_pipeline.py     # Main pipeline script
├── README.md                        # This file
│
└── outputs/
    ├── bc_fig1_eda.png              # Exploratory Data Analysis
    ├── bc_fig2_model_comparison.png # Model metrics & ROC curves
    ├── bc_fig3_confusion_matrices.png  # All 7 confusion matrices
    ├── bc_fig4_feature_importance.png  # RF & GB importances
    └── bc_fig5_best_model.png       # Best model deep-dive
```

---

## Pipeline Stages

### 1. Data Loading & Exploration
- Load dataset from `sklearn`
- Report class distribution, shape, missing values, duplicates
- Descriptive statistics for all features

### 2. Preprocessing
- **Train/Test Split:** 80% / 20% (stratified by class)
- **Feature Scaling:** `StandardScaler` — zero mean, unit variance
- No imputation needed (dataset has zero missing values)

### 3. Model Training
- **5-Fold Stratified Cross-Validation** on the training set (scoring: ROC-AUC)
- All models trained on scaled features
- Probability outputs enabled for ROC / PR curve computation

### 4. Evaluation
- Per-model: Accuracy, Precision, Recall, F1-Score, ROC-AUC, CV AUC
- Confusion matrices for every classifier
- Best model selected by test ROC-AUC

### 5. Feature Importance
- Pearson correlation of each feature with the target
- Random Forest & Gradient Boosting importances (top-15)
- PCA 2-D projection for visual class separability

---

## Models

| Model                  | Key Hyperparameters                                              |
|------------------------|------------------------------------------------------------------|
| Logistic Regression    | `C=1.0`, `max_iter=5000`                                         |
| Random Forest          | `n_estimators=300`, `max_depth=8`                                |
| Gradient Boosting      | `n_estimators=200`, `learning_rate=0.05`, `max_depth=4`          |
| SVM (RBF)              | `C=10`, `gamma=scale`, `probability=True`                        |
| AdaBoost               | `n_estimators=200`, `learning_rate=0.5`                          |
| KNN                    | `n_neighbors=7`, `weights=distance`                              |
| Naive Bayes            | `GaussianNB` (default)                                           |

---

## Results

### Model Performance Comparison

| Model                  | Accuracy   | Precision | Recall    | F1     | ROC-AUC    | CV AUC              |
|------------------------|------------|-----------|-----------|--------|------------|---------------------|
| **SVM (RBF)** ⭐        | 97.37%     | 98.59%    | 97.22%    | 0.9790 | **0.9957** | 0.9929 ± 0.0083     |
| Logistic Regression    | **98.25%** | **98.61%**| **98.61%**| **0.9861** | 0.9954 | **0.9957 ± 0.0048** |
| Random Forest          | 94.74%     | 95.83%    | 95.83%    | 0.9583 | 0.9940     | 0.9905 ± 0.0070     |
| KNN                    | 97.37%     | 96.00%    | 100.00%   | 0.9796 | 0.9884     | 0.9891 ± 0.0080     |
| Naive Bayes            | 92.98%     | 94.44%    | 94.44%    | 0.9444 | 0.9868     | 0.9884 ± 0.0075     |
| Gradient Boosting      | 93.86%     | 94.52%    | 95.83%    | 0.9517 | 0.9854     | 0.9834 ± 0.0182     |
| AdaBoost               | 95.61%     | 94.67%    | 98.61%    | 0.9660 | 0.9848     | 0.9943 ± 0.0049     |

> **Best by ROC-AUC:** SVM (RBF) — **0.9957**
> **Best by Accuracy & F1:** Logistic Regression — **98.25%** / **0.9861**
> **Best CV Stability:** Logistic Regression — CV AUC **0.9957 ± 0.0048**

---

## Visualizations

| Figure | Description |
|--------|-------------|
| `bc_fig1_eda.png` | Class distribution, top-10 feature–target correlations, correlation heatmap, feature distributions by class (mean radius, mean concave points), PCA 2-D scatter |
| `bc_fig2_model_comparison.png` | Multi-metric grouped bar chart, ROC curves for all 7 models, 5-Fold CV AUC with error bars |
| `bc_fig3_confusion_matrices.png` | 7-panel grid of confusion matrices (one per classifier) |
| `bc_fig4_feature_importance.png` | Top-15 feature importances from Random Forest and Gradient Boosting side-by-side |
| `bc_fig5_best_model.png` | Precision-Recall curve, predicted probability distributions, classification report heatmap |

---

## Requirements

```bash
pip install numpy pandas scikit-learn matplotlib seaborn
```

| Library      | Minimum Version |
|-------------|----------------|
| Python       | 3.8+            |
| numpy        | 1.21+           |
| pandas       | 1.3+            |
| scikit-learn | 1.0+            |
| matplotlib   | 3.4+            |
| seaborn      | 0.11+           |

---

## Usage

```bash
# Run the full pipeline — figures are saved to outputs/
python breast_cancer_ml_pipeline.py
```

### Predicting on New Data

```python
import numpy as np

# After the pipeline has run, `scaler` and best model are in memory
# Provide a 1×30 array of raw feature values
sample = np.array([[...]])   # 30 features
sample_scaled = scaler.transform(sample)
prediction = results["SVM (RBF)"]["model"].predict(sample_scaled)
print("Diagnosis:", "Benign" if prediction[0] == 1 else "Malignant")
```

### Plugging In Your Own CSV

```python
import pandas as pd
df = pd.read_csv("my_data.csv")
feature_cols = [c for c in df.columns if c not in ["target","diagnosis"]]
X = df[feature_cols].values
y = df["target"].values          # binary: 1=Benign, 0=Malignant
```

---

## Key Findings

### 🏆 Recommended Model: SVM (RBF)
- Highest ROC-AUC: **0.9957** — best at discriminating between classes at all thresholds
- Logistic Regression is a strong alternative with highest raw accuracy (**98.25%**) and most stable CV performance

### 🔬 Top-5 Predictive Features (Random Forest)

| Rank | Feature                 | Importance | Group  |
|------|------------------------|------------|--------|
| 1    | worst perimeter         | 0.1373     | worst  |
| 2    | worst area              | 0.1364     | worst  |
| 3    | worst concave points    | 0.1146     | worst  |
| 4    | mean concave points     | 0.0924     | mean   |
| 5    | worst radius            | 0.0848     | worst  |

### 📌 Notable Observations

- **`worst`-group features dominate** — the three largest measurements per image are more discriminative than the mean values
- **KNN achieves 100% recall on benign cases** — zero false negatives for benign tumors, which is clinically valuable (no missed benign cases)
- **All 7 models exceed 92% accuracy** — the dataset is highly separable, confirmed by PCA showing near-complete class separation in just 2 dimensions
- **SVM and Logistic Regression lead on AUC** (both ~0.995) despite very different model complexities — a strong signal that the data is linearly separable after scaling
- **Gradient Boosting has highest CV variance (±0.018)** — less stable than ensemble and linear methods on this dataset

---

## License

This project is licensed under the MIT License. The Wisconsin Breast Cancer Dataset is publicly available via `scikit-learn` and the UCI Machine Learning Repository.

---

## Acknowledgements

- Dataset: [UCI Machine Learning Repository — Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic))
- W.N. Street, W.H. Wolberg, O.L. Mangasarian (1993). *Nuclear feature extraction for breast tumor diagnosis.* IS&T/SPIE International Symposium on Electronic Imaging.
