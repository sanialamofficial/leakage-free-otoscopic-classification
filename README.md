# Multi-Class Otoscopic Image Classification with Leakage-Free Perceptual Deduplication

A computer vision and machine learning pipeline for automated 5-class ear pathology diagnosis from otoscopic imagery, featuring **perceptual hash clustering** to eliminate near-duplicate data leakage and a **multi-architecture deep feature ablation study** evaluated with clinical statistical rigor.

---

## 🎯 Project Purpose & Clinical Motivation

Accurate diagnosis of middle-ear and external-ear conditions via otoscopy is critical in primary care and ENT settings, yet aggregated public medical datasets often suffer from **intra-patient burst-shot leakage** (multiple near-identical frames of the same ear exam appearing in both training and test splits), leading to artificially inflated benchmark scores.

This project addresses both diagnostic accuracy and methodological integrity by:
1. Classifying otoscopic images across **5 distinct clinical categories**:
   - **Acute Otitis Media (AOM)**
   - **Cerumen Impaction (Earwax Plug)**
   - **Chronic Otitis Media (COM)**
   - **Myringosclerosis**
   - **Normal Tympanic Membrane**
2. Enforcing **strict leakage prevention** via perceptual hashing (`pHash`) and group-aware splitting (`GroupShuffleSplit`) so no patient/exam cluster spans across train, validation, and test sets.
3. Benchmarking **ResNet-101**, **DenseNet-121**, and **ResNet-50** deep embeddings paired with a class-balanced RBF-kernel Support Vector Machine (SVM).

---

## 🔬 Methodology & Pipeline Architecture

1. **Automated Dataset Ingestion & Label Normalization**
   - Downloads the UCI Machine Learning Otoscopic Image Dataset (`ucimachinelearning/otoscopic-image-dataset`, 3,000 raw images) via `kagglehub`.
   - Standardizes heterogeneous folder names into 5 canonical diagnostic labels to prevent label collapse.

2. **Two-Stage Data Leakage Prevention**
   - **Perceptual Hashing (`pHash`):** Computes perceptual hashes for all 3,000 images, reducing the dataset to **2,732 unique images** by removing exact/near-identical duplicates.
   - **Union-Find Case Clustering & Group Splitting:** Clusters images within a Hamming distance threshold ($\le 6$) into **1,663 distinct case groups**, then performs a 70% / 15% / 15% group-aware split (**Train:** 1,907 | **Validation:** 416 | **Test:** 409) with automated assertions verifying zero group overlap.

3. **Clinical Data Augmentation**
   - Training transformations simulate real-world otoscope variability: random resized cropping (`scale=(0.85, 1.0)`), horizontal flipping (left/right ear symmetry), $\pm 15^\circ$ rotation (camera tilt), and color jittering (otoscope LED warmth variations).

4. **Deep Feature Extraction & Classification**
   - Extracts fixed-length feature embeddings from ImageNet-pretrained backbones (**ResNet-101**, **DenseNet-121**, **ResNet-50**), standardizes features via `StandardScaler`, and trains a balanced RBF-kernel `SVC` (`C=1.0`, `probability=True`).

---

## 📊 Experimental Results

### 1. Multi-Architecture Ablation Study (Internal Test Set, $n = 409$)

| Feature Extractor Backbone | Classifier | Test Accuracy |
| :--- | :--- | :---: |
| **ResNet-101** (`IMAGENET1K_V2`) | RBF-SVM (`class_weight='balanced'`) | **96.58%** (95% CI: `[94.34%, 97.95%]`) |
| **DenseNet-121** (`IMAGENET1K_V1`) | RBF-SVM (`class_weight='balanced'`) | **96.33%** |
| **ResNet-50** (`IMAGENET1K_V2`) | RBF-SVM (`class_weight='balanced'`) | **95.84%** |

### 2. Per-Class Clinical Performance (ResNet-101 + SVM)

| Diagnostic Class | Precision | Recall (Sensitivity) | Specificity | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Acute Otitis Media** | 0.9888 | 1.0000 `[0.9582, 1.0000]` | 0.9969 `[0.9826, 0.9994]` | 0.9944 | 88 |
| **Cerumen Impaction** | 0.9877 | 0.9877 `[0.9333, 0.9978]` | 0.9970 `[0.9829, 0.9995]` | 0.9877 | 81 |
| **Chronic Otitis Media** | 0.9474 | 1.0000 `[0.9493, 1.0000]` | 0.9881 `[0.9699, 0.9954]` | 0.9730 | 72 |
| **Myringosclerosis** | 0.9125 | 0.9481 `[0.8739, 0.9796]` | 0.9789 `[0.9571, 0.9898]` | 0.9299 | 77 |
| **Normal** | 0.9880 | 0.9011 `[0.8226, 0.9471]` | 0.9969 `[0.9824, 0.9994]` | 0.9425 | 91 |
| **Macro / Overall Average** | **0.9648** | **0.9674** | — | **0.9655** | **409** |

*(95% Confidence Intervals computed via the Wilson score interval method.)*

### 3. Evaluation Visualizations

| Confusion Matrix | Multi-Class ROC Curves |
| :---: | :---: |
| ![Confusion Matrix](figures/confusion_matrix_original_test_fixed.png) | ![ROC Curves](figures/Figure1_Internal_ROC.png) |

---

## 🚀 How to Run

### Option 1: Google Colab (Recommended)
1. Upload `notebooks/otoscopic_classification_ablation.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Select a GPU runtime: **Runtime → Change runtime type → T4 GPU**.
3. Run all cells sequentially (`Runtime → Run all`). The notebook automatically installs `kagglehub` and `imagehash`, downloads the dataset, and generates all evaluation metrics and high-resolution plots.

### Option 2: Local Environment
1. **Clone the repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/otoscopic-image-classification.git
   cd otoscopic-image-classification