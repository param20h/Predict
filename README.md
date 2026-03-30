# PREDICT — Coronary Artery Calcium Segmentation Pipeline

> **Raw CT Scan → Deep Learning Segmentation → Agatston Score → Clinical Risk Category**

End-to-end deep learning system for automated Coronary Artery Calcium (CAC) detection and quantification from cardiac CT scans.

## 🏗️ Architecture

```
CT Scan (DICOM/NIfTI)
    │
    ▼
┌─────────────────┐
│  Data Loader    │ ← pydicom / nibabel / SimpleITK
│  (DICOM/NIfTI)  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Preprocessing  │ ← HU windowing, normalization, resampling
│                 │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Segmentation   │ ← U-Net / Attention U-Net (PyTorch + MONAI)
│  Model          │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Post-process   │ ← Threshold, connected components
│  + Evaluation   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Agatston Score │ ← Clinical calcium scoring algorithm
│  + Risk Stratif │
└─────────────────┘
```

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place CT data in data/raw/

# 3. Preprocess
python -m src.data.preprocessing

# 4. Train
python -m src.training.trainer

# 5. Evaluate
python -m src.evaluation.evaluate

# 6. Full pipeline (single scan → score)
python -m src.pipeline --scan path/to/scan --model outputs/checkpoints/best.pth
```

## 📊 Metrics

| Metric | Description |
|--------|-------------|
| Dice Coefficient | Overlap between predicted and ground truth masks |
| IoU (Jaccard) | Intersection over Union |
| Precision | Fraction of predicted calcium that is correct |
| Recall | Fraction of actual calcium that is detected |
| Hausdorff Distance | Maximum surface distance |

## 📁 Project Structure

```
predict/
├── config.yaml              # All hyperparameters and settings
├── requirements.txt
├── data/
│   ├── raw/                 # Original CT scans
│   └── processed/           # Preprocessed arrays
├── src/
│   ├── config.py            # Config loader
│   ├── pipeline.py          # End-to-end inference
│   ├── data/                # Loading, preprocessing, augmentation
│   ├── models/              # U-Net, Attention U-Net, losses
│   ├── training/            # Training loop, callbacks
│   ├── evaluation/          # Metrics, evaluation, visualization
│   └── clinical/            # Agatston scoring, risk stratification
├── notebooks/               # Exploration and demo notebooks
├── outputs/                 # Checkpoints, logs, predictions
└── tests/                   # Unit tests
```

## 📖 Dataset

This project uses the [COCA (Coronary Calcium and Chest CTs)](https://stanfordaimi.azurewebsites.net/datasets/e8ca74dc-8dd4-4340-815a-60b41f6cb2aa) dataset from Stanford AIMI.

## 📄 License

Research use only. See dataset-specific license agreements.
