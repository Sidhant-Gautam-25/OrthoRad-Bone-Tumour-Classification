# OrthoRad – Bone Tumour Classification

**OrthoRad** is a machine learning project that analyses bone X-ray images and classifies them into three categories:

- **Benign** – Non-cancerous tumour
- **Malignant** – Cancerous tumour
- **Normal** – No tumour detected

The project combines image processing, feature extraction, and machine learning to support research and educational experiments in bone tumour classification.

> **Important:** OrthoRad is a research and educational prototype, not a medical device. It must not be used to diagnose patients or make clinical decisions.

---

## 1. Project Overview

OrthoRad uses traditional machine learning techniques to extract information from bone X-ray images and classify them.

The main components are:

1. Image preprocessing
2. Feature extraction
3. Feature selection
4. Class imbalance handling
5. Machine learning classification
6. Model evaluation
7. Interactive Streamlit dashboard

### Image Processing and Feature Extraction

The project uses:

- Grayscale conversion
- Image resizing
- CLAHE contrast enhancement
- HOG – Histogram of Oriented Gradients
- GLCM – Gray-Level Co-occurrence Matrix
- LBP – Local Binary Patterns
- Gabor filters
- FFT-based frequency features
- Intensity statistics

---

## 2. Machine Learning Models

OrthoRad experiments with four individual machine learning models:

| Model | Purpose |
|---|---|
| Logistic Regression | Baseline classification |
| Random Forest | Tree-based classification |
| XGBoost | Gradient boosting |
| Support Vector Machine (SVM) | Kernel-based classification |

### Main Model: Soft-Voting Ensemble

The primary OrthoRad model combines three classifiers:

- Support Vector Machine
- Random Forest
- XGBoost

It uses **equal-weight soft voting**, combining the predicted class probabilities from all three models to produce the final classification.

The Logistic Regression model is used as an additional baseline.

---

## 3. Dataset

OrthoRad was developed using the BTXRD bone X-ray dataset.

The dataset contains 3,746 images:

| Class | Number of Images |
|---|---:|
| Benign | 1,525 |
| Malignant | 342 |
| Normal | 1,879 |
| **Total** | **3,746** |

### Dataset Setup

The dataset is not included in this repository. Obtain it from its authorized source and ensure you have permission to use it.

Arrange the files as follows:

```text
data/
└── BTXRD/
    ├── images/
    │   ├── image1.jpeg
    │   ├── image2.jpeg
    │   └── ...
    └── dataset.csv
```

The metadata file should contain the columns expected by the project configuration, including:

- `image_id`
- `label`

Check `config.yaml` for dataset and preprocessing settings.

---

## 4. Installation

### Requirements

- Python 3.9
- pip
- Git
- BTXRD dataset (obtained separately)

### Step 1: Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd <YOUR_REPOSITORY_NAME>
```

Replace the placeholders with your GitHub repository URL and folder name.

### Step 2: Create a virtual environment

```bash
python3 -m venv .venv
```

### Step 3: Activate the environment

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

For reproducibility, use compatible package versions for the saved model. The development environment used Python 3.9.6, scikit-learn 1.6.1, and XGBoost 2.1.4.

---

## 5. Train the Models

After placing the dataset in the expected location, run:

```bash
python train.py --data-root data/BTXRD
```

The training pipeline is designed to train the individual classifiers and the ensemble.

**Note:** Training can take time because image preprocessing and feature extraction are computationally intensive.

---

## 6. Run the OrthoRad Dashboard

Start the Streamlit application:

```bash
streamlit run app/app.py --server.address 127.0.0.1
```

Open the following address in your browser:

```text
http://localhost:8501
```

The application provides an interface for interacting with the project's bone tumour classification system.

---

## 7. Model Performance

The saved equal-weight soft-voting ensemble was evaluated on a held-out test set of 750 images.

| Metric | Result |
|---|---:|
| Accuracy | 68.67% |
| Macro F1-score | 57.27% |
| Balanced Accuracy | 55.60% |
| Malignant Recall | 21.74% |

### Important Performance Limitation

The ensemble correctly identified only 15 of the 69 malignant test images.

This means it missed 54 malignant cases in the test set. Its malignant-class recall is therefore low.

**The model is not suitable for clinical diagnosis or screening.** These results should be interpreted as experimental research findings, not evidence of medical effectiveness.

---

## 8. Project Structure

```text
OrthoRad/
│
├── app/
│   ├── app.py
│   ├── patient_db.py
│   └── predictor.py
│
├── bone_model/
│
├── models/
│   ├── ensemble_model.joblib
│   └── label_encoder.joblib
│
├── src/
│   ├── data_loader.py
│   ├── preprocessor.py
│   ├── feature_extractor.py
│   ├── model_trainer.py
│   └── evaluator.py
│
├── experiments/
├── notebooks/
├── reports/
├── tests/
│
├── config.yaml
├── requirements.txt
├── train.py
├── evaluate.py
├── bone_tumor_detector.py
└── README.md
```

### Important Files

| File | Description |
|---|---|
| `train.py` | Main model training script |
| `evaluate.py` | Model evaluation |
| `config.yaml` | Project configuration |
| `requirements.txt` | Python dependencies |
| `src/preprocessor.py` | Image preprocessing |
| `src/feature_extractor.py` | Feature extraction |
| `src/model_trainer.py` | Model training and ensemble |
| `src/evaluator.py` | Evaluation and metrics |
| `app/app.py` | Streamlit dashboard |
| `app/predictor.py` | Prediction functionality |
| `models/ensemble_model.joblib` | Saved soft-voting ensemble |
| `models/label_encoder.joblib` | Saved class label encoder |

---

## 9. Reproducibility and Model Compatibility

The saved model was created using a particular Python and machine learning library environment.

For reliable results:

- Use compatible scikit-learn and XGBoost versions.
- Keep the preprocessing and feature extraction pipeline consistent.
- Use the same class-label mapping as the saved label encoder.
- Do not load model files from untrusted sources.

The repository contains the primary ensemble and its label encoder. The original dataset and generated training arrays are not included.

---

## 10. Disclaimer

**FOR RESEARCH AND EDUCATIONAL PURPOSES ONLY.**

OrthoRad is an experimental machine learning project. It has not been established as a clinically validated diagnostic system.

- Do not use its predictions for patient diagnosis.
- Do not use it to decide treatment.
- Do not replace professional medical evaluation with model predictions.

---

## 11. License and Dataset

Dataset redistribution rights and software licensing must be checked before assigning a public license.

The BTXRD dataset is not distributed with this repository. Users must obtain it through an authorized source and comply with its applicable terms.