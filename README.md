# Credit Card Fraud Detection

A binary classification project that detects fraudulent credit card transactions using **Decision Tree** and **Random Forest** classifiers. Class imbalance is addressed with **SMOTE** (Synthetic Minority Over-sampling Technique).

---

## Project Structure

```
credit_card_fraud_detection/
├── fraud_detection.py   # Main project script
├── requirements.txt     # Python dependencies
├── README.md            # This file
└── data/
    ├── README.txt       # Dataset download instructions
    └── creditcard.csv   # ← Place the dataset here (not included)
```

---

## Dataset

The dataset is **not** included in this repository due to its size and licensing.

Download `creditcard.csv` from Kaggle:  
[https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

Once downloaded, place the file at:
```
credit_card_fraud_detection/data/creditcard.csv
```

| Property | Value |
|---|---|
| Total transactions | 284,807 |
| Fraud transactions | 492 (~0.17%) |
| Features | 31 (V1–V28 PCA, Time, Amount, Class) |

---

## Setup & Installation

### 1. Create a virtual environment (recommended)

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Project

Make sure `creditcard.csv` is placed in the `data/` folder, then run:

```bash
python fraud_detection.py
```

---

## What the Script Does

| Step | Description |
|---|---|
| **EDA** | Loads data, checks for nulls, summarises the `Amount` feature, and plots class distribution |
| **Preprocessing** | Scales `Amount` with `StandardScaler`, drops `Time`, splits 70/30 |
| **Model Training** | Trains a Decision Tree and a Random Forest on the original data |
| **Evaluation** | Reports accuracy, precision, recall, F1-score, and confusion matrices |
| **SMOTE** | Resamples the minority (fraud) class to fix class imbalance |
| **Re-evaluation** | Retrains Random Forest on SMOTE data and compares performance |

---

## Libraries Used

| Library | Version |
|---|---|
| Python | 3.9 – 3.12 |
| NumPy | ≥ 1.26.0 |
| Pandas | ≥ 2.0.0 |
| Scikit-learn | ≥ 1.3.0 |
| Matplotlib | ≥ 3.7.0 |
| imbalanced-learn | ≥ 0.11.0 |

---

## Results Summary

- Random Forest outperforms Decision Tree on the original imbalanced data.
- After applying SMOTE, the Random Forest achieves **>99% accuracy** with significantly improved recall on the fraud class.
