"""
Credit Card Fraud Detection with Machine Learning
=================================================
Binary classification using Decision Tree and Random Forest classifiers.
Addresses class imbalance using SMOTE oversampling.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import itertools
from collections import Counter

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from imblearn.over_sampling import SMOTE


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------

def plot_confusion_matrix(cm, classes, title="Confusion Matrix", cmap=plt.cm.Blues):
    """Plot a formatted confusion matrix."""
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest", cmap=cmap)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes)
    plt.yticks(tick_marks, classes)

    thresh = cm.max() / 2.0
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(
            j, i, format(cm[i, j], "d"),
            horizontalalignment="center",
            color="white" if cm[i, j] > thresh else "black",
        )

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.show()


def print_metrics(actuals, predictions):
    """Print accuracy, precision, recall, and F1-score."""
    print("Accuracy  : {:.5f}".format(accuracy_score(actuals, predictions)))
    print("Precision : {:.5f}".format(precision_score(actuals, predictions)))
    print("Recall    : {:.5f}".format(recall_score(actuals, predictions)))
    print("F1-score  : {:.5f}".format(f1_score(actuals, predictions)))


# ---------------------------------------------------------------------------
# Step 1 – Exploratory Data Analysis (EDA)
# ---------------------------------------------------------------------------

print("=" * 60)
print("STEP 1: EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# Load dataset  (place creditcard.csv inside the data/ folder)
dataframe = pd.read_csv("data/creditcard.csv")

print("\n--- First 5 rows ---")
print(dataframe.head())

print("\n--- Null values present? ---")
print(dataframe.isnull().values.any())

print("\n--- Summary of 'Amount' feature ---")
print(dataframe["Amount"].describe())

# Class distribution
non_fraud = len(dataframe[dataframe.Class == 0])
fraud     = len(dataframe[dataframe.Class == 1])
fraud_pct = (fraud / (fraud + non_fraud)) * 100

print("\nNumber of Genuine transactions : ", non_fraud)
print("Number of Fraud transactions   : ", fraud)
print("Percentage of Fraud transactions: {:.4f}%".format(fraud_pct))

# Plot class distribution
labels = ["Genuine", "Fraud"]
count_classes = dataframe.value_counts(dataframe["Class"], sort=True)
count_classes.plot(kind="bar", rot=0, color=["steelblue", "tomato"])
plt.title("Visualization of Labels")
plt.ylabel("Count")
plt.xticks(range(2), labels)
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------------------
# Feature Engineering – scale Amount, drop Time
# ---------------------------------------------------------------------------

scaler = StandardScaler()
dataframe["NormalizedAmount"] = scaler.fit_transform(
    dataframe["Amount"].values.reshape(-1, 1)
)
dataframe.drop(["Amount", "Time"], inplace=True, axis=1)

Y = dataframe["Class"]
X = dataframe.drop(["Class"], axis=1)

# 70 / 30 train-test split
train_X, test_X, train_Y, test_Y = train_test_split(
    X, Y, test_size=0.3, random_state=42
)

print("\nShape of train_X :", train_X.shape)
print("Shape of test_X  :", test_X.shape)


# ---------------------------------------------------------------------------
# Step 2 – Build Classifiers
# ---------------------------------------------------------------------------

print("\n" + "=" * 60)
print("STEP 2: BUILDING CLASSIFIERS")
print("=" * 60)

decision_tree  = DecisionTreeClassifier()
random_forest  = RandomForestClassifier(n_estimators=100)


# ---------------------------------------------------------------------------
# Step 3 – Train and Evaluate (before oversampling)
# ---------------------------------------------------------------------------

print("\n" + "=" * 60)
print("STEP 3: TRAINING & EVALUATION (Original Data)")
print("=" * 60)

# --- Decision Tree ---
decision_tree.fit(train_X, train_Y)
predictions_dt       = decision_tree.predict(test_X)
decision_tree_score  = decision_tree.score(test_X, test_Y) * 100

# --- Random Forest ---
random_forest.fit(train_X, train_Y)
predictions_rf      = random_forest.predict(test_X)
random_forest_score = random_forest.score(test_X, test_Y) * 100

print("\nDecision Tree Score : {:.4f}%".format(decision_tree_score))
print("Random Forest Score : {:.4f}%".format(random_forest_score))

# Confusion matrix – Decision Tree
cm_dt = confusion_matrix(test_Y, predictions_dt.round())
print("\nConfusion Matrix – Decision Tree")
print(cm_dt)
plot_confusion_matrix(cm_dt, classes=[0, 1], title="Confusion Matrix – Decision Tree")

print("\nEvaluation of Decision Tree Model")
print_metrics(test_Y, predictions_dt.round())

# Confusion matrix – Random Forest
cm_rf = confusion_matrix(test_Y, predictions_rf.round())
print("\nConfusion Matrix – Random Forest")
print(cm_rf)
plot_confusion_matrix(cm_rf, classes=[0, 1], title="Confusion Matrix – Random Forest")

print("\nEvaluation of Random Forest Model")
print_metrics(test_Y, predictions_rf.round())


# ---------------------------------------------------------------------------
# Address Class Imbalance with SMOTE
# ---------------------------------------------------------------------------

print("\n" + "=" * 60)
print("ADDRESSING CLASS IMBALANCE WITH SMOTE")
print("=" * 60)

X_resampled, Y_resampled = SMOTE().fit_resample(X, Y)

print("\nResampled shape of X :", X_resampled.shape)
print("Resampled shape of Y :", Y_resampled.shape)
print("Class distribution after SMOTE:", Counter(Y_resampled))

# Re-split the resampled data
train_X, test_X, train_Y, test_Y = train_test_split(
    X_resampled, Y_resampled, test_size=0.3, random_state=42
)

# Train Random Forest on resampled data
rf_resampled = RandomForestClassifier(n_estimators=100)
rf_resampled.fit(train_X, train_Y)
predictions_resampled       = rf_resampled.predict(test_X)
random_forest_score_resampled = rf_resampled.score(test_X, test_Y) * 100

print("\nRandom Forest Score (after SMOTE): {:.4f}%".format(random_forest_score_resampled))

# Confusion matrix – Random Forest after SMOTE
cm_resampled = confusion_matrix(test_Y, predictions_resampled.round())
print("\nConfusion Matrix – Random Forest (After Oversampling)")
print(cm_resampled)
plot_confusion_matrix(
    cm_resampled,
    classes=[0, 1],
    title="Confusion Matrix – Random Forest After Oversampling",
)

print("\nEvaluation of Random Forest Model (After Oversampling)")
print_metrics(test_Y, predictions_resampled.round())

print("\n" + "=" * 60)
print("DONE – Credit Card Fraud Detection complete.")
print("=" * 60)
