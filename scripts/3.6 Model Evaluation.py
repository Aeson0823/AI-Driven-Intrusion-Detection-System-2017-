
import json
from pathlib import Path

import joblib
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve
)


# ============================================================
# 1. PROJECT PATHS
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT = SCRIPT_DIR.parent

PROCESSED = PROJECT / "dataset" / "processed"
MODEL_DIR = PROJECT / "models"
RESULTS_DIR = PROJECT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = MODEL_DIR / "random_forest_baseline.joblib"

X_TEST_FILE = PROCESSED / "X_test.npy"
Y_TEST_FILE = PROCESSED / "y_test.npy"

FEATURE_NAMES_FILE = (
    MODEL_DIR / "random_forest_feature_names.pkl"
)


# Check required files
required_files = [
    MODEL_FILE,
    X_TEST_FILE,
    Y_TEST_FILE,
    FEATURE_NAMES_FILE
]

for file in required_files:
    if not file.exists():
        raise FileNotFoundError(
            f"Required file not found: {file}\n"
            "Please complete Stage 3.4 and Stage 3.5 first."
        )


# ============================================================
# 2. LOAD TRAINED MODEL AND TESTING DATA
# ============================================================

print("Loading trained Random Forest model...")

model = joblib.load(MODEL_FILE)

print("Model loaded successfully!")

print("\nLoading testing dataset...")

# Memory-mapped loading reduces RAM usage
X_test = np.load(
    X_TEST_FILE,
    mmap_mode="r"
)

y_test = np.load(Y_TEST_FILE)

feature_names = joblib.load(FEATURE_NAMES_FILE)

print("\nTesting features shape:", X_test.shape)
print("Testing labels shape:", y_test.shape)
print("Number of model features:", len(feature_names))


# ============================================================
# 3. VALIDATE TESTING DATA
# ============================================================

print("\nChecking testing dataset...")

if X_test.shape[0] != y_test.shape[0]:
    raise ValueError(
        "Testing features and labels have different row counts."
    )

if X_test.shape[1] != len(feature_names):
    raise ValueError(
        "Testing feature count does not match saved feature names."
    )

if X_test.shape[1] != model.n_features_in_:
    raise ValueError(
        "Testing feature count does not match trained model."
    )

if not np.isin(np.unique(y_test), [0, 1]).all():
    raise ValueError("Testing labels must contain 0 and 1.")

print("Testing dataset validation passed!")


# ============================================================
# 4. PREDICT TESTING DATA IN BATCHES
# ============================================================

print("\nStarting model prediction...")

chunk_size = 25000

number_of_records = X_test.shape[0]

# Store predicted labels and malicious probabilities
y_pred = np.empty(
    number_of_records,
    dtype=np.int8
)

y_score = np.empty(
    number_of_records,
    dtype=np.float32
)

# Find the probability column representing malicious class 1
positive_class_index = np.where(
    model.classes_ == 1
)[0]

if len(positive_class_index) != 1:
    raise ValueError(
        "The trained model does not contain malicious class 1."
    )

positive_class_index = positive_class_index[0]


for start in range(0, number_of_records, chunk_size):

    end = min(
        start + chunk_size,
        number_of_records
    )

    # Load one batch into memory
    X_batch = np.asarray(
        X_test[start:end],
        dtype=np.float32
    )

    # Predict class probabilities
    probabilities = model.predict_proba(X_batch)

    # Predict final class
    predicted_classes = np.argmax(
        probabilities,
        axis=1
    )

    y_pred[start:end] = model.classes_[
        predicted_classes
    ].astype(np.int8)

    # Store probability of malicious traffic
    y_score[start:end] = probabilities[
        :, positive_class_index
    ]

    print(
        f"Processed {end:,} / {number_of_records:,} records"
    )

print("\nPrediction completed successfully!")


# ============================================================
# 5. CALCULATE EVALUATION METRICS
# ============================================================

print("\nCalculating evaluation metrics...")

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    y_score
)


# ============================================================
# 6. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

# False Positive Rate
fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

# False Negative Rate
fnr = fn / (fn + tp) if (fn + tp) > 0 else 0

# Specificity
specificity = (
    tn / (tn + fp)
    if (tn + fp) > 0
    else 0
)


# ============================================================
# 7. DISPLAY RESULTS
# ============================================================

print("\n============================================")
print("RANDOM FOREST EVALUATION RESULTS")
print("============================================")

print(f"Accuracy:       {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Precision:      {precision:.4f}")
print(f"Recall:         {recall:.4f}")
print(f"F1-score:       {f1:.4f}")
print(f"ROC-AUC:        {roc_auc:.4f}")
print(f"False Positive Rate: {fpr:.4f} ({fpr * 100:.2f}%)")
print(f"False Negative Rate: {fnr:.4f} ({fnr * 100:.2f}%)")
print(f"Specificity:    {specificity:.4f}")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Benign", "Malicious"],
        digits=4,
        zero_division=0
    )
)

print("\nConfusion Matrix Details:")
print("True Negative:", tn)
print("False Positive:", fp)
print("False Negative:", fn)
print("True Positive:", tp)



# ============================================================
# 8. GENERATE CONFUSION MATRIX GRAPH
# ============================================================

# ============================================================
# 8. GENERATE CONFUSION MATRIX GRAPH
# ============================================================

fig, ax = plt.subplots(figsize=(8, 6))

image = ax.imshow(cm, interpolation="nearest", cmap="Blues")

ax.set_title("Random Forest Confusion Matrix")
ax.set_xlabel("Predicted Label")
ax.set_ylabel("Actual Label")

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])

ax.set_xticklabels(["Benign", "Malicious"])
ax.set_yticklabels(["Benign", "Malicious"])

for i in range(2):
    for j in range(2):

        # Change TP (bottom-right) to white
        text_color = "white" if (i == 0 and j == 0) else "black"

        ax.text(
            j,
            i,
            f"{cm[i, j]:,}",
            ha="center",
            va="center",
            fontsize=12,
            color=text_color,
            fontweight="bold" if (i == 1 and j == 1) else "normal"
        )

fig.colorbar(image, ax=ax)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "confusion_matrix.png",
    dpi=300
)

plt.close()


# ============================================================
# 9. GENERATE ROC CURVE
# ============================================================

fpr_curve, tpr_curve, thresholds = roc_curve(
    y_test,
    y_score
)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr_curve,
    tpr_curve,
    label=f"Random Forest (AUC = {roc_auc:.4f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Guess"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("Random Forest ROC Curve")

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "roc_curve.png",
    dpi=300
)

plt.close()


# ============================================================
# 10. SAVE EVALUATION RESULTS
# ============================================================

results = {

    "model": "Random Forest",

    "accuracy": float(accuracy),

    "precision": float(precision),

    "recall": float(recall),

    "f1_score": float(f1),

    "roc_auc": float(roc_auc),

    "false_positive_rate": float(fpr),

    "false_negative_rate": float(fnr),

    "specificity": float(specificity),

    "confusion_matrix": {
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp)
    },

    "testing_records": int(number_of_records),

    "number_of_features": int(X_test.shape[1])

}

with (
    RESULTS_DIR / "random_forest_evaluation.json"
).open("w", encoding="utf-8") as file:

    json.dump(
        results,
        file,
        indent=4
    )


# Save predictions for future analysis
np.save(
    RESULTS_DIR / "y_pred.npy",
    y_pred
)

np.save(
    RESULTS_DIR / "y_score.npy",
    y_score
)


# ============================================================
# 11. FINISH
# ============================================================

print("\n============================================")
print("3.6 MODEL EVALUATION COMPLETED")
print("============================================")

print("\nGenerated files:")

print("- confusion_matrix.png")
print("- roc_curve.png")
print("- random_forest_evaluation.json")
print("- y_pred.npy")
print("- y_score.npy")

print("\nYour Random Forest model has been evaluated!")
