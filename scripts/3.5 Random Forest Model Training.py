
from pathlib import Path
import gc
import json
import time

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier


# ============================================================
# PROJECT PATHS
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT = SCRIPT_DIR.parent

PROCESSED = PROJECT / "dataset" / "processed"
MODEL_DIR = PROJECT / "models"
RESULTS_DIR = PROJECT / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


TRAIN_FEATURES_FILE = PROCESSED / "X_train.npy"
TRAIN_LABELS_FILE = PROCESSED / "y_train.npy"
FEATURE_NAMES_FILE = PROCESSED / "feature_names.pkl"


# Check required files
required_files = [
    TRAIN_FEATURES_FILE,
    TRAIN_LABELS_FILE,
    FEATURE_NAMES_FILE
]

for file in required_files:
    if not file.exists():
        raise FileNotFoundError(
            f"Required file not found: {file}\n"
            "Please complete Stage 3.4 first."
        )


# ============================================================
# 2. LOAD TRAINING DATA
# ============================================================

print("Loading prepared training data...")

X_train = np.load(
    TRAIN_FEATURES_FILE,
    mmap_mode="r"
)

y_train = np.load(TRAIN_LABELS_FILE)

feature_names = joblib.load(FEATURE_NAMES_FILE)

print("Training features shape:", X_train.shape)
print("Training labels shape:", y_train.shape)
print("Number of features:", len(feature_names))

print("\nTraining label distribution:")
print("Benign (0):", int(np.sum(y_train == 0)))
print("Malicious (1):", int(np.sum(y_train == 1)))


# Validate dataset dimensions
if X_train.ndim != 2:
    raise ValueError("Training features must be 2-dimensional.")

if X_train.shape[0] != y_train.shape[0]:
    raise ValueError("Training features and labels do not match.")

if X_train.shape[1] != len(feature_names):
    raise ValueError("Feature names do not match feature columns.")

if not np.isin(np.unique(y_train), [0, 1]).all():
    raise ValueError("Expected binary labels 0 and 1.")


# ============================================================
# 3. VALIDATE FEATURES
# ============================================================

print("\nChecking for missing and infinite values...")

chunk_size = 100_000
invalid_found = False

for start in range(0, X_train.shape[0], chunk_size):

    end = min(
        start + chunk_size,
        X_train.shape[0]
    )

    if not np.isfinite(X_train[start:end]).all():
        invalid_found = True
        break

if invalid_found:
    raise ValueError(
        "Training features contain NaN or infinite values. "
        "Check Stage 3.4."
    )

print("Feature validation passed!")


# ============================================================
# 4. CONFIGURE RANDOM FOREST
# ============================================================

model = RandomForestClassifier(
    n_estimators=50,
    max_depth=20,
    min_samples_leaf=2,
    max_features="sqrt",
    class_weight="balanced_subsample",
    bootstrap=True,
    max_samples=0.5,
    random_state=42,
    n_jobs=2,
    verbose=1
)

print("\nRandom Forest configuration:")
print("Number of trees:", model.n_estimators)
print("Maximum depth:", model.max_depth)
print("Minimum samples per leaf:", model.min_samples_leaf)
print("Maximum features:", model.max_features)
print("Class weighting:", model.class_weight)
print("Parallel jobs:", model.n_jobs)


# ============================================================
# 5. TRAIN RANDOM FOREST
# ============================================================

print("\nStarting Random Forest training...")
print("Please allow the training process to complete.")

start_time = time.time()

model.fit(X_train, y_train)

training_seconds = time.time() - start_time

print("\nRandom Forest training completed!")

print(
    f"Training time: {training_seconds:.2f} seconds"
)


# ============================================================
# 6. SAVE TRAINED MODEL
# ============================================================

MODEL_FILE = MODEL_DIR / "random_forest_baseline.joblib"

MODEL_FEATURES_FILE = (
    MODEL_DIR / "random_forest_feature_names.pkl"
)

SUMMARY_FILE = (
    RESULTS_DIR / "random_forest_training_summary.json"
)

print("\nSaving trained model...")

joblib.dump(
    model,
    MODEL_FILE,
    compress=3
)

joblib.dump(
    feature_names,
    MODEL_FEATURES_FILE
)


# Save training information
summary = {
    "model": "RandomForestClassifier",
    "training_rows": int(X_train.shape[0]),
    "number_of_features": int(X_train.shape[1]),
    "benign_training_rows": int(np.sum(y_train == 0)),
    "malicious_training_rows": int(np.sum(y_train == 1)),
    "training_time_seconds": round(training_seconds, 2),
    "parameters": {
        "n_estimators": 50,
        "max_depth": 20,
        "min_samples_leaf": 2,
        "max_features": "sqrt",
        "class_weight": "balanced_subsample",
        "bootstrap": True,
        "max_samples": 0.5,
        "random_state": 42,
        "n_jobs": 2
    },
    "model_file": str(MODEL_FILE)
}

with SUMMARY_FILE.open("w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4)


# ============================================================
# 7. FINISH
# ============================================================

print("\n======================================")
print("3.5 RANDOM FOREST TRAINING COMPLETED")
print("======================================")

print("Model saved:", MODEL_FILE)
print("Feature names saved:", MODEL_FEATURES_FILE)
print("Training summary saved:", SUMMARY_FILE)

print("\nThe trained model is ready for Stage 3.6!")

del X_train
del y_train

gc.collect()
