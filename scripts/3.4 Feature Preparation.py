import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import gc

from sklearn.model_selection import train_test_split

# ============================================================
# 1. LOAD CLEANED DATASET
# ============================================================

PROJECT = Path(__file__).resolve().parent

PROCESSED = PROJECT / "dataset" / "processed"

INPUT_FILE = PROCESSED / "cicids2017_cleaned.pkl"

df = pd.read_pickle(INPUT_FILE)

print("Cleaned dataset loaded successfully!")
print("Dataset shape:", df.shape)


# ============================================================
# 2. SEPARATE FEATURES (X) AND LABELS (y)
# ============================================================

# Extract target labels
y = df["BinaryLabel"].astype(np.int8).copy()

# Remove unnecessary columns directly from dataframe
exclude_columns = [
    "Label",
    "BinaryLabel",
    "_source_file",
    "Flow ID",
    "Source IP",
    "Destination IP",
    "Timestamp"
]

df.drop(
    columns=exclude_columns,
    errors="ignore",
    inplace=True
)

# Keep numerical features and convert to float32
X = df.select_dtypes(
    include=[np.number]
).astype(np.float32)

# Remove remaining infinity values
X.replace(
    [np.inf, -np.inf],
    np.nan,
    inplace=True
)

print("\nFeatures (X):", X.shape)
print("Target (y):", y.shape)

print("\nTarget distribution:")
print(y.value_counts())

# Release original dataframe memory
del df
gc.collect()


# ============================================================
# 3. SPLIT DATASET INTO TRAINING AND TESTING
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nDataset splitting completed!")

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("Training labels:", y_train.shape)
print("Testing labels:", y_test.shape)

# Release original X and y memory
del X
del y
gc.collect()


# ============================================================
# 4. MEDIAN IMPUTATION (MEMORY OPTIMISED)
# ============================================================

print("\nStarting median imputation...")

# Find columns containing missing values in either dataset
missing_columns = [
    column for column in X_train.columns
    if X_train[column].isna().any()
    or X_test[column].isna().any()
]

print("Columns containing missing values:")
print(missing_columns)

# Store median values for future predictions
imputation_values = {}

# Identify columns that cannot be imputed
columns_to_drop = []

# Calculate median using training data only
for column in missing_columns:

    median_value = X_train[column].median()

    if pd.isna(median_value):

        print("Cannot calculate median for:", column)

        columns_to_drop.append(column)

        continue

    # Store median value
    imputation_values[column] = float(median_value)

    # Fill missing values in training data
    X_train[column] = X_train[column].fillna(
        np.float32(median_value)
    )

    # Use the SAME training median for testing data
    X_test[column] = X_test[column].fillna(
        np.float32(median_value)
    )

    print(
        f"{column} median value: {median_value}"
    )


# Remove columns that cannot be imputed from training data
if columns_to_drop:

    X_train.drop(
        columns=columns_to_drop,
        inplace=True
    )

    X_test.drop(
        columns=columns_to_drop,
        inplace=True
    )

print("\nMedian imputation completed!")


# ============================================================
# 5. VERIFY MISSING VALUES
# ============================================================

training_missing = int(
    X_train.isna().sum().sum()
)

testing_missing = int(
    X_test.isna().sum().sum()
)

print("\nRemaining missing values:")

print("Training:", training_missing)
print("Testing:", testing_missing)

if training_missing > 0 or testing_missing > 0:
    raise ValueError(
        "Missing values still exist. Check the preprocessing process."
    )


# ============================================================
# 6. SAVE PREPARED DATASET
# ============================================================

PROCESSED.mkdir(
    parents=True,
    exist_ok=True
)

# Save target labels
np.save(
    PROCESSED / "y_train.npy",
    y_train.to_numpy(dtype=np.int8)
)

np.save(
    PROCESSED / "y_test.npy",
    y_test.to_numpy(dtype=np.int8)
)

# Save feature names in correct order
feature_names = X_train.columns.tolist()

joblib.dump(
    feature_names,
    PROCESSED / "feature_names.pkl"
)

# Save median values for future predictions
joblib.dump(
    imputation_values,
    PROCESSED / "median_imputation_values.pkl"
)

# Save columns removed due to missing training data
joblib.dump(
    columns_to_drop,
    PROCESSED / "dropped_features.pkl"
)

# Save training features
np.save(
    PROCESSED / "X_train.npy",
    X_train.to_numpy(dtype=np.float32, copy=False)
)

print("\nTraining dataset saved!")


# Release training memory before saving testing data
del X_train
gc.collect()

# Save testing features
np.save(
    PROCESSED / "X_test.npy",
    X_test.to_numpy(dtype=np.float32, copy=False)
)

print("Testing dataset saved!")


# ============================================================
# 7. FINAL RESULTS
# ============================================================

print("\n====================================")
print("FEATURE PREPARATION COMPLETED")
print("====================================")

print("Training records:", y_train.shape[0])
print("Testing records:", y_test.shape[0])

print("Number of features:", len(feature_names))

print("Training missing values:", training_missing)
print("Testing missing values:", testing_missing)

print("\nSaved files:")
print("- X_train.npy")
print("- X_test.npy")
print("- y_train.npy")
print("- y_test.npy")
print("- feature_names.pkl")
print("- median_imputation_values.pkl")
print("- dropped_features.pkl")

print("\nAll datasets prepared successfully!")