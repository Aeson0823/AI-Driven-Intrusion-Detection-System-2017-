import pandas as pd
from pathlib import Path
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent

data_folder = PROJECT_DIR / "dataset" / "raw"

csv_files = sorted(data_folder.glob("*.csv"))

dataframes = []

for file in csv_files:

    temp = pd.read_csv(file, low_memory=False)

    # Remove unnecessary whitespace from column names
    temp.columns = temp.columns.str.strip()

    # Keep track of the original source file
    temp["_source_file"] = file.name

    dataframes.append(temp)

# Combine all CSV files
df = pd.concat(dataframes, ignore_index=True)

print("Combined dataset shape:", df.shape)

# Remove whitespace around labels
df["Label"] = df["Label"].astype("string").str.strip()

# Count each traffic category
print(df["Label"].value_counts())

# Count benign and malicious traffic
print("\nNumber of records:", len(df))

# Check missing values
print("Missing values:")
print(df.isnull().sum().sort_values(ascending=False).head(20))

# Check infinite values in numerical columns
numeric_df = df.select_dtypes(include=np.number)

print("\nInfinite values:")
print(np.isinf(numeric_df).sum().sort_values(ascending=False).head(20))


project_folder = Path(__file__).resolve().parent
processed_folder = project_folder / "dataset" / "processed"
processed_folder.mkdir(parents=True, exist_ok=True)

combined_file = processed_folder / "cicids2017_combined.pkl"
df.to_pickle(combined_file)

print("Combined dataset saved to:", combined_file)