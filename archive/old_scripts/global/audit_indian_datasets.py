
import os
import glob
import pandas as pd

DATA_DIR = "dataset/india"
OUTPUT_DIR = "outputs/global/india_audit"

os.makedirs(OUTPUT_DIR, exist_ok=True)

files = glob.glob(os.path.join(DATA_DIR, "*.csv"))

if not files:
    raise FileNotFoundError("No Indian CSV datasets found.")

summary = []

for file in files:

    print("\n" + "=" * 90)
    print("FILE:", os.path.basename(file))
    print("=" * 90)

    df = None

    for encoding in ["utf-8", "utf-8-sig", "cp1252", "latin1"]:
        try:
            df = pd.read_csv(file, encoding=encoding, low_memory=False)
            break
        except UnicodeDecodeError:
            continue

    if df is None:
        print("Could not decode file.")
        continue

    print("Shape:", df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes.to_string())

    print("\nMissing values:")
    print(df.isnull().sum().to_string())

    print("\nDuplicate records:", df.duplicated().sum())

    print("\nFirst five records:")
    print(df.head().to_string())

    mileage_columns = [
        col for col in df.columns
        if any(word in col.lower() for word in [
            "mileage", "kmpl", "km/l", "fuel_efficiency",
            "fuel economy", "consumption"
        ])
    ]

    print("\nPossible fuel-efficiency columns:")
    print(mileage_columns if mileage_columns else "None found")

    summary.append({
        "Dataset": os.path.basename(file),
        "Rows": len(df),
        "Columns": len(df.columns),
        "Duplicates": int(df.duplicated().sum()),
        "Missing Cells": int(df.isnull().sum().sum()),
        "Possible Mileage Columns": ", ".join(mileage_columns)
    })


summary_df = pd.DataFrame(summary)

summary_path = os.path.join(
    OUTPUT_DIR,
    "indian_dataset_audit_summary.csv"
)

summary_df.to_csv(summary_path, index=False)

print("\n\nFINAL AUDIT SUMMARY")
print("=" * 90)
print(summary_df.to_string(index=False))

print("\nSaved:", summary_path)

