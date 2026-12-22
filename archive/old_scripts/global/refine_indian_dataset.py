
from pathlib import Path

import pandas as pd


# ============================================================
# PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    ROOT_DIR
    / "dataset"
    / "india"
    / "processed"
    / "indian_conventional_cleaned.csv"
)

OUTPUT_DIR = (
    ROOT_DIR
    / "dataset"
    / "india"
    / "processed"
)

OUTPUT_PATH = OUTPUT_DIR / "indian_refined_cleaned.csv"

REPORT_DIR = (
    ROOT_DIR
    / "outputs"
    / "global"
    / "india"
    / "data_quality"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading Indian dataset...")

df = pd.read_csv(INPUT_PATH)

original_count = len(df)

print(f"Original records: {original_count}")


# ============================================================
# STEP 1: REMOVE EXACT DUPLICATES
# ============================================================

print("\nSTEP 1: Removing exact duplicate rows")

duplicate_count = int(df.duplicated().sum())

df = df.drop_duplicates().copy()

print(f"Duplicate rows removed: {duplicate_count}")
print(f"Remaining records: {len(df)}")


# ============================================================
# STEP 2: REMOVE HYBRID-LABELLED VEHICLES
# ============================================================

print("\nSTEP 2: Identifying hybrid-labelled vehicles")
hybrid_pattern = (
    r"\b(?:hybrid|hev|phev)\b"
    r"|\bplug[\s-]?in\b"
    r"|\bself[\s-]?charging\b"
)

hybrid_mask = df["Model"].astype(str).str.contains(
    hybrid_pattern,
    case=False,
    regex=True,
    na=False,
)

hybrid_count = int(hybrid_mask.sum())

hybrid_records = df[hybrid_mask].copy()

hybrid_records.to_csv(
    REPORT_DIR / "excluded_hybrid_records.csv",
    index=False,
)

df = df.loc[~hybrid_mask].copy()

print(f"Hybrid-labelled records removed: {hybrid_count}")
print(f"Remaining records: {len(df)}")


# ============================================================
# STEP 3: KEEP PETROL AND DIESEL
# ============================================================

print("\nSTEP 3: Filtering fuel types")

fuel_mask = df["Fuel type"].isin(["Petrol", "Diesel"])

invalid_fuel_count = int((~fuel_mask).sum())

df = df.loc[fuel_mask].copy()

print(f"Other fuel records removed: {invalid_fuel_count}")


# ============================================================
# STEP 4: VALIDATE MILEAGE
# ============================================================

print("\nSTEP 4: Validating mileage")

df["Mileage (km/L)"] = pd.to_numeric(
    df["Mileage (km/L)"],
    errors="coerce",
)

invalid_mileage_mask = (
    df["Mileage (km/L)"].isna()
    | (df["Mileage (km/L)"] <= 0)
)

invalid_mileage_count = int(invalid_mileage_mask.sum())

df = df.loc[~invalid_mileage_mask].copy()

print(f"Invalid mileage records removed: {invalid_mileage_count}")


# ============================================================
# STEP 5: FINAL VALIDATION
# ============================================================

print("\nSTEP 5: Final validation")

df = df.reset_index(drop=True)

print(f"Final records: {len(df)}")
print(f"Remaining exact duplicates: {df.duplicated().sum()}")
print(f"Remaining missing values: {df.isnull().sum().sum()}")

print("\nFuel distribution:")
print(df["Fuel type"].value_counts().to_string())

print("\nTransmission distribution:")
print(df["Transmission"].value_counts().to_string())

print("\nMileage statistics:")
print(df["Mileage (km/L)"].describe().round(3).to_string())


# ============================================================
# SAVE REFINED DATASET
# ============================================================

df.to_csv(OUTPUT_PATH, index=False)


# ============================================================
# CLEANING REPORT
# ============================================================

report = pd.DataFrame(
    [
        {
            "Stage": "Original dataset",
            "Records": original_count,
        },
        {
            "Stage": "Exact duplicates removed",
            "Records": duplicate_count,
        },
        {
            "Stage": "Hybrid-labelled records removed",
            "Records": hybrid_count,
        },
        {
            "Stage": "Other fuel records removed",
            "Records": invalid_fuel_count,
        },
        {
            "Stage": "Invalid mileage records removed",
            "Records": invalid_mileage_count,
        },
        {
            "Stage": "Final refined dataset",
            "Records": len(df),
        },
    ]
)

report.to_csv(
    REPORT_DIR / "indian_refinement_report.csv",
    index=False,
)

print("\n" + "=" * 65)
print("INDIAN DATASET REFINEMENT COMPLETED")
print("=" * 65)

print(f"\nDataset saved: {OUTPUT_PATH}")

print("\nCleaning report:")
print(report.to_string(index=False))
