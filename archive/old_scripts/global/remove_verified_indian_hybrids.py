
import os
import pandas as pd

# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

INPUT_PATH = os.path.join(
    ROOT,
    "dataset/india/processed/indian_refined_cleaned.csv"
)

OUTPUT_DIR = os.path.join(
    ROOT,
    "dataset/india/processed"
)

REPORT_DIR = os.path.join(
    ROOT,
    "outputs/global/india/hybrid_investigation"
)

OUTPUT_PATH = os.path.join(
    OUTPUT_DIR,
    "indian_conventional_verified.csv"
)

EXCLUDED_PATH = os.path.join(
    REPORT_DIR,
    "verified_hybrid_excluded.csv"
)

SUMMARY_PATH = os.path.join(
    REPORT_DIR,
    "verified_hybrid_exclusion_summary.csv"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\nLoading Indian refined dataset...")

df = pd.read_csv(INPUT_PATH)

original_count = len(df)

print(f"Original records: {original_count}")

# ============================================================
# 3. DEFINE VERIFIED HYBRID EXCLUSION RULES
# ============================================================

# Explicitly verified vehicle variant.
#
# Do not use a broad pattern such as "300h" across
# every manufacturer without checking the actual variant.

hybrid_mask = (
    df["Make"].astype(str).str.strip().str.lower().eq("lexus")
    &
    df["Model"].astype(str).str.contains(
        r"\bES\s*300h\b",
        case=False,
        regex=True,
        na=False
    )
    &
    pd.to_numeric(
        df["Model year"],
        errors="coerce"
    ).eq(2019)
)

excluded_df = df[hybrid_mask].copy()

cleaned_df = df[~hybrid_mask].copy()

# ============================================================
# 4. VALIDATE EXCLUSION
# ============================================================

print("\n" + "=" * 70)
print("HYBRID EXCLUSION VALIDATION")
print("=" * 70)

print(f"Original records: {original_count}")
print(f"Excluded records: {len(excluded_df)}")
print(f"Remaining records: {len(cleaned_df)}")

if len(excluded_df) == 0:

    raise ValueError(
        "No Lexus ES 300h 2019 record found. "
        "Check the source dataset before proceeding."
    )

if len(excluded_df) > 1:

    raise ValueError(
        "More than one record matched the exclusion rule. "
        "Review the records before proceeding."
    )

if len(cleaned_df) + len(excluded_df) != original_count:

    raise ValueError(
        "Record count validation failed."
    )

# ============================================================
# 5. DISPLAY EXCLUDED VEHICLES
# ============================================================

print("\nExcluded hybrid vehicle:")

print(
    excluded_df[
        [
            "Model",
            "Make",
            "Model year",
            "Fuel type",
            "Engine size (CC)",
            "Max power (BHP)",
            "Mileage (km/L)"
        ]
    ].to_string(index=False)
)

# ============================================================
# 6. CHECK DATA QUALITY
# ============================================================

print("\n" + "=" * 70)
print("CLEANED DATASET VALIDATION")
print("=" * 70)

print(f"Records: {len(cleaned_df)}")
print(f"Columns: {len(cleaned_df.columns)}")

print("\nMissing values:")

print(cleaned_df.isnull().sum())

print(
    "\nExact duplicate rows:",
    cleaned_df.duplicated().sum()
)

print("\nFuel distribution:")

print(cleaned_df["Fuel type"].value_counts())

print("\nTransmission distribution:")

print(cleaned_df["Transmission"].value_counts())

print("\nMileage statistics:")

print(
    cleaned_df["Mileage (km/L)"].describe()
)

# ============================================================
# 7. SAVE CLEANED DATASET
# ============================================================

cleaned_df.to_csv(
    OUTPUT_PATH,
    index=False
)

excluded_df.to_csv(
    EXCLUDED_PATH,
    index=False
)

print("\nSaved cleaned dataset:")
print(OUTPUT_PATH)

print("\nSaved excluded vehicle report:")
print(EXCLUDED_PATH)

# ============================================================
# 8. GENERATE SUMMARY REPORT
# ============================================================

summary = pd.DataFrame([
    {
        "Metric": "Original records",
        "Value": original_count
    },
    {
        "Metric": "Verified hybrid records excluded",
        "Value": len(excluded_df)
    },
    {
        "Metric": "Remaining conventional records",
        "Value": len(cleaned_df)
    },
    {
        "Metric": "Remaining exact duplicates",
        "Value": cleaned_df.duplicated().sum()
    },
    {
        "Metric": "Remaining missing values",
        "Value": cleaned_df.isnull().sum().sum()
    }
])

summary.to_csv(
    SUMMARY_PATH,
    index=False
)

print("\nSummary report:")
print(summary.to_string(index=False))

# ============================================================
# 9. FINAL VALIDATION
# ============================================================

# Ensure the excluded vehicle is not present in the output.

remaining_hybrid = (
    cleaned_df["Make"].astype(str).str.strip().str.lower().eq("lexus")
    &
    cleaned_df["Model"].astype(str).str.contains(
        r"\bES\s*300h\b",
        case=False,
        regex=True,
        na=False
    )
    &
    pd.to_numeric(
        cleaned_df["Model year"],
        errors="coerce"
    ).eq(2019)
)

if remaining_hybrid.any():

    raise ValueError(
        "Hybrid exclusion validation failed."
    )

print("\n" + "=" * 70)
print("VERIFIED HYBRID EXCLUSION COMPLETED")
print("=" * 70)

print("Original dataset preserved.")
print("Verified hybrid record excluded.")
print("Cleaned dataset saved successfully.")
print("All validation checks passed.")
