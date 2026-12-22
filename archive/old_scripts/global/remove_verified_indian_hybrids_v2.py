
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
    "outputs/global/india/hybrid_investigation_v2"
)

OUTPUT_PATH = os.path.join(
    OUTPUT_DIR,
    "indian_conventional_final.csv"
)

EXCLUDED_PATH = os.path.join(
    REPORT_DIR,
    "verified_hybrids_excluded_v2.csv"
)

SUMMARY_PATH = os.path.join(
    REPORT_DIR,
    "verified_hybrid_exclusion_summary_v2.csv"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# ============================================================
# 2. LOAD ORIGINAL REFINED DATASET
# ============================================================

print("\nLoading original refined Indian dataset...")

df = pd.read_csv(INPUT_PATH)

original_count = len(df)

print(f"Original records: {original_count}")

# ============================================================
# 3. IDENTIFY VERIFIED HYBRIDS
# ============================================================

print("\nIdentifying verified hybrid vehicles...")

model_names = df["Model"].fillna("").astype(str)
makes = df["Make"].fillna("").astype(str)

# Lexus ES 300h, 2019
lexus_mask = (
    makes.str.strip().str.lower().eq("lexus")
    &
    model_names.str.contains(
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

# Volvo XC90 T8, 2017
volvo_mask = (
    makes.str.strip().str.lower().eq("volvo")
    &
    model_names.str.contains(
        r"\bXC90\b.*\bT8\b",
        case=False,
        regex=True,
        na=False
    )
    &
    pd.to_numeric(
        df["Model year"],
        errors="coerce"
    ).eq(2017)
)

# Combine both verified hybrid rules.
hybrid_mask = lexus_mask | volvo_mask

excluded_df = df[hybrid_mask].copy()
cleaned_df = df[~hybrid_mask].copy()

# ============================================================
# 4. VALIDATE EXCLUSIONS
# ============================================================

print("\n" + "=" * 70)
print("VERIFIED HYBRID EXCLUSION")
print("=" * 70)

print(f"Original records: {original_count}")
print(f"Excluded records: {len(excluded_df)}")
print(f"Remaining records: {len(cleaned_df)}")

print("\nExcluded vehicles:")

if excluded_df.empty:
    raise ValueError(
        "No verified hybrid vehicles found. "
        "Check the exclusion rules."
    )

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

# Confirm both expected vehicles were found exactly once.
if int(lexus_mask.sum()) != 1:
    raise ValueError(
        f"Expected 1 Lexus ES 300h record, "
        f"found {int(lexus_mask.sum())}."
    )

if int(volvo_mask.sum()) != 1:
    raise ValueError(
        f"Expected 1 Volvo XC90 T8 record, "
        f"found {int(volvo_mask.sum())}."
    )

if len(excluded_df) != 2:
    raise ValueError(
        "Unexpected number of excluded records."
    )

if len(cleaned_df) + len(excluded_df) != original_count:
    raise ValueError(
        "Record count validation failed."
    )

# ============================================================
# 5. CLEANED DATASET VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("CLEANED DATASET VALIDATION")
print("=" * 70)

print(f"Remaining records: {len(cleaned_df)}")
print(f"Columns: {len(cleaned_df.columns)}")

missing_values = cleaned_df.isnull().sum()

print("\nMissing values:")
print(missing_values)

duplicate_count = cleaned_df.duplicated().sum()

print(f"\nExact duplicate rows: {duplicate_count}")

if missing_values.sum() != 0:
    raise ValueError(
        "Missing values detected in final dataset."
    )

if duplicate_count != 0:
    raise ValueError(
        "Duplicate rows detected in final dataset."
    )

print("\nFuel distribution:")
print(cleaned_df["Fuel type"].value_counts())

print("\nTransmission distribution:")
print(cleaned_df["Transmission"].value_counts())

print("\nMileage statistics:")
print(cleaned_df["Mileage (km/L)"].describe())

# ============================================================
# 6. CHECK EXCLUDED VEHICLES ARE ABSENT
# ============================================================

remaining_lexus = (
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

remaining_volvo = (
    cleaned_df["Make"].astype(str).str.strip().str.lower().eq("volvo")
    &
    cleaned_df["Model"].astype(str).str.contains(
        r"\bXC90\b.*\bT8\b",
        case=False,
        regex=True,
        na=False
    )
    &
    pd.to_numeric(
        cleaned_df["Model year"],
        errors="coerce"
    ).eq(2017)
)

if remaining_lexus.any() or remaining_volvo.any():
    raise ValueError(
        "A verified hybrid remains in the cleaned dataset."
    )

# ============================================================
# 7. SAVE FINAL DATASET AND EXCLUSION REPORT
# ============================================================

cleaned_df.to_csv(
    OUTPUT_PATH,
    index=False
)

excluded_df.to_csv(
    EXCLUDED_PATH,
    index=False
)

# ============================================================
# 8. SAVE SUMMARY
# ============================================================

summary = pd.DataFrame([
    {
        "Metric": "Original refined records",
        "Value": original_count
    },
    {
        "Metric": "Lexus ES 300h records excluded",
        "Value": int(lexus_mask.sum())
    },
    {
        "Metric": "Volvo XC90 T8 records excluded",
        "Value": int(volvo_mask.sum())
    },
    {
        "Metric": "Total verified hybrids excluded",
        "Value": len(excluded_df)
    },
    {
        "Metric": "Final conventional records",
        "Value": len(cleaned_df)
    },
    {
        "Metric": "Missing values",
        "Value": int(cleaned_df.isnull().sum().sum())
    },
    {
        "Metric": "Exact duplicate rows",
        "Value": int(cleaned_df.duplicated().sum())
    }
])

summary.to_csv(
    SUMMARY_PATH,
    index=False
)

print("\n" + "=" * 70)
print("FINAL INDIAN DATASET CREATED")
print("=" * 70)

print(summary.to_string(index=False))

print("\nFinal dataset:")
print(OUTPUT_PATH)

print("\nExcluded vehicles report:")
print(EXCLUDED_PATH)

print("\nSummary report:")
print(SUMMARY_PATH)

print("\nOriginal refined dataset preserved.")
print("Both verified hybrids excluded.")
print("All validation checks passed.")
