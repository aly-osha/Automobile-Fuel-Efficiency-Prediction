
from pathlib import Path
import pandas as pd


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

DATASET_DIR = BASE_DIR / "dataset" / "global" / "canada"

OUTPUT_DIR = BASE_DIR / "dataset" / "global" / "processed"

AUDIT_DIR = (
    BASE_DIR
    / "outputs"
    / "global"
    / "dataset_audit"
    / "canada_exclusion_investigation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

FILES = [
    "canada_1995_2014.csv",
    "canada_2015_2024.csv",
    "canada_2025.csv",
    "canada_2026.csv",
]


# --------------------------------------------------
# 2. LOAD DATASETS
# --------------------------------------------------

def load_csv(path):

    for encoding in ["utf-8-sig", "cp1252", "latin1"]:

        try:
            return pd.read_csv(path, encoding=encoding)

        except UnicodeDecodeError:
            continue

    raise ValueError(f"Unable to read {path.name}")


def load_all_datasets():

    frames = []

    for filename in FILES:

        file_path = DATASET_DIR / filename

        if not file_path.exists():
            raise FileNotFoundError(file_path)

        print(f"Loading: {filename}")

        df = load_csv(file_path)

        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)

    return combined


# --------------------------------------------------
# 3. DATA PREPROCESSING
# --------------------------------------------------

def preprocess_data(df):

    print("\nStarting preprocessing...")

    initial_rows = len(df)

    # Remove leading/trailing whitespace from text columns
    for column in df.columns:

        if pd.api.types.is_string_dtype(df[column].dtype):

            df[column] = df[column].str.strip()

    # --------------------------------------------------
    # FILTER 1: CONVENTIONAL FUEL CATEGORIES
    # --------------------------------------------------

    df = df[
        df["Fuel type"].isin(["X", "Z", "D"])
    ].copy()

    after_fuel_filter = len(df)

    # --------------------------------------------------
    # FILTER 2: HYBRID NAME EXCLUSION
    # --------------------------------------------------

    hybrid_pattern = r"hybrid|plug.?in|phev"

    hybrid_mask = df["Model"].str.contains(
        hybrid_pattern,
        case=False,
        na=False,
        regex=True
    )

    hybrid_count = int(hybrid_mask.sum())

    # Save excluded hybrid-name candidates for auditing
    hybrid_records = df[hybrid_mask].copy()

    hybrid_audit_path = (
        AUDIT_DIR / "canada_hybrid_name_exclusions.csv"
    )

    hybrid_records.to_csv(
        hybrid_audit_path,
        index=False
    )

    print(
        "\nHybrid-name candidates saved:",
        hybrid_count
    )

    print(f"Audit file: {hybrid_audit_path}")

    # Exclude hybrid-name candidates from conventional dataset
    df = df[~hybrid_mask].copy()

    after_hybrid_filter = len(df)

    # --------------------------------------------------
    # FILTER 3: NUMERICAL CONVERSION
    # --------------------------------------------------

    numeric_columns = [
        "Model year",
        "Engine size (L)",
        "Cylinders",
        "City (L/100 km)",
        "Highway (L/100 km)",
        "Combined (L/100 km)",
    ]

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # --------------------------------------------------
    # FILTER 4: MISSING ESSENTIAL VALUES
    # --------------------------------------------------

    required_columns = [
        "Model year",
        "Make",
        "Model",
        "Vehicle class",
        "Engine size (L)",
        "Cylinders",
        "Transmission",
        "Fuel type",
        "Combined (L/100 km)",
    ]

    before_missing_filter = len(df)

    df = df.dropna(
        subset=required_columns
    ).copy()

    missing_removed = (
        before_missing_filter - len(df)
    )

    # --------------------------------------------------
    # FILTER 5: INVALID FUEL CONSUMPTION
    # --------------------------------------------------

    before_consumption_filter = len(df)

    df = df[
        df["Combined (L/100 km)"] > 0
    ].copy()

    invalid_consumption_removed = (
        before_consumption_filter - len(df)
    )

    # --------------------------------------------------
    # FILTER 6: DUPLICATE REMOVAL
    # --------------------------------------------------

    duplicate_count = int(
        df.duplicated().sum()
    )

    df = df.drop_duplicates().copy()

    # --------------------------------------------------
    # 4. FUEL CATEGORY MAPPING
    # --------------------------------------------------

    fuel_mapping = {
        "X": "Regular Gasoline",
        "Z": "Premium Gasoline",
        "D": "Diesel"
    }

    df["Fuel type"] = df["Fuel type"].map(
        fuel_mapping
    )

    # --------------------------------------------------
    # 5. TARGET CONVERSION
    # --------------------------------------------------

    # Convert Canadian L/100 km into US MPG
    df["combined_mpg_us"] = (
        235.215 / df["Combined (L/100 km)"]
    )

    # --------------------------------------------------
    # 6. FINAL COLUMN SELECTION
    # --------------------------------------------------

    selected_columns = [
        "Model year",
        "Make",
        "Model",
        "Vehicle class",
        "Engine size (L)",
        "Cylinders",
        "Transmission",
        "Fuel type",
        "City (L/100 km)",
        "Highway (L/100 km)",
        "Combined (L/100 km)",
        "combined_mpg_us",
    ]

    df = df[
        selected_columns
    ].reset_index(drop=True)

    # --------------------------------------------------
    # 7. PREPROCESSING SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("CANADIAN DATASET PREPROCESSING SUMMARY")
    print("=" * 65)

    print(f"Initial records: {initial_rows:,}")

    print(
        f"After conventional fuel filter: "
        f"{after_fuel_filter:,}"
    )

    print(
        f"Records excluded by fuel filter: "
        f"{initial_rows - after_fuel_filter:,}"
    )

    print(
        f"Hybrid-name candidates excluded: "
        f"{hybrid_count:,}"
    )

    print(
        f"Records removed for missing essential values: "
        f"{missing_removed:,}"
    )

    print(
        f"Records removed for invalid consumption: "
        f"{invalid_consumption_removed:,}"
    )

    print(
        f"Duplicates found and removed: "
        f"{duplicate_count:,}"
    )

    print(f"Final records: {len(df):,}")
    print(f"Final columns: {len(df.columns)}")

    print("\nFuel type distribution:")

    print(
        df["Fuel type"]
        .value_counts()
        .to_string()
    )

    print("\nModel year range:")

    print(
        f"{int(df['Model year'].min())} - "
        f"{int(df['Model year'].max())}"
    )

    print("\nMissing values:")

    print(
        df.isnull()
        .sum()
        .to_string()
    )

    print("\nUS MPG statistics:")

    print(
        df["combined_mpg_us"]
        .describe()
        .round(2)
        .to_string()
    )

    return df


# --------------------------------------------------
# 8. SAVE PROCESSED DATASET
# --------------------------------------------------

def main():

    print("=" * 65)
    print("GLOBAL AUTOMOBILE DATA PREPROCESSING")
    print("=" * 65)

    raw_data = load_all_datasets()

    print(
        f"\nCombined raw records: {len(raw_data):,}"
    )

    cleaned_data = preprocess_data(
        raw_data
    )

    output_path = (
        OUTPUT_DIR
        / "canada_conventional_cleaned.csv"
    )

    cleaned_data.to_csv(
        output_path,
        index=False
    )

    print("\n" + "=" * 65)
    print("PREPROCESSING COMPLETED")
    print("=" * 65)

    print(f"\nSaved dataset: {output_path}")
    print(f"Total records: {len(cleaned_data):,}")


if __name__ == "__main__":
    main()
