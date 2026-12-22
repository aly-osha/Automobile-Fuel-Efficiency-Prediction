
from pathlib import Path
import pandas as pd


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

DATASET_DIR = BASE_DIR / "dataset" / "global" / "canada"

OUTPUT_DIR = BASE_DIR / "dataset" / "global" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

    # Select conventional petrol and diesel vehicles
    df = df[df["Fuel type"].isin(["X", "Z", "D"])].copy()

    # Exclude model names explicitly identifying hybrids
    hybrid_pattern = r"hybrid|plug.?in|phev"

    hybrid_mask = df["Model"].str.contains(
        hybrid_pattern,
        case=False,
        na=False,
        regex=True
    )

    hybrid_count = hybrid_mask.sum()

    df = df[~hybrid_mask].copy()

    # Convert numerical columns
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

    # Remove records with missing essential values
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

    df = df.dropna(subset=required_columns).copy()

    # Remove invalid fuel consumption values
    df = df[df["Combined (L/100 km)"] > 0].copy()

    # Remove duplicate records
    duplicate_count = df.duplicated().sum()

    df = df.drop_duplicates().copy()

    # Convert Canadian fuel codes into readable labels
    fuel_mapping = {
        "X": "Regular Gasoline",
        "Z": "Premium Gasoline",
        "D": "Diesel"
    }

    df["Fuel type"] = df["Fuel type"].map(fuel_mapping)

    # Convert L/100 km into US MPG
    df["combined_mpg_us"] = (
        235.215 / df["Combined (L/100 km)"]
    )

    # Select final columns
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

    df = df[selected_columns].reset_index(drop=True)

    # --------------------------------------------------
    # PREPROCESSING SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("GLOBAL DATASET PREPROCESSING SUMMARY")
    print("=" * 60)

    print(f"Initial records: {initial_rows}")
    print(f"Hybrid records excluded: {hybrid_count}")
    print(f"Duplicates found and removed: {duplicate_count}")
    print(f"Final records: {len(df)}")
    print(f"Final columns: {len(df.columns)}")

    print("\nFuel type distribution:")
    print(df["Fuel type"].value_counts().to_string())

    print("\nModel year range:")
    print(
        f"{int(df['Model year'].min())} - "
        f"{int(df['Model year'].max())}"
    )

    print("\nMissing values:")
    print(df.isnull().sum().to_string())

    print("\nUS MPG statistics:")
    print(df["combined_mpg_us"].describe().round(2).to_string())

    return df


# --------------------------------------------------
# 4. SAVE PROCESSED DATASET
# --------------------------------------------------

def main():

    print("=" * 60)
    print("GLOBAL AUTOMOBILE DATA PREPROCESSING")
    print("=" * 60)

    raw_data = load_all_datasets()

    print(f"\nCombined raw records: {len(raw_data)}")

    cleaned_data = preprocess_data(raw_data)

    output_path = (
        OUTPUT_DIR / "canada_conventional_cleaned.csv"
    )

    cleaned_data.to_csv(output_path, index=False)

    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETED")
    print("=" * 60)

    print(f"\nSaved dataset: {output_path}")
    print(f"Total records: {len(cleaned_data)}")


if __name__ == "__main__":
    main()
