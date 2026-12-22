
import os
import pandas as pd

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

ORIGINAL_PATH = os.path.join(
    ROOT,
    "dataset/global/epa_2024.csv"
)

PROCESSED_PATH = os.path.join(
    ROOT,
    "dataset/usa/processed/usa_conventional_cleaned.csv"
)

OUTPUT_DIR = os.path.join(
    ROOT,
    "outputs/global/dataset_audit/usa"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():

    original = pd.read_csv(
        ORIGINAL_PATH,
        low_memory=False
    )

    processed = pd.read_csv(PROCESSED_PATH)

    # Apply the same filtering as preprocessing
    filtered = original[
        (original["HYBRID_YN"] == "N") &
        (original["DRIVE_SOURCE_DESC"] == "Combustion Engine") &
        (original["FE_UNIT"] == "MPG")
    ].copy()

    # Identify duplicate groups in the processed dataset
    duplicate_mask = processed.duplicated(
        keep=False
    )

    duplicate_processed = processed[duplicate_mask]

    # Identify one repeated vehicle configuration
    sample = duplicate_processed[
        (duplicate_processed["make"] == "GMC") &
        (duplicate_processed["model"] == "SIERRA 4WD") &
        (duplicate_processed["engine_size_l"] == 5.3)
    ]

    print("=" * 70)
    print("ORIGINAL EPA DUPLICATE SOURCE INVESTIGATION")
    print("=" * 70)

    print(f"\nSample duplicate records: {len(sample)}")

    if sample.empty:
        print("Sample configuration not found.")
        return

    # Find matching original rows using all retained columns
    original_match = filtered[
        (filtered["MFR_DIVISION_SHORT_NM"] == "GMC") &
        (filtered["CARLINE_NAME"] == "SIERRA 4WD") &
        (pd.to_numeric(filtered["ENG_DISPL"], errors="coerce") == 5.3) &
        (pd.to_numeric(filtered["ENG_RATED_HP"], errors="coerce") == 355) &
        (pd.to_numeric(filtered["NUM_CYLINDRS_ROTORS"], errors="coerce") == 8)
    ].copy()

    print(f"\nMatching original EPA records: {len(original_match)}")

    print("\nOriginal columns that vary in this group:")

    varying_columns = [
        column
        for column in original_match.columns
        if original_match[column].nunique(dropna=False) > 1
    ]

    print(varying_columns)

    print("\nOriginal records with varying columns:")

    if varying_columns:
        print(
            original_match[varying_columns]
            .to_string(index=False)
        )

    output_path = os.path.join(
        OUTPUT_DIR,
        "usa_original_duplicate_investigation.csv"
    )

    original_match.to_csv(
        output_path,
        index=False
    )

    print(f"\nFull investigation saved to:\n{output_path}")


if __name__ == "__main__":
    main()
