
from pathlib import Path
from collections import Counter

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

RAW_FILES = [
    ROOT / "dataset/global/canada/canada_1995_2014.csv",
    ROOT / "dataset/global/canada/canada_2015_2024.csv",
    ROOT / "dataset/global/canada/canada_2025.csv",
    ROOT / "dataset/global/canada/canada_2026.csv",
]

CLEANED_FILE = (
    ROOT / "dataset/global/processed"
    / "canada_conventional_cleaned.csv"
)

OUTPUT_DIR = (
    ROOT / "outputs/global/dataset_audit"
    / "canada_exclusion_investigation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_csv(path):

    try:
        return pd.read_csv(
            path,
            encoding="utf-8",
            low_memory=False
        )
    except UnicodeDecodeError:
        return pd.read_csv(
            path,
            encoding="cp1252",
            low_memory=False
        )


def find_column(df, candidates):

    for candidate in candidates:
        if candidate in df.columns:
            return candidate

    return None


def prepare_keys(df, dataset_name):

    aliases = {
        "year": ["Model year", "model_year"],
        "make": ["Make", "make"],
        "model": ["Model", "model"],
        "engine": ["Engine size (L)", "engine_size_l"],
        "transmission": ["Transmission", "transmission"],
        "combined": [
            "Combined (L/100 km)",
            "combined_l_per_100km",
            "Combined (mpg)",
            "combined_mpg_us",
        ],
    }

    selected = {}

    for canonical, candidates in aliases.items():

        column = find_column(df, candidates)

        if column is None:
            raise ValueError(
                f"{dataset_name}: Could not find {canonical}. "
                f"Available columns: {df.columns.tolist()}"
            )

        selected[canonical] = column

    result = pd.DataFrame(index=df.index)

    for canonical, column in selected.items():

        values = df[column]

        if canonical in ["year"]:
            result[canonical] = (
                pd.to_numeric(values, errors="coerce")
                .round(0)
            )

        elif canonical in ["engine"]:
            result[canonical] = (
                pd.to_numeric(values, errors="coerce")
                .round(3)
            )

        elif canonical == "combined":

            numeric = pd.to_numeric(
                values,
                errors="coerce"
            )

            # Convert MPG to L/100 km if necessary.
            if column in ["Combined (mpg)", "combined_mpg_us"]:
                numeric = 235.215 / numeric

            result[canonical] = numeric.round(3)

        else:
            result[canonical] = (
                values.astype("string")
                .str.strip()
                .str.upper()
            )

    return result


def main():

    print("=" * 75)
    print("CANADIAN RECORD EXCLUSION INVESTIGATION")
    print("=" * 75)

    raw_frames = []

    for path in RAW_FILES:

        if not path.exists():
            raise FileNotFoundError(path)

        df = load_csv(path)

        df["source_file"] = path.name

        raw_frames.append(df)

    raw = pd.concat(
        raw_frames,
        ignore_index=True
    )

    cleaned = load_csv(CLEANED_FILE)

    print("\nRaw records:", len(raw))
    print("Cleaned records:", len(cleaned))

    # Preserve original raw data for reporting.
    raw_keys = prepare_keys(raw, "Raw Canada")
    clean_keys = prepare_keys(cleaned, "Cleaned Canada")

    key_columns = [
        "year",
        "make",
        "model",
        "engine",
        "transmission",
        "combined",
    ]

    # Compare record multiplicities, not just unique keys.
    raw_counts = (
        raw_keys.groupby(key_columns, dropna=False)
        .size()
        .rename("raw_count")
        .reset_index()
    )

    clean_counts = (
        clean_keys.groupby(key_columns, dropna=False)
        .size()
        .rename("cleaned_count")
        .reset_index()
    )

    comparison = raw_counts.merge(
        clean_counts,
        on=key_columns,
        how="left"
    )

    comparison["cleaned_count"] = (
        comparison["cleaned_count"]
        .fillna(0)
        .astype(int)
    )

    comparison["unmatched_count"] = (
        comparison["raw_count"]
        - comparison["cleaned_count"]
    ).clip(lower=0)

    unmatched_keys = comparison[
        comparison["unmatched_count"] > 0
    ].copy()

    print("\nMatched key groups:", len(comparison) - len(unmatched_keys))
    print("Unmatched key groups:", len(unmatched_keys))
    print(
        "Unmatched raw record count:",
        unmatched_keys["unmatched_count"].sum()
    )

    # -------------------------------------------------
    # Attach unmatched counts to original raw records.
    # -------------------------------------------------

    raw_with_keys = raw.copy()

    for column in key_columns:
        raw_with_keys[column] = raw_keys[column]

    unmatched = raw_with_keys.merge(
        unmatched_keys[
            key_columns + ["unmatched_count"]
        ],
        on=key_columns,
        how="inner"
    )

    # Keep only the required number of excess rows
    # for each key group.
    unmatched["_occurrence"] = (
        unmatched.groupby(
            key_columns,
            dropna=False
        ).cumcount()
    )

    unmatched = unmatched[
        unmatched["_occurrence"]
        < unmatched["unmatched_count"]
    ].copy()

    print("\nUnmatched source records:", len(unmatched))

    unmatched.to_csv(
        OUTPUT_DIR / "unmatched_canada_raw_records.csv",
        index=False
    )

    # -------------------------------------------------
    # Year summary
    # -------------------------------------------------

    year_summary = (
        unmatched.groupby("Model year")
        .size()
        .reset_index(name="unmatched_records")
    )

    print("\nUNMATCHED RECORDS BY YEAR")
    print(year_summary.to_string(index=False))

    year_summary.to_csv(
        OUTPUT_DIR / "unmatched_by_year.csv",
        index=False
    )

    # -------------------------------------------------
    # Fuel code summary
    # -------------------------------------------------

    fuel_summary = (
        unmatched.groupby("Fuel type")
        .size()
        .reset_index(name="unmatched_records")
    )

    print("\nUNMATCHED RECORDS BY FUEL CODE")
    print(fuel_summary.to_string(index=False))

    fuel_summary.to_csv(
        OUTPUT_DIR / "unmatched_by_fuel_code.csv",
        index=False
    )

    # -------------------------------------------------
    # Year and fuel code summary
    # -------------------------------------------------

    year_fuel = pd.crosstab(
        unmatched["Model year"],
        unmatched["Fuel type"]
    )

    print("\nUNMATCHED RECORDS BY YEAR AND FUEL")
    print(year_fuel.to_string())

    year_fuel.to_csv(
        OUTPUT_DIR / "unmatched_year_fuel.csv"
    )

    # -------------------------------------------------
    # Missing key information
    # -------------------------------------------------

    missing_summary = pd.DataFrame({
        "column": key_columns,
        "raw_missing": [
            raw_keys[col].isna().sum()
            for col in key_columns
        ],
        "cleaned_missing": [
            clean_keys[col].isna().sum()
            for col in key_columns
        ]
    })

    print("\nMISSING MATCHING KEY INFORMATION")
    print(missing_summary.to_string(index=False))

    missing_summary.to_csv(
        OUTPUT_DIR / "matching_key_missing_values.csv",
        index=False
    )

    print("\n" + "=" * 75)
    print("CANADIAN EXCLUSION INVESTIGATION COMPLETED")
    print("=" * 75)

    print("\nReports saved in:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
