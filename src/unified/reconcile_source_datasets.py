
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

CANADA_FILES = [
    ROOT / "dataset/global/canada/canada_1995_2014.csv",
    ROOT / "dataset/global/canada/canada_2015_2024.csv",
    ROOT / "dataset/global/canada/canada_2025.csv",
    ROOT / "dataset/global/canada/canada_2026.csv",
]

CANADA_CLEANED = (
    ROOT
    / "dataset/global/processed"
    / "canada_conventional_cleaned.csv"
)

USA_RAW = ROOT / "dataset/global/epa_2024.csv"

USA_CLEANED = (
    ROOT
    / "dataset/usa/processed"
    / "usa_conventional_cleaned.csv"
)

OUTPUT_DIR = (
    ROOT
    / "outputs/global/dataset_audit"
    / "source_reconciliation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_csv(path):

    try:
        return pd.read_csv(
            path,
            low_memory=False,
            encoding="utf-8"
        )

    except UnicodeDecodeError:
        return pd.read_csv(
            path,
            low_memory=False,
            encoding="cp1252"
        )


def save_report(df, filename):

    path = OUTPUT_DIR / filename

    df.to_csv(path, index=False)

    print("Saved:", path.name)


def inspect_canada():

    print("\n" + "=" * 75)
    print("CANADA SOURCE RECONCILIATION")
    print("=" * 75)

    frames = []

    for path in CANADA_FILES:

        if not path.exists():
            print("Missing source:", path)
            continue

        df = load_csv(path)

        df["source_file"] = path.name

        frames.append(df)

        print(
            f"{path.name}: {len(df):,} records"
        )

    if not frames:
        print("No Canadian source files found.")
        return

    raw = pd.concat(
        frames,
        ignore_index=True
    )

    cleaned = load_csv(CANADA_CLEANED)

    print("\nRAW CANADA RECORDS:", len(raw))
    print("CLEANED CANADA RECORDS:", len(cleaned))
    print(
        "Record difference:",
        len(raw) - len(cleaned)
    )

    # -------------------------------------------------
    # 1. Raw fuel distribution
    # -------------------------------------------------

    print("\n1. RAW FUEL CODE DISTRIBUTION")

    raw_fuel = (
        raw["Fuel type"]
        .value_counts(dropna=False)
        .rename_axis("fuel_code")
        .reset_index(name="records")
    )

    print(raw_fuel.to_string(index=False))

    save_report(
        raw_fuel,
        "canada_raw_fuel_distribution.csv"
    )

    # -------------------------------------------------
    # 2. Cleaned fuel distribution
    # -------------------------------------------------

    print("\n2. CLEANED FUEL DISTRIBUTION")

    if "Fuel type" in cleaned.columns:

        clean_fuel = (
            cleaned["Fuel type"]
            .value_counts(dropna=False)
            .rename_axis("fuel_type")
            .reset_index(name="records")
        )

    elif "fuel_type" in cleaned.columns:

        clean_fuel = (
            cleaned["fuel_type"]
            .value_counts(dropna=False)
            .rename_axis("fuel_type")
            .reset_index(name="records")
        )

    else:
        clean_fuel = pd.DataFrame()

        print(
            "Could not identify the cleaned fuel column."
        )

    if not clean_fuel.empty:

        print(clean_fuel.to_string(index=False))

        save_report(
            clean_fuel,
            "canada_cleaned_fuel_distribution.csv"
        )

    # -------------------------------------------------
    # 3. Raw records by year and fuel code
    # -------------------------------------------------

    print("\n3. RAW RECORDS BY YEAR AND FUEL CODE")

    year_fuel = pd.crosstab(
        raw["Model year"],
        raw["Fuel type"],
        margins=True
    )

    print(year_fuel.to_string())

    year_fuel.to_csv(
        OUTPUT_DIR / "canada_year_fuel_distribution.csv"
    )

    # -------------------------------------------------
    # 4. Duplicate investigation
    # -------------------------------------------------

    print("\n4. RAW DUPLICATE INVESTIGATION")

    exact_duplicates = raw.duplicated().sum()

    print("Exact duplicate rows:", exact_duplicates)

    duplicate_summary = pd.DataFrame([
        {
            "dataset": "Canada raw combined",
            "records": len(raw),
            "exact_duplicate_rows": exact_duplicates,
            "unique_rows": len(raw.drop_duplicates())
        },
        {
            "dataset": "Canada cleaned",
            "records": len(cleaned),
            "exact_duplicate_rows": cleaned.duplicated().sum(),
            "unique_rows": len(cleaned.drop_duplicates())
        }
    ])

    print(duplicate_summary.to_string(index=False))

    save_report(
        duplicate_summary,
        "canada_duplicate_summary.csv"
    )

    # -------------------------------------------------
    # 5. Year distribution comparison
    # -------------------------------------------------

    print("\n5. YEAR DISTRIBUTION COMPARISON")

    raw_years = (
        raw.groupby("Model year")
        .size()
        .rename("raw_records")
    )

    if "Model year" in cleaned.columns:

        clean_years = (
            cleaned.groupby("Model year")
            .size()
            .rename("cleaned_records")
        )

    elif "model_year" in cleaned.columns:

        clean_years = (
            cleaned.groupby("model_year")
            .size()
            .rename("cleaned_records")
        )

    else:
        clean_years = pd.Series(
            dtype="int64",
            name="cleaned_records"
        )

    year_comparison = pd.concat(
        [raw_years, clean_years],
        axis=1
    ).fillna(0).astype(int)

    year_comparison["difference"] = (
        year_comparison["raw_records"]
        - year_comparison["cleaned_records"]
    )

    print(year_comparison.to_string())

    year_comparison.to_csv(
        OUTPUT_DIR / "canada_year_comparison.csv"
    )

    # -------------------------------------------------
    # 6. Save source-level counts
    # -------------------------------------------------

    source_counts = (
        raw.groupby("source_file")
        .size()
        .reset_index(name="records")
    )

    save_report(
        source_counts,
        "canada_source_file_counts.csv"
    )


def inspect_usa():

    print("\n" + "=" * 75)
    print("USA EPA SOURCE RECONCILIATION")
    print("=" * 75)

    raw = load_csv(USA_RAW)
    cleaned = load_csv(USA_CLEANED)

    print("\nOriginal EPA records:", len(raw))
    print("Existing cleaned records:", len(cleaned))

    # -------------------------------------------------
    # 1. Original distribution
    # -------------------------------------------------

    print("\n1. ORIGINAL EPA HYBRID DISTRIBUTION")

    print(
        raw["HYBRID_YN"]
        .value_counts(dropna=False)
    )

    # -------------------------------------------------
    # 2. Reproduce original filtering
    # -------------------------------------------------

    combustion = raw[
        (raw["HYBRID_YN"] == "N")
        & (
            raw["DRIVE_SOURCE_DESC"]
            == "Combustion Engine"
        )
        & (raw["FE_UNIT"] == "MPG")
    ].copy()

    print(
        "\nRecords after conventional combustion filter:",
        len(combustion)
    )

    # -------------------------------------------------
    # 3. Filter exclusion stages
    # -------------------------------------------------

    filters = {
        "Original EPA": raw,

        "Non-hybrid": raw[
            raw["HYBRID_YN"] == "N"
        ],

        "Combustion engine": raw[
            raw["DRIVE_SOURCE_DESC"]
            == "Combustion Engine"
        ],

        "MPG unit": raw[
            raw["FE_UNIT"] == "MPG"
        ],

        "Final combined filter": combustion,
    }

    filter_report = pd.DataFrame([
        {
            "stage": name,
            "records": len(frame)
        }
        for name, frame in filters.items()
    ])

    print("\n2. FILTER RECORD COUNTS")

    print(filter_report.to_string(index=False))

    save_report(
        filter_report,
        "usa_filter_stage_counts.csv"
    )

    # -------------------------------------------------
    # 4. Fuel distribution before and after filtering
    # -------------------------------------------------

    print("\n3. ORIGINAL EPA FUEL DISTRIBUTION")

    raw_fuel = (
        raw["FUEL_USAGE_DESC"]
        .value_counts(dropna=False)
        .rename_axis("fuel_type")
        .reset_index(name="records")
    )

    print(raw_fuel.to_string(index=False))

    save_report(
        raw_fuel,
        "usa_original_fuel_distribution.csv"
    )

    print("\n4. FILTERED EPA FUEL DISTRIBUTION")

    filtered_fuel = (
        combustion["FUEL_USAGE_DESC"]
        .value_counts(dropna=False)
        .rename_axis("fuel_type")
        .reset_index(name="records")
    )

    print(filtered_fuel.to_string(index=False))

    save_report(
        filtered_fuel,
        "usa_filtered_fuel_distribution.csv"
    )

    # -------------------------------------------------
    # 5. Hybrid and drive source cross-tabulation
    # -------------------------------------------------

    print("\n5. HYBRID VS DRIVE SOURCE")

    hybrid_drive = pd.crosstab(
        raw["HYBRID_YN"],
        raw["DRIVE_SOURCE_DESC"],
        margins=True
    )

    print(hybrid_drive.to_string())

    hybrid_drive.to_csv(
        OUTPUT_DIR / "usa_hybrid_drive_source.csv"
    )

    # -------------------------------------------------
    # 6. Filtered model configuration counts
    # -------------------------------------------------

    print("\n6. FILTERED CONFIGURATION COUNTS")

    configuration_columns = [
        "MFR_DIVISION_SHORT_NM",
        "CARLINE_NAME",
        "MODEL_TYPE_INDEX",
        "Basic Engine Testgroup",
        "ENG_DISPL",
        "ENG_RATED_HP",
        "NUM_CYLINDRS_ROTORS",
        "DRIVE_SYSTEM_DESC",
        "FUEL_USAGE_DESC",
    ]

    available = [
        col for col in configuration_columns
        if col in combustion.columns
    ]

    unique_configs = (
        combustion[available]
        .drop_duplicates()
    )

    print(
        "Unique filtered configurations:",
        len(unique_configs)
    )

    save_report(
        unique_configs,
        "usa_filtered_unique_configurations.csv"
    )

    # -------------------------------------------------
    # 7. Compare existing cleaned USA dataset
    # -------------------------------------------------

    print("\n7. EXISTING CLEANED USA DATASET")

    print("Reproduced filtered records:", len(combustion))
    print("Existing cleaned records:", len(cleaned))

    print(
        "Difference:",
        len(combustion) - len(cleaned)
    )


def main():

    inspect_canada()

    inspect_usa()

    print("\n" + "=" * 75)
    print("SOURCE RECONCILIATION COMPLETED")
    print("=" * 75)

    print("\nReports saved in:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
