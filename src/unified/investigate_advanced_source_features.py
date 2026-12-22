
from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

CANADA_FILES = [
    ROOT / "dataset/global/canada/canada_1995_2014.csv",
    ROOT / "dataset/global/canada/canada_2015_2024.csv",
    ROOT / "dataset/global/canada/canada_2025.csv",
    ROOT / "dataset/global/canada/canada_2026.csv",
]

USA_FILE = ROOT / "dataset/global/epa_2024.csv"

OUTPUT_DIR = (
    ROOT / "outputs/global/dataset_audit"
    / "advanced_source_features"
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


def inspect_canada():

    print("\n" + "=" * 75)
    print("CANADIAN ADVANCED FEATURE INVESTIGATION")
    print("=" * 75)

    frames = []

    for path in CANADA_FILES:

        if not path.exists():
            print("Missing:", path)
            continue

        df = load_csv(path)

        df["source_file"] = path.name

        frames.append(df)

    if not frames:
        return

    canada = pd.concat(
        frames,
        ignore_index=True
    )

    print("\nTotal records:", len(canada))

    # Fuel codes
    print("\nCANADIAN FUEL CODE DISTRIBUTION")

    print(
        canada["Fuel type"]
        .value_counts(dropna=False)
        .to_string()
    )

    # Transmission
    print("\nTRANSMISSION DISTRIBUTION")

    print(
        canada["Transmission"]
        .value_counts()
        .to_string()
    )

    # Vehicle classes
    print("\nVEHICLE CLASS DISTRIBUTION")

    print(
        canada["Vehicle class"]
        .value_counts()
        .to_string()
    )

    # Fuel codes by year
    fuel_year = pd.crosstab(
        canada["Model year"],
        canada["Fuel type"]
    )

    fuel_year.to_csv(
        OUTPUT_DIR / "canada_fuel_by_year.csv"
    )

    # Relevant fuel descriptions, if available
    print("\nCANADIAN COLUMNS")

    for col in canada.columns:

        if any(
            word in col.lower()
            for word in [
                "fuel",
                "hybrid",
                "electric",
                "engine",
                "cylinder",
                "class"
            ]
        ):
            print(col)

    canada.to_csv(
        OUTPUT_DIR / "canada_combined_source_audit.csv",
        index=False
    )


def inspect_usa():

    print("\n" + "=" * 75)
    print("USA EPA ADVANCED FEATURE INVESTIGATION")
    print("=" * 75)

    usa = load_csv(USA_FILE)

    columns = [
        "MODEL_YEAR",
        "MFR_DIVISION_SHORT_NM",
        "CARLINE_NAME",
        "MODEL_TYPE_INDEX",
        "CARLINE_CLASS_DESC",
        "Basic Engine Testgroup",
        "HYBRID_YN",
        "DRIVE_SYSTEM_DESC",
        "TRANS_TYPE_DESC",
        "FUEL_USAGE_DESC",
        "ENG_DISPL",
        "ENG_RATED_HP",
        "NUM_CYLINDRS_ROTORS",
        "RND_5C_ADJ_MT_COMB_FE",
    ]

    available = [
        col for col in columns
        if col in usa.columns
    ]

    missing = [
        col for col in columns
        if col not in usa.columns
    ]

    print("\nAvailable columns:")
    print(available)

    print("\nUnavailable columns:")
    print(missing)

    # Hybrid distribution
    if "HYBRID_YN" in usa.columns:

        print("\nHYBRID DISTRIBUTION")

        print(
            usa["HYBRID_YN"]
            .value_counts(dropna=False)
        )

    # Drive system distribution
    if "DRIVE_SYSTEM_DESC" in usa.columns:

        print("\nDRIVE SYSTEM DISTRIBUTION")

        print(
            usa["DRIVE_SYSTEM_DESC"]
            .value_counts(dropna=False)
        )

    # Model configuration uniqueness
    configuration_columns = [
        col for col in [
            "MFR_DIVISION_SHORT_NM",
            "CARLINE_NAME",
            "MODEL_TYPE_INDEX",
            "Basic Engine Testgroup",
            "HYBRID_YN",
            "DRIVE_SYSTEM_DESC",
            "ENG_DISPL",
            "ENG_RATED_HP",
            "NUM_CYLINDRS_ROTORS",
            "FUEL_USAGE_DESC",
        ]
        if col in usa.columns
    ]

    configurations = (
        usa[configuration_columns]
        .drop_duplicates()
    )

    print("\nUnique configurations:", len(configurations))

    print("\nConfiguration sample:")

    print(
        configurations.head(30)
        .to_string(index=False)
    )

    configurations.to_csv(
        OUTPUT_DIR / "usa_unique_configurations.csv",
        index=False
    )

    # Save selected original EPA columns
    usa[available].to_csv(
        OUTPUT_DIR / "usa_advanced_source_features.csv",
        index=False
    )


def main():

    inspect_canada()

    inspect_usa()

    print("\n" + "=" * 75)
    print("ADVANCED SOURCE INVESTIGATION COMPLETED")
    print("=" * 75)

    print("\nReports saved in:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
