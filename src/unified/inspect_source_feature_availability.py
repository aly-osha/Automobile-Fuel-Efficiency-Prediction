
from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

SOURCES = {
    "Canada_1995_2014": (
        ROOT / "dataset/global/canada/canada_1995_2014.csv"
    ),
    "Canada_2015_2024": (
        ROOT / "dataset/global/canada/canada_2015_2024.csv"
    ),
    "Canada_2025": (
        ROOT / "dataset/global/canada/canada_2025.csv"
    ),
    "Canada_2026": (
        ROOT / "dataset/global/canada/canada_2026.csv"
    ),
    "USA_EPA_2024": (
        ROOT / "dataset/global/epa_2024.csv"
    ),
}

OUTPUT_DIR = (
    ROOT / "outputs/global/dataset_audit"
    / "source_feature_availability"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


KEYWORDS = [
    "hybrid",
    "electric",
    "fuel",
    "engine",
    "cylinder",
    "transmission",
    "drive",
    "test",
    "model",
    "trim",
    "vehicle",
    "configuration",
    "displacement",
    "power",
    "horsepower",
    "city",
    "highway",
    "combined",
    "emission",
    "co2",
    "class",
    "index",
    "type",
    "system",
    "range",
    "manufacturer",
]


def load_csv(path):

    try:
        df = pd.read_csv(
            path,
            low_memory=False,
            encoding="utf-8"
        )

    except UnicodeDecodeError:
        print("UTF-8 failed. Trying CP1252...")

        df = pd.read_csv(
            path,
            low_memory=False,
            encoding="cp1252"
        )

    return df


def inspect_file(name, path):

    print("\n" + "=" * 75)
    print(name)
    print("=" * 75)

    if not path.exists():
        print("FILE NOT FOUND:", path)
        return []

    try:
        df = load_csv(path)

    except Exception as error:
        print("ERROR READING FILE:", error)
        return []

    print("Shape:", df.shape)

    selected = []

    for column in df.columns:

        if any(
            keyword in column.lower()
            for keyword in KEYWORDS
        ):
            selected.append(column)

    print("\nRelevant columns:")

    for column in selected:

        print(f"\nCOLUMN: {column}")

        print(
            "Unique values:",
            df[column].nunique(dropna=True)
        )

        print(
            "Missing:",
            df[column].isna().sum()
        )

        if df[column].nunique(dropna=True) <= 20:

            print(
                df[column]
                .value_counts(dropna=False)
                .head(20)
                .to_string()
            )

    return [
        {
            "source": name,
            "column": column,
            "unique_values": df[column].nunique(
                dropna=True
            ),
            "missing_values": df[column].isna().sum(),
            "total_records": len(df),
        }
        for column in selected
    ]


def main():

    all_results = []

    for name, path in SOURCES.items():

        results = inspect_file(name, path)

        all_results.extend(results)

    if all_results:

        report = pd.DataFrame(all_results)

        report.to_csv(
            OUTPUT_DIR / "source_feature_inventory.csv",
            index=False
        )

        print("\nFeature inventory saved.")

    print("\n" + "=" * 75)
    print("SOURCE FEATURE INSPECTION COMPLETED")
    print("=" * 75)

    print("\nReport directory:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
