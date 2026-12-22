
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset" / "global" / "canada"

FILES = [
    "canada_1995_2014.csv",
    "canada_2015_2024.csv",
    "canada_2025.csv",
    "canada_2026.csv",
]


def load_dataset(path):
    """Load CSV using compatible encoding fallbacks."""

    encodings = ["utf-8-sig", "cp1252", "latin1"]

    for encoding in encodings:
        try:
            df = pd.read_csv(
                path,
                encoding=encoding,
                low_memory=False
            )
            print(f"Successfully loaded {path.name} using {encoding}")
            return df

        except UnicodeDecodeError:
            continue

    raise ValueError(f"Unable to decode {path.name}")


def main():
    frames = []

    for filename in FILES:
        path = DATASET_DIR / filename

        df = load_dataset(path)

        print(f"Loaded {filename}: {len(df)} records")
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)

    print("\n" + "=" * 70)
    print("COMBINED CANADIAN DATASET AUDIT")
    print("=" * 70)

    print("\nDataset shape:", combined.shape)

    print("\nModel year distribution:")
    print(
        combined["Model year"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nFuel type distribution:")
    print(
        combined["Fuel type"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nVehicle class distribution:")
    print(combined["Vehicle class"].value_counts().to_string())

    print("\nTransmission distribution:")
    print(combined["Transmission"].value_counts().to_string())

    print("\nCombined MPG statistics:")
    print(combined["Combined (mpg)"].describe().to_string())

    print("\nMissing values:")
    print(combined.isnull().sum().to_string())

    print("\nDuplicates across all four files:")
    print(combined.duplicated().sum())

    print("\nPotential invalid MPG records:")

    invalid = combined[
        combined["Combined (mpg)"].isnull()
        | (combined["Combined (mpg)"] <= 0)
    ]

    print("Invalid records:", len(invalid))

    print("\nFuel type and model year cross-tabulation:")
    print(
        pd.crosstab(
            combined["Fuel type"],
            combined["Model year"]
        ).to_string()
    )

    print("\nSample records:")
    print(combined.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
