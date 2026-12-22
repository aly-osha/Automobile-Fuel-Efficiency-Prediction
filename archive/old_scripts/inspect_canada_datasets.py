
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset" / "global" / "canada"


def inspect_dataset(file_path):
    print("\n" + "=" * 85)
    print(f"DATASET: {file_path.name}")
    print("=" * 85)

    try:
        df = pd.read_csv(file_path, encoding="utf-8-sig", low_memory=False)
    except UnicodeDecodeError:
        df = pd.read_csv(file_path, encoding="latin1", low_memory=False)

    print("\nShape:")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

    print("\nColumn names:")
    for column in df.columns:
        print(f"- {column}")

    print("\nData types:")
    print(df.dtypes.to_string())

    print("\nMissing values:")
    missing = df.isnull().sum()
    print(missing[missing > 0].to_string()
          if missing.any() else "No missing values")

    print("\nDuplicate rows:")
    print(df.duplicated().sum())

    print("\nSample records:")
    print(df.head(5).to_string(index=False))

    print("\nNumeric column statistics:")
    print(df.describe().to_string())

    # Identify likely year, fuel and efficiency columns
    print("\nPotential important columns:")

    keywords = [
        "year", "fuel", "consumption", "mpg",
        "engine", "cylinder", "transmission",
        "co2", "model", "make"
    ]

    for column in df.columns:
        if any(word in column.lower() for word in keywords):
            print(f"- {column}")

    return df


def main():
    files = sorted(DATASET_DIR.glob("*.csv"))

    if not files:
        print("No CSV files found in:", DATASET_DIR)
        return

    print(f"Found {len(files)} CSV files.")

    for file_path in files:
        inspect_dataset(file_path)


if __name__ == "__main__":
    main()
