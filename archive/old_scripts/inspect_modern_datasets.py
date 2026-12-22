
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

DATASETS = {
    "Global EPA 2024": BASE_DIR / "dataset/global/epa_2024.csv",
    "India Car Data": BASE_DIR / "dataset/india/car data.csv",
    "India Car Details": BASE_DIR / "dataset/india/CAR DETAILS FROM CAR DEKHO.csv",
    "India Car Details V3": BASE_DIR / "dataset/india/Car details v3.csv",
    "India Car Details V4": BASE_DIR / "dataset/india/car details v4.csv",
}


def inspect_dataset(name, file_path):
    print("\n" + "=" * 75)
    print(f"DATASET: {name}")
    print("=" * 75)

    if not file_path.exists():
        print("File not found!")
        return

    try:
        df = pd.read_csv(file_path, low_memory=False)

        print(f"\nShape: {df.shape[0]} rows × {df.shape[1]} columns")

        print("\nColumn Names:")
        for column in df.columns:
            print(f"- {column}")

        print("\nData Types:")
        print(df.dtypes.to_string())

        print("\nMissing Values:")
        missing = df.isnull().sum()
        print(missing[missing > 0].to_string() if missing.any() else "No missing values")

        print(f"\nDuplicate Rows: {df.duplicated().sum()}")

        print("\nFirst 5 Records:")
        print(df.head().to_string())

        print("\nNumerical Summary:")
        print(df.describe(include="all").to_string())

    except Exception as error:
        print(f"Error inspecting dataset: {error}")


if __name__ == "__main__":
    for name, path in DATASETS.items():
        inspect_dataset(name, path)
