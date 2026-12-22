
import os
import pandas as pd

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

DATA_PATH = os.path.join(
    ROOT,
    "dataset/usa/processed/usa_conventional_cleaned.csv"
)

OUTPUT_DIR = os.path.join(
    ROOT,
    "outputs/global/dataset_audit/usa"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():

    df = pd.read_csv(DATA_PATH)

    duplicate_mask = df.duplicated(keep=False)
    duplicates = df[duplicate_mask].copy()

    print("=" * 70)
    print("USA DUPLICATE INVESTIGATION")
    print("=" * 70)

    print(f"\nTotal records: {len(df)}")
    print(f"Duplicate rows (excluding first occurrences): {df.duplicated().sum()}")
    print(f"Rows involved in duplicate groups: {len(duplicates)}")

    print("\nDuplicate groups by frequency:")

    group_counts = (
        duplicates.groupby(list(df.columns), dropna=False)
        .size()
        .reset_index(name="frequency")
        .sort_values("frequency", ascending=False)
    )

    print(group_counts.head(20).to_string(index=False))

    output_path = os.path.join(
        OUTPUT_DIR,
        "usa_duplicate_records.csv"
    )

    duplicates.to_csv(output_path, index=False)

    print(f"\nDuplicate report saved to:\n{output_path}")


if __name__ == "__main__":
    main()
