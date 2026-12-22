
import os
import pandas as pd


ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

DATASETS = {
    "India": (
        "dataset/india/processed/indian_conventional_final.csv",
        {
            "make": "Make",
            "transmission": "Transmission",
            "fuel_type": "Fuel type"
        }
    ),

    "Canada": (
        "dataset/global/processed/canada_conventional_cleaned.csv",
        {
            "make": "Make",
            "transmission": "Transmission",
            "fuel_type": "Fuel type"
        }
    ),

    "USA": (
        "dataset/usa/processed/usa_conventional_cleaned.csv",
        {
            "make": "make",
            "transmission": "transmission",
            "fuel_type": "fuel_type"
        }
    )
}

OUTPUT_DIR = os.path.join(
    ROOT,
    "outputs/global/dataset_audit/category_compatibility"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():

    print("=" * 75)
    print("GLOBAL CATEGORY COMPATIBILITY ANALYSIS")
    print("=" * 75)

    report_rows = []

    for region, (relative_path, columns) in DATASETS.items():

        path = os.path.join(ROOT, relative_path)
        df = pd.read_csv(path)

        print(f"\n{'=' * 65}")
        print(f"{region.upper()} DATASET")
        print(f"{'=' * 65}")

        for feature, column in columns.items():

            if column not in df.columns:
                print(f"\nMissing column: {column}")
                continue

            values = (
                df[column]
                .astype("string")
                .str.strip()
            )

            unique_values = sorted(
                values.dropna().unique().tolist()
            )

            print(f"\n{feature.upper()}")
            print(f"Unique categories: {len(unique_values)}")

            for value in unique_values:
                count = (values == value).sum()

                print(f"  {value}: {count}")

                report_rows.append({
                    "region": region,
                    "feature": feature,
                    "category": value,
                    "count": int(count)
                })

    report = pd.DataFrame(report_rows)

    output_path = os.path.join(
        OUTPUT_DIR,
        "category_compatibility_report.csv"
    )

    report.to_csv(output_path, index=False)

    print("\n" + "=" * 75)
    print("CATEGORY ANALYSIS COMPLETED")
    print("=" * 75)

    print(f"\nReport saved to:\n{output_path}")


if __name__ == "__main__":
    main()
