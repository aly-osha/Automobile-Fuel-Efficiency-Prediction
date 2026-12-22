
import os
import pandas as pd


ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

INPUT_PATH = os.path.join(
    ROOT,
    "outputs/global/dataset_audit/category_harmonisation",
    "harmonised_regional_datasets.csv"
)

OUTPUT_DIR = os.path.join(
    ROOT,
    "outputs/global/dataset_audit/validation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():

    print("=" * 75)
    print("HARMONISED DATASET VALIDATION")
    print("=" * 75)

    df = pd.read_csv(INPUT_PATH)

    # --------------------------------------------------------
    # 1. BASIC INFORMATION
    # --------------------------------------------------------

    print("\nDATASET INFORMATION")

    print(f"Records: {len(df)}")
    print(f"Columns: {len(df.columns)}")

    print("\nColumn names:")
    print(df.columns.tolist())

    # --------------------------------------------------------
    # 2. MISSING VALUES
    # --------------------------------------------------------

    print("\nMISSING VALUES")

    missing = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_percentage": (
            df.isna().mean() * 100
        ).round(2)
    })

    print(missing.to_string())

    # --------------------------------------------------------
    # 3. DUPLICATES
    # --------------------------------------------------------

    print("\nDUPLICATE ANALYSIS")

    print(
        "Exact duplicate rows:",
        df.duplicated().sum()
    )

    # --------------------------------------------------------
    # 4. REGION DISTRIBUTION
    # --------------------------------------------------------

    print("\nREGION DISTRIBUTION")

    print(
        df["region"]
        .value_counts(dropna=False)
        .to_string()
    )

    # --------------------------------------------------------
    # 5. NUMERIC VALIDATION
    # --------------------------------------------------------

    numeric_columns = [
        "model_year",
        "engine_size_l",
        "combined_mpg"
    ]

    print("\nNUMERIC FEATURE SUMMARY")

    print(
        df[numeric_columns]
        .describe()
        .round(2)
        .to_string()
    )

    print("\nINVALID NUMERIC VALUES")

    for column in numeric_columns:

        print(
            f"{column}:",
            (df[column] <= 0).sum(),
            "values <= 0"
        )

    # --------------------------------------------------------
    # 6. TARGET DISTRIBUTION BY REGION
    # --------------------------------------------------------

    print("\nTARGET STATISTICS BY REGION")

    target_summary = (
        df.groupby("region")["combined_mpg"]
        .agg([
            "count",
            "mean",
            "median",
            "std",
            "min",
            "max"
        ])
        .round(2)
    )

    print(target_summary.to_string())

    # --------------------------------------------------------
    # 7. CATEGORY VALIDATION
    # --------------------------------------------------------

    print("\nTRANSMISSION CATEGORIES")

    print(
        df["transmission"]
        .value_counts(dropna=False)
    )

    print("\nFUEL CATEGORIES")

    print(
        df["fuel_type"]
        .value_counts(dropna=False)
    )

    # --------------------------------------------------------
    # 8. REGION-WISE CATEGORY DISTRIBUTION
    # --------------------------------------------------------

    for column in ["transmission", "fuel_type"]:

        print(f"\n{column.upper()} BY REGION")

        print(
            pd.crosstab(
                df["region"],
                df[column],
                margins=True
            ).to_string()
        )

    # --------------------------------------------------------
    # 9. SAVE REPORT
    # --------------------------------------------------------

    target_path = os.path.join(
        OUTPUT_DIR,
        "target_statistics_by_region.csv"
    )

    target_summary.to_csv(target_path)

    missing_path = os.path.join(
        OUTPUT_DIR,
        "missing_value_report.csv"
    )

    missing.to_csv(missing_path)

    print("\n" + "=" * 75)
    print("VALIDATION COMPLETED")
    print("=" * 75)

    print(f"\nTarget report: {target_path}")
    print(f"Missing report: {missing_path}")


if __name__ == "__main__":
    main()

    