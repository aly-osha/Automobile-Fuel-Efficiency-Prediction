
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
    "outputs/global/dataset_audit/quality_investigation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():

    df = pd.read_csv(INPUT_PATH)

    print("=" * 75)
    print("GLOBAL DATASET QUALITY INVESTIGATION")
    print("=" * 75)

    # --------------------------------------------------------
    # 1. DUPLICATE ANALYSIS BY REGION
    # --------------------------------------------------------

    print("\nDUPLICATES BY REGION")

    for region, group in df.groupby("region"):

        duplicate_count = group.duplicated().sum()

        print(
            f"{region}: {duplicate_count} duplicate rows"
        )

    duplicate_rows = df[
        df.duplicated(keep=False)
    ].copy()

    duplicate_path = os.path.join(
        OUTPUT_DIR,
        "global_duplicate_records.csv"
    )

    duplicate_rows.to_csv(
        duplicate_path,
        index=False
    )

    # --------------------------------------------------------
    # 2. TARGET OUTLIER INVESTIGATION
    # --------------------------------------------------------

    print("\nTARGET DISTRIBUTION BY REGION")

    for region, group in df.groupby("region"):

        print(f"\n{region}")

        print(
            group["combined_mpg"]
            .describe()
            .round(2)
            .to_string()
        )

        q1 = group["combined_mpg"].quantile(0.25)
        q3 = group["combined_mpg"].quantile(0.75)

        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        outliers = group[
            (group["combined_mpg"] < lower) |
            (group["combined_mpg"] > upper)
        ]

        print(f"\nIQR outlier count: {len(outliers)}")

        print(
            outliers[
                [
                    "model_year",
                    "make",
                    "model",
                    "engine_size_l",
                    "fuel_type",
                    "combined_mpg"
                ]
            ]
            .sort_values("combined_mpg")
            .head(20)
            .to_string(index=False)
        )

    # --------------------------------------------------------
    # 3. MODEL YEAR DISTRIBUTION
    # --------------------------------------------------------

    print("\nMODEL YEAR RANGE BY REGION")

    year_summary = (
        df.groupby("region")["model_year"]
        .agg(["min", "max", "count"])
    )

    print(year_summary.to_string())

    # --------------------------------------------------------
    # 4. ENGINE SIZE DISTRIBUTION
    # --------------------------------------------------------

    print("\nENGINE SIZE SUMMARY BY REGION")

    engine_summary = (
        df.groupby("region")["engine_size_l"]
        .agg(["mean", "median", "min", "max"])
        .round(2)
    )

    print(engine_summary.to_string())

    # --------------------------------------------------------
    # 5. SAVE SUMMARY
    # --------------------------------------------------------

    summary_path = os.path.join(
        OUTPUT_DIR,
        "regional_quality_summary.csv"
    )

    summary = (
        df.groupby("region")
        .agg(
            records=("model_year", "count"),
            mean_mpg=("combined_mpg", "mean"),
            median_mpg=("combined_mpg", "median"),
            mean_engine_size=("engine_size_l", "mean"),
            minimum_year=("model_year", "min"),
            maximum_year=("model_year", "max")
        )
        .round(2)
    )

    summary.to_csv(summary_path)

    print("\n" + "=" * 75)
    print("QUALITY INVESTIGATION COMPLETED")
    print("=" * 75)

    print(f"\nDuplicate report: {duplicate_path}")
    print(f"Regional summary: {summary_path}")


if __name__ == "__main__":
    main()
