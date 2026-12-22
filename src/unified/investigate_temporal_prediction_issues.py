
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

MASTER_FILE = (
    ROOT / "dataset" / "global" / "processed"
    / "global_master.csv"
)

PREDICTION_FILE = (
    ROOT / "outputs" / "global" / "temporal_evaluation"
    / "temporal_test_predictions.csv"
)

OUTPUT_DIR = (
    ROOT / "outputs" / "global" / "temporal_evaluation"
    / "investigation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("=" * 75)
    print("TEMPORAL PREDICTION ISSUE INVESTIGATION")
    print("=" * 75)

    master = pd.read_csv(MASTER_FILE)
    predictions = pd.read_csv(PREDICTION_FILE)

    # -------------------------------------------------
    # 1. Inspect original fuel categories
    # -------------------------------------------------

    print("\n1. ORIGINAL FUEL CATEGORY DISTRIBUTION")

    fuel_summary = (
        master.groupby(
            ["region", "fuel_type", "original_fuel_type"],
            dropna=False
        )
        .size()
        .reset_index(name="records")
    )

    print(fuel_summary.to_string(index=False))

    fuel_summary.to_csv(
        OUTPUT_DIR / "original_fuel_categories.csv",
        index=False
    )

    # -------------------------------------------------
    # 2. Search hybrid-related fuel descriptions
    # -------------------------------------------------

    print("\n2. HYBRID-RELATED ORIGINAL FUEL DESCRIPTIONS")

    hybrid_mask = (
        master["original_fuel_type"]
        .astype(str)
        .str.contains("hybrid", case=False, na=False)
    )

    hybrid_records = master.loc[hybrid_mask].copy()

    print("Hybrid-related records:", len(hybrid_records))

    if len(hybrid_records):

        print(
            hybrid_records[
                [
                    "region",
                    "make",
                    "model",
                    "model_year",
                    "original_fuel_type",
                    "fuel_type",
                    "combined_mpg"
                ]
            ].head(30).to_string(index=False)
        )

    hybrid_records.to_csv(
        OUTPUT_DIR / "hybrid_related_records.csv",
        index=False
    )

    # -------------------------------------------------
    # 3. Inspect worst prediction errors
    # -------------------------------------------------

    print("\n3. WORST PREDICTION ERRORS")

    predictions["error"] = (
        predictions["predicted_mpg"]
        - predictions["combined_mpg"]
    )

    predictions["absolute_error"] = (
        predictions["error"].abs()
    )

    worst = predictions.nlargest(
        100, "absolute_error"
    )

    worst.to_csv(
        OUTPUT_DIR / "worst_100_predictions.csv",
        index=False
    )

    # -------------------------------------------------
    # 4. Check repeated feature configurations
    # -------------------------------------------------

    print("\n4. REPEATED FEATURE CONFIGURATIONS")

    group_columns = [
        "region",
        "make",
        "model",
        "model_year",
        "engine_size_l",
        "transmission",
        "fuel_type"
    ]

    grouped = (
        predictions.groupby(group_columns, dropna=False)
        .agg(
            records=("combined_mpg", "size"),
            actual_min=("combined_mpg", "min"),
            actual_max=("combined_mpg", "max"),
            predicted_min=("predicted_mpg", "min"),
            predicted_max=("predicted_mpg", "max"),
            MAE=("absolute_error", "mean")
        )
        .reset_index()
    )

    repeated = grouped[grouped["records"] > 1]

    print("Repeated configurations:", len(repeated))

    if len(repeated):

        print(
            repeated.sort_values(
                "MAE", ascending=False
            ).head(30).to_string(index=False)
        )

    repeated.to_csv(
        OUTPUT_DIR / "repeated_configurations.csv",
        index=False
    )

    # -------------------------------------------------
    # 5. USA model prediction investigation
    # -------------------------------------------------

    print("\n5. USA PREDICTION SUMMARY")

    usa = predictions[
        predictions["region"] == "USA"
    ].copy()

    usa_summary = (
        usa.groupby("fuel_type")
        .agg(
            records=("combined_mpg", "size"),
            actual_mean=("combined_mpg", "mean"),
            predicted_mean=("predicted_mpg", "mean"),
            mean_error=("error", "mean"),
            MAE=("absolute_error", "mean")
        )
        .reset_index()
    )

    print(usa_summary.round(4).to_string(index=False))

    usa_summary.to_csv(
        OUTPUT_DIR / "usa_prediction_summary.csv",
        index=False
    )

    print("\n" + "=" * 75)
    print("INVESTIGATION COMPLETED")
    print("=" * 75)

    print("\nReports saved in:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
