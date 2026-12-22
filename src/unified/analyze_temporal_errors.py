
from pathlib import Path

import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parents[2]

PREDICTION_FILE = (
    ROOT
    / "outputs"
    / "global"
    / "temporal_evaluation"
    / "temporal_test_predictions.csv"
)

OUTPUT_DIR = (
    ROOT
    / "outputs"
    / "global"
    / "temporal_evaluation"
    / "error_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("=" * 75)
    print("TEMPORAL MODEL ERROR ANALYSIS")
    print("=" * 75)

    df = pd.read_csv(PREDICTION_FILE)

    print("\nDataset shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())

    # Expected prediction columns
    required = [
        "region",
        "combined_mpg",
        "predicted_mpg"
    ]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # Calculate prediction errors
    df["error"] = (
        df["predicted_mpg"] - df["combined_mpg"]
    )

    df["absolute_error"] = df["error"].abs()

    df["squared_error"] = df["error"] ** 2

    # -------------------------------------------------
    # 1. Regional error analysis
    # -------------------------------------------------

    regional = (
        df.groupby("region")
        .agg(
            records=("error", "size"),
            MAE=("absolute_error", "mean"),
            RMSE=(
                "squared_error",
                lambda x: np.sqrt(x.mean())
            ),
            Mean_Error=("error", "mean"),
            Median_Absolute_Error=(
                "absolute_error", "median"
            )
        )
        .reset_index()
    )

    print("\nREGIONAL ERROR ANALYSIS")
    print(regional.round(4).to_string(index=False))

    regional.to_csv(
        OUTPUT_DIR / "regional_error_analysis.csv",
        index=False
    )

    # -------------------------------------------------
    # 2. Error analysis by model year
    # -------------------------------------------------

    if "model_year" in df.columns:

        yearly = (
            df.groupby("model_year")
            .agg(
                records=("error", "size"),
                MAE=("absolute_error", "mean"),
                Mean_Error=("error", "mean")
            )
            .reset_index()
        )

        print("\nERROR BY MODEL YEAR")
        print(yearly.round(4).to_string(index=False))

        yearly.to_csv(
            OUTPUT_DIR / "yearly_error_analysis.csv",
            index=False
        )

    # -------------------------------------------------
    # 3. Error analysis by fuel type
    # -------------------------------------------------

    if "fuel_type" in df.columns:

        fuel = (
            df.groupby(["region", "fuel_type"])
            .agg(
                records=("error", "size"),
                MAE=("absolute_error", "mean"),
                Mean_Error=("error", "mean")
            )
            .reset_index()
        )

        print("\nERROR BY REGION AND FUEL TYPE")
        print(fuel.round(4).to_string(index=False))

        fuel.to_csv(
            OUTPUT_DIR / "fuel_error_analysis.csv",
            index=False
        )

    # -------------------------------------------------
    # 4. Error analysis by engine size
    # -------------------------------------------------

    if "engine_size_l" in df.columns:

        df["engine_size_group"] = pd.cut(
            df["engine_size_l"],
            bins=[0, 1, 2, 3, 4, 5, 7, 10],
            labels=[
                "0-1 L",
                "1-2 L",
                "2-3 L",
                "3-4 L",
                "4-5 L",
                "5-7 L",
                "7-10 L"
            ],
            include_lowest=True
        )

        engine = (
            df.groupby(
                ["region", "engine_size_group"],
                observed=True
            )
            .agg(
                records=("error", "size"),
                MAE=("absolute_error", "mean"),
                Mean_Error=("error", "mean")
            )
            .reset_index()
        )

        print("\nERROR BY ENGINE SIZE")
        print(engine.round(4).to_string(index=False))

        engine.to_csv(
            OUTPUT_DIR / "engine_size_error_analysis.csv",
            index=False
        )

    # -------------------------------------------------
    # 5. Worst predictions
    # -------------------------------------------------

    worst = df.sort_values(
        "absolute_error",
        ascending=False
    ).head(30)

    print("\nTOP 30 LARGEST PREDICTION ERRORS")

    display_columns = [
        col for col in [
            "region",
            "make",
            "model",
            "model_year",
            "fuel_type",
            "engine_size_l",
            "combined_mpg",
            "predicted_mpg",
            "error",
            "absolute_error"
        ]
        if col in worst.columns
    ]

    print(
        worst[display_columns]
        .round(3)
        .to_string(index=False)
    )

    worst.to_csv(
        OUTPUT_DIR / "worst_predictions.csv",
        index=False
    )

    print("\n" + "=" * 75)
    print("TEMPORAL ERROR ANALYSIS COMPLETED")
    print("=" * 75)

    print("\nReports saved in:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
