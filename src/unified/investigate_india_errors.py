
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]

PREDICTION_PATH = (
    ROOT / "outputs/global/random_forest/test_predictions.csv"
)

INDIA_DATA_PATH = (
    ROOT / "dataset/india/processed/indian_conventional_final.csv"
)

OUTPUT_DIR = (
    ROOT / "outputs/global/random_forest/india_investigation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():

    predictions = pd.read_csv(PREDICTION_PATH)
    india_data = pd.read_csv(INDIA_DATA_PATH)

    predictions["residual"] = (
        predictions["combined_mpg"]
        - predictions["predicted_mpg"]
    )

    predictions["absolute_error"] = (
        predictions["residual"].abs()
    )

    india_predictions = predictions[
        predictions["region"] == "India"
    ].copy()

    return india_predictions, india_data


def analyze_errors(df):

    print("\nINDIAN ERROR SUMMARY")

    print("Records:", len(df))
    print("MAE:", df["absolute_error"].mean())
    print(
        "RMSE:",
        np.sqrt(np.mean(df["residual"] ** 2))
    )
    print("Maximum error:", df["absolute_error"].max())

    print("\nERROR DISTRIBUTION")

    print(
        df["absolute_error"]
        .describe()
        .to_string()
    )


def analyze_makes(df):

    results = (
        df.groupby("make")
        .agg(
            Records=("absolute_error", "size"),
            MAE=("absolute_error", "mean"),
            RMSE=(
                "residual",
                lambda x: np.sqrt(np.mean(x ** 2))
            ),
            Maximum_Error=("absolute_error", "max")
        )
        .reset_index()
        .sort_values("MAE", ascending=False)
    )

    results.to_csv(
        OUTPUT_DIR / "india_error_by_make.csv",
        index=False
    )

    print("\nINDIAN ERROR BY MAKE")
    print(results.to_string(index=False))


def analyze_model_year(df):

    results = (
        df.groupby("model_year")
        .agg(
            Records=("absolute_error", "size"),
            MAE=("absolute_error", "mean"),
            RMSE=(
                "residual",
                lambda x: np.sqrt(np.mean(x ** 2))
            )
        )
        .reset_index()
        .sort_values("model_year")
    )

    results.to_csv(
        OUTPUT_DIR / "india_error_by_year.csv",
        index=False
    )

    print("\nINDIAN ERROR BY MODEL YEAR")
    print(results.to_string(index=False))


def analyze_mileage_ranges(df):

    df = df.copy()

    df["actual_mpg_range"] = pd.cut(
        df["combined_mpg"],
        bins=[0, 30, 40, 50, 60, 70, np.inf],
        labels=[
            "Below 30",
            "30-40",
            "40-50",
            "50-60",
            "60-70",
            "Above 70"
        ]
    )

    results = (
        df.groupby("actual_mpg_range", observed=False)
        .agg(
            Records=("absolute_error", "size"),
            MAE=("absolute_error", "mean"),
            RMSE=(
                "residual",
                lambda x: np.sqrt(np.mean(x ** 2))
            )
        )
        .reset_index()
    )

    results.to_csv(
        OUTPUT_DIR / "india_error_by_mpg_range.csv",
        index=False
    )

    print("\nINDIAN ERROR BY ACTUAL MPG RANGE")
    print(results.to_string(index=False))


def inspect_worst_predictions(df):

    worst = df.nlargest(50, "absolute_error")

    worst.to_csv(
        OUTPUT_DIR / "india_worst_50_predictions.csv",
        index=False
    )

    print("\nTOP 20 INDIAN PREDICTION ERRORS")

    columns = [
        "make",
        "model",
        "model_year",
        "combined_mpg",
        "predicted_mpg",
        "residual",
        "absolute_error"
    ]

    print(
        worst[columns].head(20).to_string(index=False)
    )


def inspect_source_coverage(predictions, source):

    print("\nINDIAN SOURCE FEATURE COVERAGE")

    print("Source dataset records:", len(source))

    print("\nMissing values in source dataset:")

    print(source.isna().sum().to_string())

    print("\nSource dataset fuel distribution:")

    print(source["Fuel type"].value_counts(dropna=False))

    print("\nSource dataset transmission distribution:")

    print(
        source["Transmission"]
        .value_counts(dropna=False)
    )

    # Compare prediction records against original source
    # using available vehicle identity fields.
    source_lookup = source.rename(columns={
        "Make": "make",
        "Model": "model",
        "Model year": "model_year"
    })

    matches = predictions.merge(
        source_lookup,
        on=["make", "model", "model_year"],
        how="left",
        indicator=True
    )

    print("\nSource identity matching:")

    print(matches["_merge"].value_counts().to_string())

    matches.to_csv(
        OUTPUT_DIR / "india_source_matching.csv",
        index=False
    )


def create_visualizations(df):

    # Absolute error distribution
    plt.figure(figsize=(8, 5))

    plt.hist(
        df["absolute_error"],
        bins=30,
        edgecolor="black"
    )

    plt.xlabel("Absolute Error (MPG)")
    plt.ylabel("Frequency")
    plt.title("India: Prediction Error Distribution")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "india_error_distribution.png",
        dpi=300
    )

    plt.close()

    # Actual versus predicted
    plt.figure(figsize=(8, 5))

    plt.scatter(
        df["combined_mpg"],
        df["predicted_mpg"],
        alpha=0.5
    )

    minimum = min(
        df["combined_mpg"].min(),
        df["predicted_mpg"].min()
    )

    maximum = max(
        df["combined_mpg"].max(),
        df["predicted_mpg"].max()
    )

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--"
    )

    plt.xlabel("Actual MPG")
    plt.ylabel("Predicted MPG")
    plt.title("India: Actual vs Predicted")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "india_actual_vs_predicted.png",
        dpi=300
    )

    plt.close()


def main():

    print("=" * 65)
    print("INDIA RANDOM FOREST ERROR INVESTIGATION")
    print("=" * 65)

    predictions, source = load_data()

    analyze_errors(predictions)

    analyze_makes(predictions)

    analyze_model_year(predictions)

    analyze_mileage_ranges(predictions)

    inspect_worst_predictions(predictions)

    inspect_source_coverage(predictions, source)

    create_visualizations(predictions)

    print("\nINDIA INVESTIGATION COMPLETED")

    print("Outputs:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
