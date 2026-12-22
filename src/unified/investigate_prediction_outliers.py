
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "dataset/global/processed/global_model_ready.csv"

PREDICTION_PATH = (
    ROOT / "outputs/global/random_forest/test_predictions.csv"
)

OUTPUT_DIR = (
    ROOT / "outputs/global/random_forest/outlier_investigation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "combined_mpg"

ERROR_THRESHOLD = 5.0


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("\nLoading datasets...")

    data = pd.read_csv(DATA_PATH)
    predictions = pd.read_csv(PREDICTION_PATH)

    predictions["residual"] = (
        predictions["combined_mpg"]
        - predictions["predicted_mpg"]
    )

    predictions["absolute_error"] = (
        predictions["residual"].abs()
    )

    print("Dataset records:", len(data))
    print("Prediction records:", len(predictions))

    return data, predictions


# ============================================================
# WORST PREDICTIONS
# ============================================================

def analyze_worst_predictions(predictions):

    print("\nTOP 50 WORST PREDICTIONS")

    worst = predictions.sort_values(
        "absolute_error",
        ascending=False
    ).head(50)

    worst.to_csv(
        OUTPUT_DIR / "worst_50_predictions.csv",
        index=False
    )

    columns = [
        "region",
        "make",
        "model",
        "model_year",
        "combined_mpg",
        "predicted_mpg",
        "residual",
        "absolute_error"
    ]

    print(worst[columns].head(20).to_string(index=False))

    return worst


# ============================================================
# ERROR ANALYSIS BY MAKE
# ============================================================

def analyze_by_make(predictions):

    print("\nERROR ANALYSIS BY MAKE")

    results = (
        predictions.groupby("make")
        .agg(
            Record_Count=("absolute_error", "size"),
            MAE=("absolute_error", "mean"),
            Maximum_Error=("absolute_error", "max"),
            Mean_Residual=("residual", "mean")
        )
        .reset_index()
    )

    results = results.sort_values(
        "MAE",
        ascending=False
    )

    results.to_csv(
        OUTPUT_DIR / "error_by_make.csv",
        index=False
    )

    print(results.head(20).to_string(index=False))

    return results


# ============================================================
# ERROR ANALYSIS BY REGION
# ============================================================

def analyze_by_region(predictions):

    print("\nERROR ANALYSIS BY REGION")

    results = (
        predictions.groupby("region")
        .agg(
            Record_Count=("absolute_error", "size"),
            MAE=("absolute_error", "mean"),
            RMSE=(
                "residual",
                lambda x: np.sqrt(np.mean(x ** 2))
            ),
            Maximum_Error=("absolute_error", "max"),
            Mean_Residual=("residual", "mean")
        )
        .reset_index()
    )

    results.to_csv(
        OUTPUT_DIR / "error_by_region.csv",
        index=False
    )

    print(results.to_string(index=False))

    return results


# ============================================================
# ERROR ANALYSIS BY FUEL TYPE
# ============================================================

def analyze_by_fuel_type(data, predictions):

    print("\nERROR ANALYSIS BY FUEL TYPE")

    # Match predictions with source dataset information.
    merge_columns = [
        "make",
        "model",
        "model_year",
        "region"
    ]

    fuel_lookup = data[
        merge_columns + ["fuel_type"]
    ].drop_duplicates()

    merged = predictions.merge(
        fuel_lookup,
        on=merge_columns,
        how="left"
    )

    results = (
        merged.groupby("fuel_type", dropna=False)
        .agg(
            Record_Count=("absolute_error", "size"),
            MAE=("absolute_error", "mean"),
            RMSE=(
                "residual",
                lambda x: np.sqrt(np.mean(x ** 2))
            ),
            Maximum_Error=("absolute_error", "max")
        )
        .reset_index()
    )

    results.to_csv(
        OUTPUT_DIR / "error_by_fuel_type.csv",
        index=False
    )

    print(results.to_string(index=False))

    return merged, results


# ============================================================
# HIGH ERROR RECORDS
# ============================================================

def analyze_high_errors(predictions):

    print("\nHIGH ERROR RECORDS")

    high_errors = predictions[
        predictions["absolute_error"] >= ERROR_THRESHOLD
    ].copy()

    high_errors = high_errors.sort_values(
        "absolute_error",
        ascending=False
    )

    high_errors.to_csv(
        OUTPUT_DIR / "high_error_records.csv",
        index=False
    )

    print("Error threshold:", ERROR_THRESHOLD, "MPG")
    print("High-error records:", len(high_errors))

    print("\nHigh-error records by region:")

    print(
        high_errors["region"]
        .value_counts()
        .to_string()
    )

    return high_errors


# ============================================================
# MPG DISTRIBUTION ANALYSIS
# ============================================================

def analyze_mpg_distribution(predictions):

    print("\nMPG DISTRIBUTION ANALYSIS")

    results = (
        predictions.groupby("region")
        .agg(
            Actual_Min=(TARGET, "min"),
            Actual_Max=(TARGET, "max"),
            Actual_Mean=(TARGET, "mean"),
            Predicted_Min=("predicted_mpg", "min"),
            Predicted_Max=("predicted_mpg", "max"),
            Predicted_Mean=("predicted_mpg", "mean")
        )
        .reset_index()
    )

    results.to_csv(
        OUTPUT_DIR / "mpg_distribution_by_region.csv",
        index=False
    )

    print(results.to_string(index=False))

    return results


# ============================================================
# VISUALIZATIONS
# ============================================================

def create_visualizations(predictions, regional, fuel_results):

    # 1. Absolute error distribution
    plt.figure(figsize=(9, 5))

    plt.hist(
        predictions["absolute_error"],
        bins=50,
        edgecolor="black"
    )

    plt.axvline(
        ERROR_THRESHOLD,
        linestyle="--",
        label=f"Error threshold: {ERROR_THRESHOLD} MPG"
    )

    plt.xlabel("Absolute Prediction Error (MPG)")
    plt.ylabel("Frequency")
    plt.title("Distribution of Prediction Errors")
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "absolute_error_distribution.png",
        dpi=300
    )

    plt.close()

    # 2. Regional MAE
    plt.figure(figsize=(8, 5))

    plt.bar(
        regional["region"],
        regional["MAE"]
    )

    plt.xlabel("Region")
    plt.ylabel("MAE (MPG)")
    plt.title("Prediction Error by Region")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "regional_mae.png",
        dpi=300
    )

    plt.close()

    # 3. Fuel type MAE
    fuel_results = fuel_results.dropna(subset=["fuel_type"])

    plt.figure(figsize=(10, 5))

    plt.bar(
        fuel_results["fuel_type"].astype(str),
        fuel_results["MAE"]
    )

    plt.xlabel("Fuel Type")
    plt.ylabel("MAE (MPG)")
    plt.title("Prediction Error by Fuel Type")
    plt.xticks(rotation=30, ha="right")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "fuel_type_mae.png",
        dpi=300
    )

    plt.close()

    # 4. Actual MPG vs absolute error
    plt.figure(figsize=(8, 5))

    plt.scatter(
        predictions[TARGET],
        predictions["absolute_error"],
        alpha=0.35
    )

    plt.xlabel("Actual MPG")
    plt.ylabel("Absolute Error (MPG)")
    plt.title("Actual MPG vs Prediction Error")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "actual_mpg_vs_error.png",
        dpi=300
    )

    plt.close()


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("PREDICTION OUTLIER INVESTIGATION")
    print("=" * 65)

    data, predictions = load_data()

    analyze_worst_predictions(predictions)

    analyze_by_make(predictions)

    regional = analyze_by_region(predictions)

    merged, fuel_results = analyze_by_fuel_type(
        data,
        predictions
    )

    analyze_high_errors(predictions)

    analyze_mpg_distribution(predictions)

    create_visualizations(
        predictions,
        regional,
        fuel_results
    )

    print("\n" + "=" * 65)
    print("OUTLIER INVESTIGATION COMPLETED")
    print("=" * 65)

    print("\nOutput directory:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
