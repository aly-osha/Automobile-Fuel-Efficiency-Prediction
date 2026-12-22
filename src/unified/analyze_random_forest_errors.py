
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

PREDICTION_PATH = (
    ROOT / "outputs/global/random_forest/test_predictions.csv"
)

OUTPUT_DIR = ROOT / "outputs/global/random_forest/error_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD PREDICTIONS
# ============================================================

def load_predictions():

    print("\nLoading Random Forest predictions...")

    df = pd.read_csv(PREDICTION_PATH)

    required = ["combined_mpg", "predicted_mpg"]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["residual"] = df["combined_mpg"] - df["predicted_mpg"]
    df["absolute_error"] = df["residual"].abs()

    print("Prediction records:", len(df))

    return df


# ============================================================
# OVERALL ERROR ANALYSIS
# ============================================================

def overall_analysis(df):

    actual = df["combined_mpg"]
    predicted = df["predicted_mpg"]

    mse = mean_squared_error(actual, predicted)

    metrics = {
        "MAE": mean_absolute_error(actual, predicted),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": r2_score(actual, predicted),
        "Mean_Residual": df["residual"].mean(),
        "Median_Absolute_Error": df["absolute_error"].median(),
        "Maximum_Absolute_Error": df["absolute_error"].max(),
        "Test_Records": len(df),
    }

    result = pd.DataFrame([metrics])

    result.to_csv(
        OUTPUT_DIR / "overall_error_metrics.csv",
        index=False,
    )

    print("\nOVERALL ERROR ANALYSIS")
    print("-" * 50)

    for key, value in metrics.items():
        print(f"{key}: {value}")

    return result


# ============================================================
# REGIONAL ERROR ANALYSIS
# ============================================================

def regional_analysis(df):

    results = []

    for region, group in df.groupby("region"):

        actual = group["combined_mpg"]
        predicted = group["predicted_mpg"]

        mse = mean_squared_error(actual, predicted)

        results.append({
            "Region": region,
            "MAE": mean_absolute_error(actual, predicted),
            "RMSE": np.sqrt(mse),
            "R2": r2_score(actual, predicted),
            "Mean_Residual": group["residual"].mean(),
            "Test_Records": len(group),
        })

    regional = pd.DataFrame(results)

    regional.to_csv(
        OUTPUT_DIR / "regional_error_analysis.csv",
        index=False,
    )

    print("\nREGIONAL ERROR ANALYSIS")
    print("-" * 70)
    print(regional.to_string(index=False))

    return regional


# ============================================================
# WORST PREDICTIONS
# ============================================================

def worst_predictions(df):

    worst = df.sort_values(
        by="absolute_error",
        ascending=False,
    ).head(50)

    worst.to_csv(
        OUTPUT_DIR / "worst_50_predictions.csv",
        index=False,
    )

    print("\nTOP 10 WORST PREDICTIONS")
    print("-" * 70)

    display_columns = [
        "region",
        "make",
        "model",
        "model_year",
        "combined_mpg",
        "predicted_mpg",
        "absolute_error",
    ]

    print(
        worst[display_columns].head(10).to_string(index=False)
    )


# ============================================================
# VISUALIZATIONS
# ============================================================

def create_visualizations(df, regional):

    # 1. Actual vs Predicted
    plt.figure(figsize=(8, 6))

    plt.scatter(
        df["combined_mpg"],
        df["predicted_mpg"],
        alpha=0.35,
    )

    minimum = min(
        df["combined_mpg"].min(),
        df["predicted_mpg"].min(),
    )

    maximum = max(
        df["combined_mpg"].max(),
        df["predicted_mpg"].max(),
    )

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--",
    )

    plt.xlabel("Actual MPG")
    plt.ylabel("Predicted MPG")
    plt.title("Random Forest: Actual vs Predicted")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "actual_vs_predicted.png",
        dpi=300,
    )

    plt.close()

    # 2. Residual distribution
    plt.figure(figsize=(8, 5))

    plt.hist(
        df["residual"],
        bins=50,
        edgecolor="black",
    )

    plt.axvline(0, linestyle="--")

    plt.xlabel("Residual (Actual - Predicted) MPG")
    plt.ylabel("Frequency")
    plt.title("Residual Distribution")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "residual_distribution.png",
        dpi=300,
    )

    plt.close()

    # 3. Absolute error by region
    plt.figure(figsize=(8, 5))

    plt.bar(
        regional["Region"],
        regional["MAE"],
    )

    plt.xlabel("Region")
    plt.ylabel("MAE (MPG)")
    plt.title("Random Forest: Regional Prediction Error")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "regional_mae.png",
        dpi=300,
    )

    plt.close()

    # 4. Residuals vs predicted MPG
    plt.figure(figsize=(8, 5))

    plt.scatter(
        df["predicted_mpg"],
        df["residual"],
        alpha=0.35,
    )

    plt.axhline(0, linestyle="--")

    plt.xlabel("Predicted MPG")
    plt.ylabel("Residual (Actual - Predicted)")
    plt.title("Residuals vs Predicted MPG")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "residuals_vs_predicted.png",
        dpi=300,
    )

    plt.close()


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("RANDOM FOREST ERROR ANALYSIS")
    print("=" * 65)

    df = load_predictions()

    overall_analysis(df)

    regional = regional_analysis(df)

    worst_predictions(df)

    create_visualizations(df, regional)

    print("\n" + "=" * 65)
    print("ERROR ANALYSIS COMPLETED")
    print("=" * 65)

    print("\nReports saved in:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
