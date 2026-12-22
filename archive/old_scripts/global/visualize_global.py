
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import mean_absolute_error, r2_score


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = (
    BASE_DIR / "dataset" / "global" / "processed"
    / "canada_conventional_cleaned.csv"
)

MODEL_PATH = (
    BASE_DIR / "models" / "global"
    / "linear_regression_global.pkl"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "global" / "visualizations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def main():

    print("Loading test data and trained model...")

    df = pd.read_csv(DATA_PATH)

    test_df = df[df["Model year"] >= 2024].copy()

    features = [
        "Model year",
        "Engine size (L)",
        "Cylinders",
        "Make",
        "Vehicle class",
        "Transmission",
        "Fuel type"
    ]

    X_test = test_df[features]
    y_test = test_df["combined_mpg_us"]

    model = joblib.load(MODEL_PATH)

    predictions = model.predict(X_test)

    residuals = y_test.values - predictions

    print(f"Test records: {len(test_df)}")
    print(f"MAE: {mean_absolute_error(y_test, predictions):.4f}")
    print(f"R2: {r2_score(y_test, predictions):.4f}")

    # 1. Actual vs Predicted

    plt.figure(figsize=(9, 6))

    sns.scatterplot(
        x=y_test,
        y=predictions,
        alpha=0.5
    )

    minimum = min(y_test.min(), predictions.min())
    maximum = max(y_test.max(), predictions.max())

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--"
    )

    plt.title("Actual vs Predicted Fuel Efficiency")
    plt.xlabel("Actual US MPG")
    plt.ylabel("Predicted US MPG")

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "actual_vs_predicted.png",
        dpi=300
    )
    plt.close()

    # 2. Residual Plot

    plt.figure(figsize=(9, 6))

    sns.scatterplot(
        x=predictions,
        y=residuals,
        alpha=0.5
    )

    plt.axhline(y=0, linestyle="--")

    plt.title("Residual Plot")
    plt.xlabel("Predicted US MPG")
    plt.ylabel("Residual (Actual - Predicted)")

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "residual_plot.png",
        dpi=300
    )
    plt.close()

    # 3. Residual Distribution

    plt.figure(figsize=(9, 6))

    sns.histplot(
        residuals,
        bins=35,
        kde=True
    )

    plt.axvline(x=0, linestyle="--")

    plt.title("Distribution of Prediction Errors")
    plt.xlabel("Residual (US MPG)")
    plt.ylabel("Frequency")

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "residual_distribution.png",
        dpi=300
    )
    plt.close()

    print("\nVisualizations saved successfully!")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
