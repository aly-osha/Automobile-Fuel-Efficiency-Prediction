"""Create error analysis reports and plots for the enhanced RF holdout."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[2]
PREDICTIONS_PATH = ROOT / "outputs/global/enhanced_experiment/test_predictions.csv"
OUTPUT_DIR = ROOT / "outputs/global/enhanced_experiment/error_analysis"
ACTUAL = "combined_mpg"
PREDICTED = "predicted_all_available_optional_features"


def metric_row(label: str, df: pd.DataFrame) -> dict:
    mse = mean_squared_error(df[ACTUAL], df[PREDICTED])
    return {
        "group": label,
        "records": len(df),
        "MAE": mean_absolute_error(df[ACTUAL], df[PREDICTED]),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": r2_score(df[ACTUAL], df[PREDICTED]) if len(df) > 1 else np.nan,
        "mean_signed_error": (df[PREDICTED] - df[ACTUAL]).mean(),
    }


def grouped_metrics(df: pd.DataFrame, column: str) -> pd.DataFrame:
    rows = []
    for value, group in df.groupby(column, dropna=False, sort=True):
        if len(group) >= 10:
            rows.append(metric_row(str(value), group))
    return pd.DataFrame(rows).sort_values("records", ascending=False)


def main() -> None:
    if not PREDICTIONS_PATH.is_file():
        raise FileNotFoundError(f"Run evaluate_enhanced_global_model.py first: {PREDICTIONS_PATH}")
    df = pd.read_csv(PREDICTIONS_PATH)
    required = {ACTUAL, PREDICTED, "region", "model_year"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Prediction output is missing fields: {missing}")
    df["residual"] = df[PREDICTED] - df[ACTUAL]
    df["absolute_error"] = df["residual"].abs()
    df["direction"] = np.where(df["residual"] > 0, "Overprediction", "Underprediction")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    overall = pd.DataFrame([metric_row("overall", df)])
    regional = pd.DataFrame([
        metric_row(str(region), group) for region, group in df.groupby("region")
    ])
    overall.to_csv(OUTPUT_DIR / "overall_metrics.csv", index=False)
    regional.to_csv(OUTPUT_DIR / "regional_metrics.csv", index=False)
    df.sort_values("absolute_error", ascending=False).head(100).to_csv(
        OUTPUT_DIR / "worst_100_predictions.csv", index=False
    )
    pd.DataFrame([{
        "records": len(df),
        "overpredictions": int((df.residual > 0).sum()),
        "underpredictions": int((df.residual < 0).sum()),
        "exact_predictions": int((df.residual == 0).sum()),
        "mean_signed_error": df.residual.mean(),
        "median_absolute_error": df.absolute_error.median(),
        "p90_absolute_error": df.absolute_error.quantile(0.90),
        "p95_absolute_error": df.absolute_error.quantile(0.95),
        "maximum_absolute_error": df.absolute_error.max(),
    }]).to_csv(OUTPUT_DIR / "error_distribution_summary.csv", index=False)

    for column in ["region", "fuel_type", "vehicle_class", "model_year"]:
        if column in df:
            grouped_metrics(df, column).to_csv(OUTPUT_DIR / f"error_by_{column}.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 6))
    for region, group in df.groupby("region"):
        ax.scatter(group[ACTUAL], group[PREDICTED], s=12, alpha=0.45, label=region)
    bounds = [min(df[ACTUAL].min(), df[PREDICTED].min()), max(df[ACTUAL].max(), df[PREDICTED].max())]
    ax.plot(bounds, bounds, "k--", linewidth=1)
    ax.set(xlabel="Actual fuel efficiency (US MPG)", ylabel="Predicted fuel efficiency (US MPG)", title="Enhanced Random Forest: actual vs predicted")
    ax.legend(title="Region")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "actual_vs_predicted.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(df.residual, bins=40, color="#3977a8", edgecolor="white")
    axes[0].axvline(0, color="black", linestyle="--", linewidth=1)
    axes[0].set(title="Residual distribution", xlabel="Prediction − actual (US MPG)", ylabel="Records")
    axes[1].scatter(df[PREDICTED], df.residual, s=12, alpha=0.35)
    axes[1].axhline(0, color="black", linestyle="--", linewidth=1)
    axes[1].set(title="Residuals by predicted value", xlabel="Predicted US MPG", ylabel="Prediction − actual (US MPG)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "residual_diagnostics.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    regional.set_index("group")["MAE"].plot.bar(ax=ax, color="#3977a8")
    ax.set(title="Mean absolute error by region", xlabel="Region", ylabel="MAE (US MPG)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "regional_mae.png", dpi=160)
    plt.close(fig)

    yearly = grouped_metrics(df, "model_year").sort_values("group")
    if not yearly.empty:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(pd.to_numeric(yearly["group"]), yearly["MAE"], marker="o", markersize=3)
        ax.set(title="Mean absolute error by model year (n ≥ 10)", xlabel="Model year", ylabel="MAE (US MPG)")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "mae_by_model_year.png", dpi=160)
        plt.close(fig)

    importance_path = ROOT / "outputs/global/enhanced_experiment/permutation_importance.csv"
    if importance_path.is_file():
        importance = pd.read_csv(importance_path).sort_values("mae_increase_mean").tail(10)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(importance["feature"], importance["mae_increase_mean"], color="#3977a8")
        ax.set(title="Enhanced model permutation importance", xlabel="Increase in MAE after permutation (US MPG)", ylabel="Input feature")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "permutation_feature_importance.png", dpi=160)
        plt.close(fig)

    print("Enhanced Random Forest error analysis completed.")
    print(overall.round(4).to_string(index=False))
    print("\nRegional metrics:")
    print(regional.round(4).to_string(index=False))
    print(f"\nReports saved: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
