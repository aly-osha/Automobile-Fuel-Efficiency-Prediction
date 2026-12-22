
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]

MODEL_NAMES = {
    "random_forest": "Random Forest",
    "linear_regression": "Linear Regression",
    "gradient_boosting": "Gradient Boosting",
}

OUTPUT_DIR = ROOT / "outputs/global/model_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_results():

    results = []

    for folder, name in MODEL_NAMES.items():

        path = (
            ROOT
            / "outputs/global"
            / folder
            / "overall_metrics.csv"
        )

        if not path.exists():
            print(f"Missing results: {path}")
            continue

        df = pd.read_csv(path)
        row = df.iloc[0].to_dict()
        row["Algorithm"] = name

        results.append(row)

    if not results:
        raise FileNotFoundError("No model evaluation files found.")

    return pd.DataFrame(results)


def load_regional_results():

    results = []

    for folder, name in MODEL_NAMES.items():

        path = (
            ROOT
            / "outputs/global"
            / folder
            / "regional_metrics.csv"
        )

        if not path.exists():
            continue

        df = pd.read_csv(path)
        df["Algorithm"] = name
        results.append(df)

    return pd.concat(results, ignore_index=True)


def create_charts(comparison):

    metrics = ["MAE", "RMSE", "R2"]

    for metric in metrics:

        plt.figure(figsize=(9, 5))

        plt.bar(
            comparison["Algorithm"],
            comparison[metric],
        )

        plt.title(f"Model Comparison - {metric}")
        plt.ylabel(metric)
        plt.xlabel("Algorithm")
        plt.xticks(rotation=15)
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / f"{metric.lower()}_comparison.png",
            dpi=300,
        )

        plt.close()


def create_regional_chart(regional):

    regions = sorted(regional["Region"].unique())
    algorithms = list(MODEL_NAMES.values())
    values = regional.pivot(
        index="Region",
        columns="Algorithm",
        values="MAE",
    ).reindex(regions)[algorithms]

    fig, ax = plt.subplots(figsize=(9, 5))
    values.plot.bar(ax=ax, width=0.78)
    ax.set(
        title="Regional model comparison - MAE",
        xlabel="Region",
        ylabel="MAE (US MPG)",
    )
    ax.legend(title="Algorithm")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "regional_mae_comparison.png", dpi=300)
    plt.close(fig)


def main():

    print("=" * 60)
    print("UNIFIED REGRESSION MODEL COMPARISON")
    print("=" * 60)

    comparison = load_results()

    comparison = comparison.sort_values(
        by="MAE",
        ascending=True,
    )

    regional = load_regional_results()

    print("\nOVERALL COMPARISON")
    print(comparison.to_string(index=False))

    print("\nREGIONAL COMPARISON")
    print(
        regional[
            ["Algorithm", "Region", "MAE", "RMSE", "R2", "Test_Records"]
        ].to_string(index=False)
    )

    comparison.to_csv(
        OUTPUT_DIR / "overall_model_comparison.csv",
        index=False,
    )

    regional.to_csv(
        OUTPUT_DIR / "regional_model_comparison.csv",
        index=False,
    )

    create_charts(comparison)
    create_regional_chart(regional)

    best = comparison.iloc[0]

    print("\nBEST MODEL BASED ON MAE")
    print(best["Algorithm"])
    print("MAE:", best["MAE"])
    print("RMSE:", best["RMSE"])
    print("R2:", best["R2"])

    print("\nReports saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
