
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

PREDICTION_PATH = (
    ROOT / "outputs/global/random_forest/test_predictions.csv"
)

OUTPUT_DIR = (
    ROOT / "outputs/global/random_forest/outlier_investigation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLD = 5.0


def summarize(group, column):

    absolute_error = group["absolute_error"]

    return {
        "Records": len(group),
        "Percentage": len(group) / len(predictions) * 100,
        "MAE": absolute_error.mean(),
        "RMSE": np.sqrt(np.mean(group["residual"] ** 2)),
        "High_Error_Count": (absolute_error >= THRESHOLD).sum(),
        "High_Error_Percentage": (
            (absolute_error >= THRESHOLD).mean() * 100
        ),
    }


def grouped_analysis(df, column):

    results = []

    for category, group in df.groupby(column, dropna=False):

        row = summarize(group, column)
        row["Category"] = category
        results.append(row)

    return pd.DataFrame(results).sort_values(
        "MAE",
        ascending=False
    )


def main():

    global predictions

    print("=" * 65)
    print("COMPLETE TEST ERROR DISTRIBUTION ANALYSIS")
    print("=" * 65)

    predictions = pd.read_csv(PREDICTION_PATH)

    predictions["residual"] = (
        predictions["combined_mpg"]
        - predictions["predicted_mpg"]
    )

    predictions["absolute_error"] = (
        predictions["residual"].abs()
    )

    # Regional distribution
    for column, filename in [
        ("region", "complete_error_by_region.csv"),
        ("make", "complete_error_by_make.csv"),
        ("model", "complete_error_by_model.csv"),
    ]:

        results = grouped_analysis(predictions, column)

        results.to_csv(
            OUTPUT_DIR / filename,
            index=False
        )

        print(f"\nERROR ANALYSIS BY {column.upper()}")

        if column == "region":
            print(results.to_string(index=False))
        else:
            print(results.head(15).to_string(index=False))

    # Overall high-error comparison
    high = predictions[
        predictions["absolute_error"] >= THRESHOLD
    ]

    print("\nOVERALL TEST SET")
    print("Total records:", len(predictions))
    print("High-error records:", len(high))
    print(
        "High-error percentage:",
        round(len(high) / len(predictions) * 100, 3),
    )

    print("\nReports saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
