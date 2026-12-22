
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "dataset/global/processed/global_model_ready.csv"
MODEL_DIR = ROOT / "models/global"
OUTPUT_DIR = ROOT / "outputs/global/linear_regression"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "model_year",
    "engine_size_l",
    "make",
    "model",
    "transmission",
    "fuel_type",
    "region",
]

NUMERIC = ["model_year", "engine_size_l"]

CATEGORICAL = [
    "make",
    "model",
    "transmission",
    "fuel_type",
    "region",
]

GROUP_COLUMNS = [
    "make",
    "model",
    "model_year",
    "engine_size_l",
    "transmission",
    "fuel_type",
    "region",
]

TARGET = "combined_mpg"
RANDOM_STATE = 42
TEST_SIZE = 0.20


def main():

    print("=" * 60)
    print("UNIFIED LINEAR REGRESSION")
    print("=" * 60)

    df = pd.read_csv(DATA_PATH)

    groups = df[GROUP_COLUMNS].astype(str).agg("|".join, axis=1)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    train_idx, test_idx = next(
        splitter.split(df[FEATURES], df[TARGET], groups)
    )

    train = df.iloc[train_idx].copy()
    test = df.iloc[test_idx].copy()

    overlap = (
        set(groups.iloc[train_idx])
        & set(groups.iloc[test_idx])
    )

    if overlap:
        raise RuntimeError("Configuration overlap detected!")

    print("Training records:", len(train))
    print("Testing records:", len(test))
    print("Configuration overlap:", len(overlap))

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC),
        ("categorical", categorical_pipeline, CATEGORICAL),
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression()),
    ])

    print("\nTraining Linear Regression...")

    model.fit(train[FEATURES], train[TARGET])

    predictions = model.predict(test[FEATURES])

    mse = mean_squared_error(test[TARGET], predictions)

    overall = {
        "MAE": mean_absolute_error(test[TARGET], predictions),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": r2_score(test[TARGET], predictions),
        "Test_Records": len(test),
    }

    print("\nOVERALL RESULTS")
    for key, value in overall.items():
        print(f"{key}: {value}")

    prediction_df = test[
        ["region", "make", "model", "model_year", TARGET]
    ].copy()

    prediction_df["predicted_mpg"] = predictions
    prediction_df["error"] = predictions - test[TARGET].values
    prediction_df["absolute_error"] = prediction_df["error"].abs()

    regional_results = []

    for region, group in prediction_df.groupby("region"):

        mse = mean_squared_error(
            group[TARGET],
            group["predicted_mpg"],
        )

        regional_results.append({
            "Region": region,
            "MAE": mean_absolute_error(
                group[TARGET],
                group["predicted_mpg"],
            ),
            "MSE": mse,
            "RMSE": np.sqrt(mse),
            "R2": r2_score(
                group[TARGET],
                group["predicted_mpg"],
            ),
            "Test_Records": len(group),
        })

    regional = pd.DataFrame(regional_results)

    print("\nREGIONAL RESULTS")
    print(regional.to_string(index=False))

    model_path = MODEL_DIR / "linear_regression_unified.pkl"
    joblib.dump(model, model_path)

    pd.DataFrame([overall]).to_csv(
        OUTPUT_DIR / "overall_metrics.csv",
        index=False,
    )

    regional.to_csv(
        OUTPUT_DIR / "regional_metrics.csv",
        index=False,
    )

    prediction_df.to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False,
    )

    pd.DataFrame([{
        "Training_records": len(train),
        "Testing_records": len(test),
        "Configuration_overlap": len(overlap),
        "Random_state": RANDOM_STATE,
        "Test_size": TEST_SIZE,
    }]).to_csv(
        OUTPUT_DIR / "split_summary.csv",
        index=False,
    )

    print("\nModel saved:", model_path)
    print("Linear Regression completed successfully!")


if __name__ == "__main__":
    main()
