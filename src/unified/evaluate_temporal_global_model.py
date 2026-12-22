
import os
import warnings

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

DATA_PATH = os.path.join(
    ROOT,
    "dataset/global/processed/global_model_ready.csv"
)

OUTPUT_DIR = os.path.join(
    ROOT,
    "outputs/global/temporal_evaluation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET = "combined_mpg"

NUMERICAL_FEATURES = [
    "model_year",
    "engine_size_l"
]

CATEGORICAL_FEATURES = [
    "make",
    "model",
    "transmission",
    "fuel_type",
    "region"
]

FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

TRAIN_YEAR_LIMIT = 2018


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("\nLOADING GLOBAL DATASET")

    df = pd.read_csv(DATA_PATH)

    print(f"Dataset shape: {df.shape}")

    return df


# ============================================================
# TEMPORAL SPLIT
# ============================================================

def temporal_split(df):

    print("\nCREATING TEMPORAL TRAIN / TEST SPLIT")

    train_df = df[
        df["model_year"] <= TRAIN_YEAR_LIMIT
    ].copy()

    test_df = df[
        df["model_year"] > TRAIN_YEAR_LIMIT
    ].copy()

    if train_df.empty or test_df.empty:

        raise ValueError(
            "Temporal split produced an empty dataset."
        )

    print(
        f"Training year range: "
        f"{train_df['model_year'].min()} - "
        f"{train_df['model_year'].max()}"
    )

    print(
        f"Testing year range: "
        f"{test_df['model_year'].min()} - "
        f"{test_df['model_year'].max()}"
    )

    print(f"Training records: {len(train_df)}")
    print(f"Testing records: {len(test_df)}")

    summary = pd.DataFrame({
        "dataset": ["Training", "Testing"],
        "records": [
            len(train_df),
            len(test_df)
        ],
        "minimum_year": [
            train_df["model_year"].min(),
            test_df["model_year"].min()
        ],
        "maximum_year": [
            train_df["model_year"].max(),
            test_df["model_year"].max()
        ]
    })

    summary.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "temporal_split_summary.csv"
        ),
        index=False
    )

    return train_df, test_df


# ============================================================
# CREATE MODEL
# ============================================================

def create_model():

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                NUMERICAL_FEATURES
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES
            )
        ]
    )

    model = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor
            ),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=200,
                    random_state=42,
                    n_jobs=1
                )
            )
        ]
    )

    return model


# ============================================================
# EVALUATION
# ============================================================

def calculate_metrics(actual, predicted):

    mse = mean_squared_error(
        actual,
        predicted
    )

    return {
        "records": len(actual),
        "MAE": mean_absolute_error(
            actual,
            predicted
        ),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": (
            r2_score(actual, predicted)
            if len(actual) >= 2
            else np.nan
        )
    }


# ============================================================
# OVERALL EVALUATION
# ============================================================

def evaluate_overall(model, test_df):

    print("\nOVERALL TEMPORAL EVALUATION")

    predictions = model.predict(
        test_df[FEATURES]
    )

    results = calculate_metrics(
        test_df[TARGET],
        predictions
    )

    results_df = pd.DataFrame([
        results
    ])

    results_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "temporal_overall_metrics.csv"
        ),
        index=False
    )

    print(
        results_df.round(4).to_string(index=False)
    )

    return predictions


# ============================================================
# REGIONAL EVALUATION
# ============================================================

def evaluate_regions(test_df, predictions):

    print("\nREGIONAL TEMPORAL EVALUATION")

    evaluation = test_df.copy()

    evaluation["predicted_mpg"] = predictions

    evaluation["absolute_error"] = abs(
        evaluation[TARGET]
        - evaluation["predicted_mpg"]
    )

    results = []

    for region, group in evaluation.groupby("region"):

        metrics = calculate_metrics(
            group[TARGET],
            group["predicted_mpg"]
        )

        metrics["region"] = region

        results.append(metrics)

    results_df = pd.DataFrame(results)

    results_df = results_df[
        [
            "region",
            "records",
            "MAE",
            "MSE",
            "RMSE",
            "R2"
        ]
    ].round(4)

    results_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "temporal_regional_metrics.csv"
        ),
        index=False
    )

    evaluation.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "temporal_test_predictions.csv"
        ),
        index=False
    )

    print(
        results_df.to_string(index=False)
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)

    print(
        "GLOBAL TEMPORAL MODEL EVALUATION"
    )

    print("=" * 75)

    df = load_data()

    train_df, test_df = temporal_split(df)

    model = create_model()

    print("\nTRAINING RANDOM FOREST")

    model.fit(
        train_df[FEATURES],
        train_df[TARGET]
    )

    print("Training completed.")

    predictions = evaluate_overall(
        model,
        test_df
    )

    evaluate_regions(
        test_df,
        predictions
    )

    print("\n" + "=" * 75)

    print(
        "TEMPORAL EVALUATION COMPLETED"
    )

    print("=" * 75)

    print(
        f"\nReports saved in:\n{OUTPUT_DIR}"
    )


if __name__ == "__main__":

    main()
