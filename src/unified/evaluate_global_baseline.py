
import os
import warnings

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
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
    "outputs/global/model_evaluation"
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

RANDOM_STATE = 42
TEST_SIZE = 0.20


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("\nLOADING DATASET")

    df = pd.read_csv(DATA_PATH)

    print(f"Dataset shape: {df.shape}")

    return df


# ============================================================
# CREATE PREPROCESSOR
# ============================================================

def create_preprocessor():

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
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
                OneHotEncoder(handle_unknown="ignore")
            )
        ]
    )

    return ColumnTransformer(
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


# ============================================================
# TRAIN AND TEST SPLIT
# ============================================================

def split_data(df):

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    return X_train, X_test, y_train, y_test


# ============================================================
# CHECK VEHICLE CONFIGURATION OVERLAP
# ============================================================

def check_overlap(X_train, X_test):

    print("\nCHECKING TRAIN / TEST VEHICLE OVERLAP")

    # A configuration key identifies the same vehicle
    # specification, without using the target value.

    key_columns = [
        "make",
        "model",
        "model_year",
        "engine_size_l",
        "transmission",
        "fuel_type",
        "region"
    ]

    train_keys = set(
        map(
            tuple,
            X_train[key_columns].itertuples(
                index=False,
                name=None
            )
        )
    )

    test_keys = set(
        map(
            tuple,
            X_test[key_columns].itertuples(
                index=False,
                name=None
            )
        )
    )

    overlapping_keys = train_keys.intersection(test_keys)

    report = pd.DataFrame({
        "metric": [
            "Unique training configurations",
            "Unique testing configurations",
            "Overlapping configurations"
        ],
        "value": [
            len(train_keys),
            len(test_keys),
            len(overlapping_keys)
        ]
    })

    report.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "vehicle_configuration_overlap.csv"
        ),
        index=False
    )

    print(report.to_string(index=False))

    return len(overlapping_keys)


# ============================================================
# REGIONAL EVALUATION
# ============================================================

def evaluate_by_region(
    model,
    X_test,
    y_test
):

    print("\nREGIONAL MODEL EVALUATION")

    predictions = model.predict(X_test)

    results = []
    prediction_records = []

    evaluation_data = X_test.copy()

    evaluation_data["actual_mpg"] = y_test.to_numpy()
    evaluation_data["predicted_mpg"] = predictions

    evaluation_data["absolute_error"] = abs(
        evaluation_data["actual_mpg"]
        - evaluation_data["predicted_mpg"]
    )

    for region in sorted(
        evaluation_data["region"].unique()
    ):

        regional = evaluation_data[
            evaluation_data["region"] == region
        ]

        actual = regional["actual_mpg"]
        predicted = regional["predicted_mpg"]

        results.append({
            "region": region,
            "records": len(regional),
            "MAE": mean_absolute_error(
                actual,
                predicted
            ),
            "MSE": mean_squared_error(
                actual,
                predicted
            ),
            "RMSE": np.sqrt(
                mean_squared_error(
                    actual,
                    predicted
                )
            ),
            "R2": (
                r2_score(actual, predicted)
                if len(actual) >= 2
                else np.nan
            )
        })

    results_df = pd.DataFrame(results).round(4)

    results_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "regional_baseline_metrics.csv"
        ),
        index=False
    )

    evaluation_data.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "baseline_test_predictions.csv"
        ),
        index=False
    )

    print(results_df.to_string(index=False))

    return results_df


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("GLOBAL RANDOM FOREST REGIONAL EVALUATION")
    print("=" * 75)

    df = load_data()

    X_train, X_test, y_train, y_test = split_data(df)

    overlap_count = check_overlap(
        X_train,
        X_test
    )

    print("\nBUILDING MODEL PIPELINE")

    model = Pipeline(
        steps=[
            ("preprocessor", create_preprocessor()),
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

    print("\nTRAINING MODEL")

    model.fit(
        X_train,
        y_train
    )

    results = evaluate_by_region(
        model,
        X_test,
        y_test
    )

    print("\n" + "=" * 75)
    print("REGIONAL EVALUATION COMPLETED")
    print("=" * 75)

    print(
        f"\nOverlapping vehicle configurations: {overlap_count}"
    )

    print(
        f"\nReports saved in:\n{OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()
