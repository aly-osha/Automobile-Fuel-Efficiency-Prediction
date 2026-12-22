
import os
import warnings

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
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
    "outputs/global/grouped_evaluation"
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

GROUP_COLUMNS = [
    "make",
    "model",
    "model_year",
    "engine_size_l",
    "transmission",
    "fuel_type",
    "region"
]

TEST_SIZE = 0.20
RANDOM_STATE = 42


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("\nLOADING GLOBAL DATASET")

    df = pd.read_csv(DATA_PATH)

    print(f"Dataset shape: {df.shape}")

    return df


# ============================================================
# CREATE CONFIGURATION GROUPS
# ============================================================

def create_groups(df):

    print("\nCREATING VEHICLE CONFIGURATION GROUPS")

    groups = (
        df.groupby(
            GROUP_COLUMNS,
            dropna=False,
            sort=False
        )
        .ngroup()
    )

    print(f"Total records: {len(df)}")
    print(f"Unique configurations: {groups.nunique()}")

    return groups


# ============================================================
# GROUP-AWARE TRAIN TEST SPLIT
# ============================================================

def split_data(df, groups):

    print("\nPERFORMING GROUP-AWARE SPLIT")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    train_indices, test_indices = next(
        splitter.split(
            df[FEATURES],
            df[TARGET],
            groups=groups
        )
    )

    train_df = df.iloc[train_indices].copy()
    test_df = df.iloc[test_indices].copy()

    train_groups = set(groups.iloc[train_indices])
    test_groups = set(groups.iloc[test_indices])

    overlap = train_groups.intersection(test_groups)

    print(f"Training records: {len(train_df)}")
    print(f"Testing records: {len(test_df)}")
    print(f"Training configurations: {len(train_groups)}")
    print(f"Testing configurations: {len(test_groups)}")
    print(f"Overlapping configurations: {len(overlap)}")

    if overlap:
        raise RuntimeError(
            "Configuration leakage detected!"
        )

    summary = pd.DataFrame({
        "dataset": ["Training", "Testing"],
        "records": [
            len(train_df),
            len(test_df)
        ],
        "unique_configurations": [
            len(train_groups),
            len(test_groups)
        ]
    })

    summary.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "grouped_split_summary.csv"
        ),
        index=False
    )

    return train_df, test_df


# ============================================================
# CREATE MODEL PIPELINE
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
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=200,
                    random_state=RANDOM_STATE,
                    n_jobs=1
                )
            )
        ]
    )

    return model


# ============================================================
# OVERALL EVALUATION
# ============================================================

def evaluate_overall(model, test_df):

    actual = test_df[TARGET]
    predicted = model.predict(
        test_df[FEATURES]
    )

    mse = mean_squared_error(
        actual,
        predicted
    )

    results = pd.DataFrame({
        "metric": [
            "MAE",
            "MSE",
            "RMSE",
            "R2"
        ],
        "value": [
            mean_absolute_error(actual, predicted),
            mse,
            np.sqrt(mse),
            r2_score(actual, predicted)
        ]
    })

    results.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "grouped_overall_metrics.csv"
        ),
        index=False
    )

    print("\nOVERALL GROUPED RESULTS")
    print(results.to_string(index=False))

    return predicted


# ============================================================
# REGIONAL EVALUATION
# ============================================================

def evaluate_regions(test_df, predictions):

    print("\nREGIONAL GROUPED EVALUATION")

    evaluation = test_df.copy()

    evaluation["predicted_mpg"] = predictions
    evaluation["absolute_error"] = abs(
        evaluation[TARGET]
        - evaluation["predicted_mpg"]
    )

    results = []

    for region, group in evaluation.groupby("region"):

        actual = group[TARGET]
        predicted = group["predicted_mpg"]

        results.append({
            "region": region,
            "records": len(group),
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
                if len(group) >= 2
                else np.nan
            )
        })

    results_df = pd.DataFrame(results).round(4)

    results_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "grouped_regional_metrics.csv"
        ),
        index=False
    )

    evaluation.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "grouped_test_predictions.csv"
        ),
        index=False
    )

    print(results_df.to_string(index=False))


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("GROUP-AWARE GLOBAL MODEL EVALUATION")
    print("=" * 75)

    df = load_data()

    groups = create_groups(df)

    train_df, test_df = split_data(
        df,
        groups
    )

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
    print("GROUP-AWARE EVALUATION COMPLETED")
    print("=" * 75)

    print(f"\nReports saved in:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
