
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "dataset/global/processed/global_model_ready.csv"
MODEL_DIR = ROOT / "models/global"
OUTPUT_DIR = ROOT / "outputs/global/gradient_boosting"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "gradient_boosting_unified.pkl"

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


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):

    mse = mean_squared_error(y_true, y_pred)

    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": r2_score(y_true, y_pred),
        "Test_Records": len(y_true),
    }


# ============================================================
# LOAD AND SPLIT DATA
# ============================================================

def load_and_split():

    print("\nLoading dataset...")

    df = pd.read_csv(DATA_PATH)

    df = df.dropna(subset=[TARGET]).copy()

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

    print("Dataset shape:", df.shape)
    print("Training records:", len(train))
    print("Testing records:", len(test))
    print("Configuration overlap:", len(overlap))

    return train, test


# ============================================================
# BUILD GRADIENT BOOSTING PIPELINE
# ============================================================

def build_pipeline():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=10,
                max_categories=100,
                sparse_output=False,
            ),
        ),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC),
        ("categorical", categorical_pipeline, CATEGORICAL),
    ])

    regressor = GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        min_samples_split=5,
        min_samples_leaf=3,
        loss="squared_error",
        random_state=RANDOM_STATE,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", regressor),
    ])


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("UNIFIED GRADIENT BOOSTING REGRESSION")
    print("=" * 65)

    train, test = load_and_split()

    print("\nBuilding Gradient Boosting pipeline...")

    model = build_pipeline()

    print("Training model...")

    model.fit(
        train[FEATURES],
        train[TARGET],
    )

    print("\nTraining completed.")

    predictions = model.predict(test[FEATURES])

    overall = calculate_metrics(
        test[TARGET],
        predictions,
    )

    print("\nOVERALL RESULTS")
    print("-" * 45)

    for metric, value in overall.items():
        print(f"{metric}: {value}")

    prediction_df = test[
        ["region", "make", "model", "model_year", TARGET]
    ].copy()

    prediction_df["predicted_mpg"] = predictions
    prediction_df["error"] = (
        predictions - prediction_df[TARGET]
    )
    prediction_df["absolute_error"] = (
        prediction_df["error"].abs()
    )

    regional_results = []

    for region, group in prediction_df.groupby("region"):

        metrics = calculate_metrics(
            group[TARGET],
            group["predicted_mpg"],
        )

        metrics["Region"] = region
        regional_results.append(metrics)

    regional = pd.DataFrame(regional_results)

    print("\nREGIONAL RESULTS")
    print("-" * 65)
    print(regional.to_string(index=False))

    # Save trained model
    joblib.dump(model, MODEL_PATH)

    # Save evaluation reports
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
        "Configuration_overlap": 0,
        "Random_state": RANDOM_STATE,
        "Test_size": TEST_SIZE,
        "N_estimators": 150,
        "Learning_rate": 0.05,
        "Max_depth": 3,
    }]).to_csv(
        OUTPUT_DIR / "split_summary.csv",
        index=False,
    )

    print("\nModel saved:", MODEL_PATH)

    print("\n" + "=" * 65)
    print("GRADIENT BOOSTING COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
