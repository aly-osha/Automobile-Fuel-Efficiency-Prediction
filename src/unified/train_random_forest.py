
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT_DIR
    / "dataset"
    / "global"
    / "processed"
    / "global_model_ready.csv"
)

MODEL_DIR = ROOT_DIR / "models" / "global"
OUTPUT_DIR = ROOT_DIR / "outputs" / "global" / "random_forest"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "random_forest_unified.pkl"

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_ESTIMATORS = 200


# ============================================================
# FEATURES
# ============================================================

NUMERIC_FEATURES = [
    "model_year",
    "engine_size_l",
]

CATEGORICAL_FEATURES = [
    "make",
    "model",
    "transmission",
    "fuel_type",
    "region",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "combined_mpg"

GROUP_COLUMNS = [
    "make",
    "model",
    "model_year",
    "engine_size_l",
    "transmission",
    "fuel_type",
    "region",
]


# ============================================================
# EVALUATION FUNCTION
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
# LOAD DATA
# ============================================================

def load_dataset():

    print("\nLoading global dataset...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = FEATURES + [TARGET] + GROUP_COLUMNS

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df = df.dropna(subset=[TARGET]).copy()

    print("Dataset shape:", df.shape)
    print("\nRegional distribution:")
    print(df["region"].value_counts())

    return df


# ============================================================
# GROUPED TRAIN-TEST SPLIT
# ============================================================

def split_dataset(df):

    print("\nCreating grouped train-test split...")

    # Rows with the same vehicle configuration stay together.
    groups = df[GROUP_COLUMNS].astype(str).agg("|".join, axis=1)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    train_idx, test_idx = next(
        splitter.split(df[FEATURES], df[TARGET], groups=groups)
    )

    train_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()

    train_groups = set(groups.iloc[train_idx])
    test_groups = set(groups.iloc[test_idx])

    overlap = train_groups.intersection(test_groups)

    if overlap:
        raise RuntimeError(
            f"Group leakage detected: {len(overlap)} overlapping groups."
        )

    print("Training records:", len(train_df))
    print("Testing records:", len(test_df))
    print("Training configurations:", len(train_groups))
    print("Testing configurations:", len(test_groups))
    print("Configuration overlap:", len(overlap))

    return train_df, test_df


# ============================================================
# BUILD MODEL PIPELINE
# ============================================================

def build_pipeline():

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    regressor = RandomForestRegressor(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        n_jobs=1,
        max_features=1.0,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor),
        ]
    )

    return pipeline


# ============================================================
# EVALUATE MODEL
# ============================================================

def evaluate_model(model, test_df):

    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    predictions = model.predict(X_test)

    overall_metrics = calculate_metrics(
        y_test,
        predictions,
    )

    print("\nOVERALL TEST RESULTS")
    print("-" * 45)

    for metric, value in overall_metrics.items():
        print(f"{metric}: {value}")

    # Regional evaluation
    prediction_df = test_df[
        ["region", "make", "model", "model_year", TARGET]
    ].copy()

    prediction_df["predicted_mpg"] = predictions
    prediction_df["error"] = (
        prediction_df["predicted_mpg"]
        - prediction_df[TARGET]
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

    regional_metrics = pd.DataFrame(regional_results)

    print("\nREGIONAL TEST RESULTS")
    print("-" * 65)
    print(regional_metrics.to_string(index=False))

    return overall_metrics, regional_metrics, prediction_df


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

def save_feature_importance(model):

    preprocessor = model.named_steps["preprocessor"]
    regressor = model.named_steps["regressor"]

    feature_names = preprocessor.get_feature_names_out()
    importances = regressor.feature_importances_

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances,
    })

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=False,
    )

    importance_df.to_csv(
        OUTPUT_DIR / "encoded_feature_importance.csv",
        index=False,
    )

    # Aggregate encoded features into their original feature groups.
    aggregated = {}

    for feature, importance in zip(
        feature_names,
        importances,
    ):

        original_name = feature.split("__", 1)[0]

        aggregated[original_name] = (
            aggregated.get(original_name, 0) + importance
        )

    aggregated_df = pd.DataFrame(
        [
            {
                "Feature": name,
                "Importance": value,
            }
            for name, value in aggregated.items()
        ]
    ).sort_values("Importance", ascending=False)

    aggregated_df.to_csv(
        OUTPUT_DIR / "aggregated_feature_importance.csv",
        index=False,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("UNIFIED RANDOM FOREST REGRESSION")
    print("=" * 65)

    df = load_dataset()

    train_df, test_df = split_dataset(df)

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]

    print("\nBuilding Random Forest pipeline...")

    model = build_pipeline()

    print("Training model...")
    model.fit(X_train, y_train)

    print("\nTraining completed.")

    overall, regional, predictions = evaluate_model(
        model,
        test_df,
    )

    # Save model
    joblib.dump(model, MODEL_PATH)

    print(f"\nModel saved: {MODEL_PATH}")

    # Save evaluation results
    pd.DataFrame([overall]).to_csv(
        OUTPUT_DIR / "overall_metrics.csv",
        index=False,
    )

    regional.to_csv(
        OUTPUT_DIR / "regional_metrics.csv",
        index=False,
    )

    predictions.to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False,
    )

    # Save split information
    split_summary = pd.DataFrame([
        {
            "Training_records": len(train_df),
            "Testing_records": len(test_df),
            "Training_year_min": train_df["model_year"].min(),
            "Training_year_max": train_df["model_year"].max(),
            "Testing_year_min": test_df["model_year"].min(),
            "Testing_year_max": test_df["model_year"].max(),
            "Random_state": RANDOM_STATE,
            "Test_size": TEST_SIZE,
        }
    ])

    split_summary.to_csv(
        OUTPUT_DIR / "split_summary.csv",
        index=False,
    )

    save_feature_importance(model)

    print("\n" + "=" * 65)
    print("RANDOM FOREST IMPLEMENTATION COMPLETED")
    print("=" * 65)

    print("\nSaved outputs:")
    print("1. Trained model")
    print("2. Overall metrics")
    print("3. Regional metrics")
    print("4. Test predictions")
    print("5. Split summary")
    print("6. Feature importance")


if __name__ == "__main__":
    main()
