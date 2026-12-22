"""Fit and package the selected common-feature global Random Forest."""

import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "dataset/global/processed/global_model_ready.csv"
EVALUATION_DIR = ROOT / "outputs/global/random_forest"
OUTPUT_DIR = ROOT / "models/final"
MODEL_PATH = OUTPUT_DIR / "automobile_fuel_efficiency_model.pkl"
METADATA_PATH = OUTPUT_DIR / "model_metadata.json"
NUMERIC = ["model_year", "engine_size_l"]
CATEGORICAL = ["make", "model", "transmission", "fuel_type", "region"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "combined_mpg"
RANDOM_STATE = 42


def make_pipeline() -> Pipeline:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric, NUMERIC),
        ("categorical", categorical, CATEGORICAL),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=1,
            max_features=1.0,
        )),
    ])


def main() -> None:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(DATA_PATH)
    df = pd.read_csv(DATA_PATH)
    missing = sorted(set(FEATURES + [TARGET]) - set(df.columns))
    if missing:
        raise ValueError(f"Dataset missing columns: {missing}")
    if df[FEATURES + [TARGET]].isna().any().any():
        raise ValueError("Selected final model data contains missing required fields")
    if (df[TARGET] <= 0).any():
        raise ValueError("Target must be positive")

    model = make_pipeline()
    model.fit(df[FEATURES], df[TARGET])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    overall_path = EVALUATION_DIR / "overall_metrics.csv"
    regional_path = EVALUATION_DIR / "regional_metrics.csv"
    if not overall_path.is_file() or not regional_path.is_file():
        raise FileNotFoundError("Run src/unified/train_random_forest.py to provide holdout metrics first")
    overall = pd.read_csv(overall_path).iloc[0].to_dict()
    regional = pd.read_csv(regional_path).to_dict(orient="records")
    digest = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    metadata = {
        "model_name": "Random Forest Regressor, common-feature global model",
        "model_type": "sklearn.pipeline.Pipeline",
        "features": FEATURES,
        "numeric_features": NUMERIC,
        "categorical_features": CATEGORICAL,
        "target": TARGET,
        "target_unit": "US MPG",
        "training_dataset": str(DATA_PATH.relative_to(ROOT)),
        "training_rows": int(len(df)),
        "training_region_counts": {str(k): int(v) for k, v in df.region.value_counts().items()},
        "dataset_sha256": digest,
        "training_configuration": {
            "n_estimators": 200,
            "max_features": 1.0,
            "random_state": RANDOM_STATE,
            "final_fit": "refit on all model-ready rows after grouped holdout evaluation",
        },
        "evaluation_protocol": {
            "split": "GroupShuffleSplit",
            "test_size": 0.20,
            "random_state": RANDOM_STATE,
            "configuration_overlap": 0,
            "note": "Metrics describe the 20% grouped holdout before the final full-data refit.",
        },
        "holdout_metrics": overall,
        "regional_holdout_metrics": regional,
        "measurement_limitation": (
            "India claimed mileage, Canada NRCan ratings, and USA EPA ratings use different methods; "
            "conversion to US MPG does not make them equivalent."
        ),
    }
    # Compress the category-heavy fitted forest so the deployable bundle is
    # practical to store and transfer; joblib.load reads it transparently.
    joblib.dump({"pipeline": model, "metadata": metadata}, MODEL_PATH, compress=3)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, default=float), encoding="utf-8")
    print(f"Final model saved: {MODEL_PATH}")
    print(f"Metadata saved: {METADATA_PATH}")
    print(f"Fitted on {len(df):,} records; dataset SHA-256: {digest}")
    print("Holdout metrics:", {key: overall[key] for key in ["MAE", "RMSE", "R2", "Test_Records"]})


if __name__ == "__main__":
    main()
