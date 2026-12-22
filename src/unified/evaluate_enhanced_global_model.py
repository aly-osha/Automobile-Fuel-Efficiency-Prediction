"""Compare enhanced feature sets on one shared, group-aware test split."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.inspection import permutation_importance


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "dataset/global/processed/global_enhanced.csv"
OUTPUT_DIR = ROOT / "outputs/global/enhanced_experiment"
MODEL_DIR = ROOT / "models/global"
RANDOM_STATE = 42
TEST_SIZE = 0.20
TARGET = "combined_mpg"

BASE_NUMERIC = ["model_year", "engine_size_l"]
BASE_CATEGORICAL = ["make", "model", "transmission", "fuel_type", "region"]
FEATURE_SETS = {
    "baseline_common_features": ([], []),
    "india_horsepower_and_seats": (["horsepower", "seats"], []),
    "canada_usa_cylinders_and_class": (["cylinders"], ["vehicle_class"]),
    "all_available_optional_features": (
        ["horsepower", "cylinders", "seats"], ["vehicle_class"]
    ),
}
GROUP_COLUMNS = [
    "make", "model", "model_year", "engine_size_l", "transmission", "fuel_type", "region"
]


def build_model(numeric_features: list[str], categorical_features: list[str]) -> Pipeline:
    numeric = Pipeline([
        # Missing-value indicators make feature availability explicit; availability
        # can be region-linked, so interpret enhanced results with that limitation.
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unavailable")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric, numeric_features),
        ("categorical", categorical, categorical_features),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            # Four feature sets are fitted on the full grouped split; 60 trees
            # keeps the experiment practical while still averaging many trees.
            n_estimators=60,
            random_state=RANDOM_STATE,
            # Single-worker fitting also works in restricted Windows environments
            # where joblib cannot create worker processes or threads.
            n_jobs=1,
            max_features=1.0,
        )),
    ])


def metrics(y_true: pd.Series, predictions: np.ndarray) -> dict[str, float]:
    mse = mean_squared_error(y_true, predictions)
    return {
        "records": int(len(y_true)),
        "MAE": float(mean_absolute_error(y_true, predictions)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, predictions)) if len(y_true) > 1 else np.nan,
    }


def main() -> None:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Run build_enhanced_global_dataset.py first: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    required = set(GROUP_COLUMNS + BASE_NUMERIC + BASE_CATEGORICAL + [TARGET])
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Enhanced dataset is missing columns: {missing}")
    if df[list(required)].isna().any().any():
        raise ValueError("Required baseline/group columns contain missing values")
    if not np.isfinite(df[TARGET].to_numpy(dtype=float)).all() or (df[TARGET] <= 0).any():
        raise ValueError("Target must contain finite positive MPG values")

    groups = df.groupby(GROUP_COLUMNS, dropna=False, sort=False).ngroup()
    split = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_idx, test_idx = next(split.split(df, df[TARGET], groups=groups))
    train_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()
    overlap = set(groups.iloc[train_idx]).intersection(groups.iloc[test_idx])
    if overlap:
        raise RuntimeError(f"Configuration leakage detected: {len(overlap)} groups")

    print("ENHANCED GLOBAL FEATURE EXPERIMENT")
    print(f"Train rows: {len(train_df):,}; test rows: {len(test_df):,}; group overlap: 0")
    print("Test records by region:")
    print(test_df.region.value_counts().to_string())

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    all_metrics = []
    all_predictions = test_df.copy()
    split_report = pd.DataFrame({
        "set": ["train", "test"],
        "records": [len(train_df), len(test_df)],
        "configurations": [groups.iloc[train_idx].nunique(), groups.iloc[test_idx].nunique()],
    })
    split_report.to_csv(OUTPUT_DIR / "split_summary.csv", index=False)

    for experiment, (extra_numeric, extra_categorical) in FEATURE_SETS.items():
        numeric_features = BASE_NUMERIC + extra_numeric
        categorical_features = BASE_CATEGORICAL + extra_categorical
        features = numeric_features + categorical_features
        model = build_model(numeric_features, categorical_features)
        model.fit(train_df[features], train_df[TARGET])
        prediction = model.predict(test_df[features])
        all_predictions[f"predicted_{experiment}"] = prediction

        result = {"experiment": experiment, "features": ", ".join(features), **metrics(test_df[TARGET], prediction)}
        all_metrics.append(result)
        for region, region_test in test_df.groupby("region", sort=True):
            idx = region_test.index
            region_result = {
                "experiment": experiment,
                "region": region,
                **metrics(region_test[TARGET], prediction[test_df.index.get_indexer(idx)]),
            }
            all_metrics.append({"_regional": region_result})
        print(f"{experiment}: MAE={result['MAE']:.4f}, RMSE={result['RMSE']:.4f}, R2={result['R2']:.4f}", flush=True)

        if experiment == "all_available_optional_features":
            joblib.dump(model, MODEL_DIR / "random_forest_enhanced_experiment.pkl")
            importance = model.named_steps["regressor"].feature_importances_
            feature_names = model.named_steps["preprocessor"].get_feature_names_out()
            pd.DataFrame({"feature": feature_names, "importance": importance}).sort_values(
                "importance", ascending=False
            ).to_csv(OUTPUT_DIR / "encoded_feature_importance.csv", index=False)
            permutation = permutation_importance(
                model,
                test_df[features],
                test_df[TARGET],
                scoring="neg_mean_absolute_error",
                n_repeats=3,
                random_state=RANDOM_STATE,
                n_jobs=1,
            )
            pd.DataFrame({
                "feature": features,
                "mae_increase_mean": permutation.importances_mean,
                "mae_increase_std": permutation.importances_std,
            }).sort_values("mae_increase_mean", ascending=False).to_csv(
                OUTPUT_DIR / "permutation_importance.csv", index=False
            )

    overall = pd.DataFrame([row for row in all_metrics if "_regional" not in row])
    regional = pd.DataFrame([row["_regional"] for row in all_metrics if "_regional" in row])
    overall.to_csv(OUTPUT_DIR / "overall_metrics.csv", index=False)
    regional.to_csv(OUTPUT_DIR / "regional_metrics.csv", index=False)
    all_predictions.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)
    print("\nREGIONAL METRICS")
    print(regional.round(4).to_string(index=False))
    print(f"\nReports: {OUTPUT_DIR}")
    print(f"Enhanced model: {MODEL_DIR / 'random_forest_enhanced_experiment.pkl'}")


if __name__ == "__main__":
    main()
