
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, RandomizedSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "dataset/global/processed/global_model_ready.csv"

MODEL_DIR = ROOT / "models/global"
OUTPUT_DIR = ROOT / "outputs/global/random_forest_tuning"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "model_year", "engine_size_l", "make", "model",
    "transmission", "fuel_type", "region"
]

NUMERIC = ["model_year", "engine_size_l"]

CATEGORICAL = [
    "make", "model", "transmission", "fuel_type", "region"
]

GROUP_COLUMNS = [
    "make", "model", "model_year", "engine_size_l",
    "transmission", "fuel_type", "region"
]

TARGET = "combined_mpg"
RANDOM_STATE = 42


def main():

    print("=" * 60)
    print("RANDOM FOREST HYPERPARAMETER TUNING")
    print("=" * 60)

    df = pd.read_csv(DATA_PATH).dropna(subset=[TARGET]).copy()

    groups = df[GROUP_COLUMNS].astype(str).agg("|".join, axis=1)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=RANDOM_STATE
    )

    train_idx, test_idx = next(
        splitter.split(df[FEATURES], df[TARGET], groups)
    )

    train = df.iloc[train_idx].copy()
    test = df.iloc[test_idx].copy()

    train_groups = groups.iloc[train_idx]

    print("Training records:", len(train))
    print("Testing records:", len(test))

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC),
        ("categorical", categorical_pipeline, CATEGORICAL)
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            random_state=RANDOM_STATE,
            n_jobs=1
        ))
    ])

    parameter_grid = {
        "regressor__n_estimators": [150, 200, 300, 400],
        "regressor__max_depth": [None, 20, 30, 40],
        "regressor__min_samples_split": [2, 5, 10],
        "regressor__min_samples_leaf": [1, 2, 4],
        "regressor__max_features": [0.7, 1.0]
    }

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameter_grid,
        n_iter=12,
        scoring="neg_mean_absolute_error",
        cv=GroupKFold(n_splits=5),
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=2,
        refit=True
    )

    print("\nStarting hyperparameter search...")

    search.fit(
        train[FEATURES],
        train[TARGET],
        groups=train_groups
    )

    print("\nBEST PARAMETERS")
    print(search.best_params_)

    print("\nBEST CROSS-VALIDATION MAE")
    print(-search.best_score_)

    best_model = search.best_estimator_

    predictions = best_model.predict(test[FEATURES])

    mse = mean_squared_error(test[TARGET], predictions)

    overall = {
        "MAE": mean_absolute_error(test[TARGET], predictions),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": r2_score(test[TARGET], predictions),
        "Test_Records": len(test)
    }

    print("\nTUNED MODEL TEST RESULTS")

    for metric, value in overall.items():
        print(f"{metric}: {value}")

    joblib.dump(
        best_model,
        MODEL_DIR / "random_forest_tuned.pkl"
    )

    pd.DataFrame([overall]).to_csv(
        OUTPUT_DIR / "overall_metrics.csv",
        index=False
    )

    pd.DataFrame([search.best_params_]).to_csv(
        OUTPUT_DIR / "best_parameters.csv",
        index=False
    )

    pd.DataFrame(search.cv_results_).to_csv(
        OUTPUT_DIR / "search_results.csv",
        index=False
    )

    print("\nTuned model saved successfully.")
    print("Tuning reports saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
