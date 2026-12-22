
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = (
    BASE_DIR
    / "dataset"
    / "global"
    / "processed"
    / "canada_conventional_cleaned.csv"
)

MODEL_DIR = BASE_DIR / "models" / "global"
OUTPUT_DIR = BASE_DIR / "outputs" / "global" / "tuning"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. FEATURES
# --------------------------------------------------

NUMERICAL_FEATURES = [
    "Model year",
    "Engine size (L)",
    "Cylinders"
]

CATEGORICAL_FEATURES = [
    "Make",
    "Vehicle class",
    "Transmission",
    "Fuel type"
]

FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

TARGET = "combined_mpg_us"
TEST_START_YEAR = 2024


# --------------------------------------------------
# 3. LOAD AND SPLIT DATA
# --------------------------------------------------

def load_data():

    print("Loading Canadian automobile dataset...")

    df = pd.read_csv(DATA_PATH)

    # Sort chronologically before time-series validation
    df = df.sort_values("Model year").reset_index(drop=True)

    train_df = df[
        df["Model year"] < TEST_START_YEAR
    ].copy()

    test_df = df[
        df["Model year"] >= TEST_START_YEAR
    ].copy()

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]

    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    print(f"\nTraining records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")

    print(
        f"Training years: {train_df['Model year'].min()} - "
        f"{train_df['Model year'].max()}"
    )

    print(
        f"Testing years: {test_df['Model year'].min()} - "
        f"{test_df['Model year'].max()}"
    )

    return X_train, X_test, y_train, y_test


# --------------------------------------------------
# 4. BUILD PREPROCESSING PIPELINE
# --------------------------------------------------

def build_pipeline():

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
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
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        (
            "regressor",
            RandomForestRegressor(
                random_state=42,
                n_jobs=1
            )
        )
    ])

    return pipeline


# --------------------------------------------------
# 5. HYPERPARAMETER SEARCH
# --------------------------------------------------

def tune_model(X_train, y_train):

    pipeline = build_pipeline()

    parameter_grid = {
        "regressor__n_estimators": [
            150, 200, 300, 400
        ],

        "regressor__max_depth": [
            None, 10, 15, 20, 25, 30
        ],

        "regressor__min_samples_split": [
            2, 5, 10
        ],

        "regressor__min_samples_leaf": [
            1, 2, 4
        ],

        "regressor__max_features": [
            0.6, 0.8, 1.0
        ]
    }

    time_cv = TimeSeriesSplit(n_splits=4)

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameter_grid,
        n_iter=20,
        scoring="neg_mean_absolute_error",
        cv=time_cv,
        random_state=42,
        n_jobs=-1,
        verbose=2,
        refit=True,
        return_train_score=True
    )

    print("\nStarting Random Forest hyperparameter tuning...")
    print("This may take several minutes.\n")

    search.fit(X_train, y_train)

    print("\nTUNING COMPLETED")
    print("=" * 60)

    print("\nBest parameters:")

    for parameter, value in search.best_params_.items():
        print(f"{parameter}: {value}")

    print(
        f"\nBest cross-validation MAE: "
        f"{-search.best_score_:.4f} MPG"
    )

    return search


# --------------------------------------------------
# 6. EVALUATE MODEL
# --------------------------------------------------

def evaluate_model(name, model, X_test, y_test):

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    mse = mean_squared_error(y_test, predictions)

    rmse = mse ** 0.5

    r2 = r2_score(y_test, predictions)

    print(f"\n{name}")
    print("-" * 50)

    print(f"MAE:  {mae:.4f}")
    print(f"MSE:  {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")

    return {
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2
    }


# --------------------------------------------------
# 7. SAVE RESULTS
# --------------------------------------------------

def save_results(search, X_test, y_test):

    best_model = search.best_estimator_

    # Save tuned model separately
    model_path = (
        MODEL_DIR / "random_forest_tuned_global.pkl"
    )

    joblib.dump(best_model, model_path)

    # Save all cross-validation results
    cv_results = pd.DataFrame(search.cv_results_)

    cv_path = OUTPUT_DIR / "random_forest_cv_results.csv"

    cv_results.to_csv(cv_path, index=False)

    # Evaluate original and tuned models on untouched test set
    original_model_path = (
        MODEL_DIR / "random_forest_global.pkl"
    )

    original_model = joblib.load(original_model_path)

    original_metrics = evaluate_model(
        "Original Random Forest",
        original_model,
        X_test,
        y_test
    )

    tuned_metrics = evaluate_model(
        "Tuned Random Forest",
        best_model,
        X_test,
        y_test
    )

    comparison = pd.DataFrame([
        original_metrics,
        tuned_metrics
    ])

    comparison_path = (
        OUTPUT_DIR / "tuned_model_comparison.csv"
    )

    comparison.to_csv(comparison_path, index=False)

    print("\nSAVED FILES")
    print("-" * 50)
    print(f"Tuned model: {model_path}")
    print(f"CV results: {cv_path}")
    print(f"Comparison: {comparison_path}")


# --------------------------------------------------
# 8. MAIN
# --------------------------------------------------

def main():

    print("=" * 60)
    print("RANDOM FOREST HYPERPARAMETER TUNING")
    print("=" * 60)

    X_train, X_test, y_train, y_test = load_data()

    search = tune_model(X_train, y_train)

    save_results(search, X_test, y_test)

    print("\n" + "=" * 60)
    print("HYPERPARAMETER TUNING FINISHED")
    print("=" * 60)


if __name__ == "__main__":
    main()
