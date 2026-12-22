
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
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
OUTPUT_DIR = BASE_DIR / "outputs" / "global"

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

    df = pd.read_csv(DATA_PATH)

    train_df = df[df["Model year"] < TEST_START_YEAR].copy()
    test_df = df[df["Model year"] >= TEST_START_YEAR].copy()

    X_train = train_df[FEATURES]
    X_test = test_df[FEATURES]

    y_train = train_df[TARGET]
    y_test = test_df[TARGET]

    print(f"Training records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")

    return X_train, X_test, y_train, y_test


# --------------------------------------------------
# 4. PREPROCESSING
# --------------------------------------------------

def build_preprocessor():

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("numerical", numerical_pipeline, NUMERICAL_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])


# --------------------------------------------------
# 5. DEFINE MODELS
# --------------------------------------------------

def get_models():

    return {
        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            min_samples_split=5,
            min_samples_leaf=2,
            loss="squared_error",
            random_state=42
        )
    }


# --------------------------------------------------
# 6. EVALUATION
# --------------------------------------------------

def evaluate_model(name, model, X_test, y_test):

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, predictions)

    print(f"\n{name}")
    print("-" * 45)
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
    }, predictions


# --------------------------------------------------
# 7. TRAIN AND COMPARE
# --------------------------------------------------

def main():

    print("=" * 60)
    print("ADVANCED REGRESSION MODEL COMPARISON")
    print("=" * 60)

    X_train, X_test, y_train, y_test = load_data()

    models = get_models()

    results = []
    trained_models = {}

    for name, regressor in models.items():

        print(f"\nTraining {name}...")

        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("regressor", regressor)
        ])

        pipeline.fit(X_train, y_train)

        result, predictions = evaluate_model(
            name,
            pipeline,
            X_test,
            y_test
        )

        results.append(result)
        trained_models[name] = pipeline

        if name == "Random Forest":
            joblib.dump(
                pipeline,
                MODEL_DIR / "random_forest_global.pkl"
            )

        elif name == "Gradient Boosting":
            joblib.dump(
                pipeline,
                MODEL_DIR / "gradient_boosting_global.pkl"
            )

    # Save comparison results

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="R2 Score",
        ascending=False
    )

    results_path = OUTPUT_DIR / "model_comparison.csv"

    results_df.to_csv(results_path, index=False)

    print("\n" + "=" * 60)
    print("FINAL MODEL COMPARISON")
    print("=" * 60)

    print(results_df.to_string(index=False))

    best_model_name = results_df.iloc[0]["Model"]

    print(f"\nBest model: {best_model_name}")

    print(f"\nComparison saved: {results_path}")


if __name__ == "__main__":
    main()
