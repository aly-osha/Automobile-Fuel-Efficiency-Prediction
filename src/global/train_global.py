
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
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
# 1. PROJECT PATHS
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
# 2. FEATURE CONFIGURATION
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

TARGET = "combined_mpg_us"

FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

TEST_START_YEAR = 2024


# --------------------------------------------------
# 3. LOAD DATASET
# --------------------------------------------------

def load_data():

    print("Loading Canadian automobile dataset...")

    df = pd.read_csv(DATA_PATH)

    print(f"Dataset shape: {df.shape}")

    return df


# --------------------------------------------------
# 4. TEMPORAL TRAIN-TEST SPLIT
# --------------------------------------------------

def split_data(df):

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

    print("\nTRAIN-TEST SPLIT")
    print("-" * 50)

    print(f"Training records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")

    print(
        f"Training years: "
        f"{train_df['Model year'].min()} - "
        f"{train_df['Model year'].max()}"
    )

    print(
        f"Testing years: "
        f"{test_df['Model year'].min()} - "
        f"{test_df['Model year'].max()}"
    )

    return X_train, X_test, y_train, y_test, test_df


# --------------------------------------------------
# 5. BUILD PREPROCESSING PIPELINE
# --------------------------------------------------

def build_preprocessor():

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

    return preprocessor


# --------------------------------------------------
# 6. EVALUATION FUNCTION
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
    }, predictions


# --------------------------------------------------
# 7. TRAIN AND EVALUATE MODELS
# --------------------------------------------------

def train_models(X_train, X_test, y_train, y_test):

    preprocessor = build_preprocessor()

    # Baseline model: predicts the training-set mean
    dummy_model = DummyRegressor(strategy="mean")

    dummy_model.fit(X_train, y_train)

    dummy_results, _ = evaluate_model(
        "Dummy Regression Baseline",
        dummy_model,
        X_test,
        y_test
    )

    # Multiple Linear Regression
    regression_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression())
        ]
    )

    print("\nTraining Linear Regression...")

    regression_pipeline.fit(X_train, y_train)

    regression_results, predictions = evaluate_model(
        "Multiple Linear Regression",
        regression_pipeline,
        X_test,
        y_test
    )

    return (
        regression_pipeline,
        dummy_results,
        regression_results,
        predictions
    )


# --------------------------------------------------
# 8. SAVE RESULTS
# --------------------------------------------------

def save_results(
    model,
    dummy_results,
    regression_results,
    test_df,
    y_test,
    predictions
):

    model_path = MODEL_DIR / "linear_regression_global.pkl"

    joblib.dump(model, model_path)

    metrics_df = pd.DataFrame(
        [dummy_results, regression_results]
    )

    metrics_path = OUTPUT_DIR / "model_evaluation.csv"

    metrics_df.to_csv(metrics_path, index=False)

    prediction_df = pd.DataFrame({
        "Model year": test_df["Model year"].values,
        "Make": test_df["Make"].values,
        "Model": test_df["Model"].values,
        "Actual MPG": y_test.values,
        "Predicted MPG": predictions
    })

    prediction_path = OUTPUT_DIR / "test_predictions.csv"

    prediction_df.to_csv(prediction_path, index=False)

    print("\nFILES SAVED")
    print("-" * 50)

    print(f"Model: {model_path}")
    print(f"Metrics: {metrics_path}")
    print(f"Predictions: {prediction_path}")


# --------------------------------------------------
# 9. MAIN FUNCTION
# --------------------------------------------------

def main():

    print("=" * 60)
    print("GLOBAL AUTOMOBILE FUEL EFFICIENCY MODEL")
    print("=" * 60)

    df = load_data()

    X_train, X_test, y_train, y_test, test_df = split_data(df)

    model, dummy_results, regression_results, predictions = (
        train_models(
            X_train,
            X_test,
            y_train,
            y_test
        )
    )

    save_results(
        model,
        dummy_results,
        regression_results,
        test_df,
        y_test,
        predictions
    )

    print("\n" + "=" * 60)
    print("GLOBAL MODEL TRAINING COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
