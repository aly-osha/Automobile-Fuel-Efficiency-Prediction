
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
from sklearn.model_selection import (
    RandomizedSearchCV,
    TimeSeriesSplit,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    ROOT_DIR
    / "dataset"
    / "india"
    / "processed"
    / "indian_refined_cleaned.csv"
)

MODEL_DIR = ROOT_DIR / "models" / "india"

OUTPUT_DIR = (
    ROOT_DIR
    / "outputs"
    / "global"
    / "india"
    / "tuning"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\nLoading refined Indian dataset...")

df = pd.read_csv(DATASET_PATH)

print(f"Dataset shape: {df.shape}")


# ============================================================
# 3. DEFINE FEATURES AND TARGET
# ============================================================

TARGET = "Mileage (km/L)"

NUMERICAL_FEATURES = [
    "Model year",
    "Engine size (CC)",
    "Max power (BHP)",
    "Seats",
]

CATEGORICAL_FEATURES = [
    "Make",
    "Fuel type",
    "Transmission",
]

FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

X = df[FEATURES]
y = df[TARGET]


# ============================================================
# 4. TEMPORAL TRAIN-TEST SPLIT
# ============================================================

print("\nDATASET SPLIT")
print("=" * 65)

TRAIN_MASK = df["Model year"] < 2018
TEST_MASK = df["Model year"] >= 2018

X_train = X.loc[TRAIN_MASK]
X_test = X.loc[TEST_MASK]

y_train = y.loc[TRAIN_MASK]
y_test = y.loc[TEST_MASK]

print(f"Training records: {len(X_train)}")
print(f"Testing records : {len(X_test)}")

print(
    f"Training years: "
    f"{df.loc[TRAIN_MASK, 'Model year'].min()} - "
    f"{df.loc[TRAIN_MASK, 'Model year'].max()}"
)

print(
    f"Testing years: "
    f"{df.loc[TEST_MASK, 'Model year'].min()} - "
    f"{df.loc[TEST_MASK, 'Model year'].max()}"
)

if X_train.empty or X_test.empty:
    raise ValueError("Training or testing dataset is empty.")


# ============================================================
# 5. DATA PREPROCESSING
# ============================================================

numerical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore"),
        ),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numerical",
            numerical_transformer,
            NUMERICAL_FEATURES,
        ),
        (
            "categorical",
            categorical_transformer,
            CATEGORICAL_FEATURES,
        ),
    ]
)


# ============================================================
# 6. RANDOM FOREST PIPELINE
# ============================================================

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "regressor",
            RandomForestRegressor(
                random_state=42,
                n_jobs=1,
            ),
        ),
    ]
)


# ============================================================
# 7. HYPERPARAMETER SEARCH SPACE
# ============================================================

parameter_grid = {
    "regressor__n_estimators": [
        200,
        300,
        400,
        500,
    ],

    "regressor__max_depth": [
        10,
        15,
        20,
        25,
        None,
    ],

    "regressor__min_samples_split": [
        2,
        5,
        10,
    ],

    "regressor__min_samples_leaf": [
        1,
        2,
        4,
    ],

    "regressor__max_features": [
        0.5,
        0.7,
        0.8,
        1.0,
    ],
}


# ============================================================
# 8. RANDOMIZED SEARCH WITH TIME SERIES CROSS VALIDATION
# ============================================================

print("\nStarting RandomizedSearchCV...")
print("Candidates: 20")
print("Cross-validation folds: 4")
print("Total model fits: 80")

time_series_cv = TimeSeriesSplit(n_splits=4)

search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=parameter_grid,
    n_iter=20,
    scoring="neg_mean_absolute_error",
    cv=time_series_cv,
    random_state=42,
    n_jobs=-1,
    verbose=2,
    return_train_score=True,
    refit=True,
)

search.fit(X_train, y_train)


# ============================================================
# 9. DISPLAY BEST PARAMETERS
# ============================================================

print("\nBEST HYPERPARAMETERS")
print("=" * 65)

for parameter, value in search.best_params_.items():
    print(f"{parameter}: {value}")

best_cv_mae = -search.best_score_

print(f"\nBest CV MAE: {best_cv_mae:.4f} km/L")


# ============================================================
# 10. EVALUATE TUNED MODEL ON TEST DATA
# ============================================================

print("\nEvaluating tuned model on untouched test data...")

best_model = search.best_estimator_

predictions = best_model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)

mse = mean_squared_error(y_test, predictions)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, predictions)


# ============================================================
# 11. DISPLAY EVALUATION
# ============================================================

print("\nTUNED INDIAN RANDOM FOREST EVALUATION")
print("=" * 65)

print(f"MAE      : {mae:.4f} km/L")
print(f"MSE      : {mse:.4f}")
print(f"RMSE     : {rmse:.4f} km/L")
print(f"R2 Score : {r2:.4f}")


# ============================================================
# 12. SAVE TUNED MODEL
# ============================================================

model_path = (
    MODEL_DIR
    / "random_forest_indian_tuned.pkl"
)

joblib.dump(best_model, model_path)

print(f"\nMODEL SAVED: {model_path}")


# ============================================================
# 13. SAVE EVALUATION METRICS
# ============================================================

evaluation = pd.DataFrame(
    [
        {
            "Model": "Tuned Indian Random Forest",
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "R2 Score": r2,
            "Best_CV_MAE": best_cv_mae,
        }
    ]
)

evaluation.to_csv(
    OUTPUT_DIR / "tuned_model_evaluation.csv",
    index=False,
)


# ============================================================
# 14. SAVE CROSS VALIDATION RESULTS
# ============================================================

search_results = pd.DataFrame(search.cv_results_)

search_results.to_csv(
    OUTPUT_DIR / "randomized_search_results.csv",
    index=False,
)


# ============================================================
# 15. SAVE TEST PREDICTIONS
# ============================================================

prediction_results = df.loc[TEST_MASK].copy()

prediction_results["Actual_Mileage"] = y_test.values

prediction_results["Predicted_Mileage"] = predictions

prediction_results["Residual"] = (
    prediction_results["Actual_Mileage"]
    - prediction_results["Predicted_Mileage"]
)

prediction_results["Absolute_Error"] = (
    prediction_results["Residual"].abs()
)

prediction_results.to_csv(
    OUTPUT_DIR / "tuned_test_predictions.csv",
    index=False,
)


# ============================================================
# 16. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("INDIAN RANDOM FOREST TUNING COMPLETED")
print("=" * 65)

print(f"\nBest CV MAE: {best_cv_mae:.4f} km/L")

print(f"Test MAE: {mae:.4f} km/L")

print(f"Test RMSE: {rmse:.4f} km/L")

print(f"Test R2: {r2:.4f}")

print(f"\nModel: {model_path}")

print(f"Results: {OUTPUT_DIR}")

print("\nGenerated files:")

for file in sorted(OUTPUT_DIR.iterdir()):
    if file.is_file():
        print(f" - {file.name}")
