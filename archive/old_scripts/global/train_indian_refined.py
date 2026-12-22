
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# PROJECT PATHS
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
OUTPUT_DIR = ROOT_DIR / "outputs" / "global" / "india" / "refined"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD DATASET
# ============================================================

print("\nLoading refined Indian dataset...")

df = pd.read_csv(DATASET_PATH)

print(f"Dataset shape: {df.shape}")


# ============================================================
# DEFINE FEATURES AND TARGET
# ============================================================

target = "Mileage (km/L)"

numerical_features = [
    "Model year",
    "Engine size (CC)",
    "Max power (BHP)",
    "Seats",
]

categorical_features = [
    "Make",
    "Fuel type",
    "Transmission",
]

features = numerical_features + categorical_features

X = df[features]
y = df[target]


# ============================================================
# TEMPORAL TRAIN-TEST SPLIT
# ============================================================

print("\nDATASET SPLIT")
print("=" * 65)

train_mask = df["Model year"] < 2018
test_mask = df["Model year"] >= 2018

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

test_records = df.loc[test_mask].copy()

print(f"Training records: {len(X_train)}")
print(f"Testing records : {len(X_test)}")

print(
    f"Training years: "
    f"{df.loc[train_mask, 'Model year'].min()} - "
    f"{df.loc[train_mask, 'Model year'].max()}"
)

print(
    f"Testing years: "
    f"{df.loc[test_mask, 'Model year'].min()} - "
    f"{df.loc[test_mask, 'Model year'].max()}"
)


if X_train.empty or X_test.empty:
    raise ValueError("Training or testing dataset is empty.")


# ============================================================
# PREPROCESSING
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
        ("numerical", numerical_transformer, numerical_features),
        ("categorical", categorical_transformer, categorical_features),
    ]
)


# ============================================================
# BASELINE MODEL
# ============================================================

print("\nTraining baseline model...")

baseline_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", DummyRegressor(strategy="mean")),
    ]
)

baseline_model.fit(X_train, y_train)

baseline_predictions = baseline_model.predict(X_test)


# ============================================================
# RANDOM FOREST MODEL
# ============================================================

print("\nTraining refined Random Forest Regressor...")

random_forest = RandomForestRegressor(
    n_estimators=300,
    max_depth=20,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features=0.8,
    random_state=42,
    n_jobs=-1,
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", random_forest),
    ]
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(name, actual, predicted):

    mae = mean_absolute_error(actual, predicted)
    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    r2 = r2_score(actual, predicted)

    return {
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2,
    }


results = pd.DataFrame(
    [
        evaluate_model(
            "Dummy Baseline",
            y_test,
            baseline_predictions,
        ),
        evaluate_model(
            "Refined Random Forest",
            y_test,
            predictions,
        ),
    ]
)

print("\nREFINED INDIAN MODEL EVALUATION")
print("=" * 75)

print(results.round(4).to_string(index=False))


# ============================================================
# SAVE MODEL
# ============================================================

model_path = MODEL_DIR / "random_forest_indian_refined.pkl"

joblib.dump(model, model_path)


# ============================================================
# SAVE EVALUATION
# ============================================================

results.to_csv(
    OUTPUT_DIR / "refined_model_evaluation.csv",
    index=False,
)


# ============================================================
# SAVE PREDICTIONS
# ============================================================

prediction_results = test_records.copy()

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
    OUTPUT_DIR / "refined_test_predictions.csv",
    index=False,
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\nMODEL SAVED:")
print(model_path)

print("\nEVALUATION SAVED:")
print(OUTPUT_DIR / "refined_model_evaluation.csv")

print("\nPREDICTIONS SAVED:")
print(OUTPUT_DIR / "refined_test_predictions.csv")

print("\nREFINED MODEL TRAINING COMPLETED SUCCESSFULLY!")
