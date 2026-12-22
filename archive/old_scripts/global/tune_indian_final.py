
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

DATA_PATH = os.path.join(
    ROOT,
    "dataset/india/processed/indian_conventional_final.csv"
)

OUTPUT_DIR = os.path.join(
    ROOT,
    "outputs/global/india/final_tuning"
)

MODEL_DIR = os.path.join(ROOT, "models/india")

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "random_forest_indian_final_tuned.pkl"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\nLoading final conventional Indian dataset...")

df = pd.read_csv(DATA_PATH)

print(f"Dataset records: {len(df)}")

TARGET = "Mileage (km/L)"

# ============================================================
# 3. TEMPORAL TRAIN-TEST SPLIT
# ============================================================

train_df = df[df["Model year"] < 2018].copy()
test_df = df[df["Model year"] >= 2018].copy()

# Sort chronologically before time-series cross-validation.
train_df = train_df.sort_values("Model year").reset_index(drop=True)

print("\nTemporal split:")
print(f"Training records: {len(train_df)}")
print(f"Testing records: {len(test_df)}")

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]

# ============================================================
# 4. LOAD PREVIOUS MODEL PIPELINE
# ============================================================

print("\nLoading previous verified pipeline...")

previous_model = joblib.load(
    os.path.join(
        ROOT,
        "models/india/random_forest_indian_verified.pkl"
    )
)

# Retrieve the existing fitted preprocessing configuration.
# The clone preserves pipeline structure without fitted state.

from sklearn.base import clone

base_pipeline = clone(previous_model)

# ============================================================
# 5. DEFINE PARAMETER SEARCH
# ============================================================

parameter_grid = {
    "regressor__n_estimators": [200, 300, 400, 500, 600],
    "regressor__max_depth": [10, 15, 20, 25, 30, None],
    "regressor__min_samples_split": [2, 5, 10],
    "regressor__min_samples_leaf": [1, 2, 4],
    "regressor__max_features": [
        0.5,
        0.7,
        0.8,
        1.0
    ]
}

# ============================================================
# 6. RANDOMIZED SEARCH
# ============================================================

print("\nStarting RandomizedSearchCV...")

time_split = TimeSeriesSplit(n_splits=4)

search = RandomizedSearchCV(
    estimator=base_pipeline,
    param_distributions=parameter_grid,
    n_iter=30,
    scoring="neg_mean_absolute_error",
    cv=time_split,
    random_state=42,
    n_jobs=-1,
    verbose=2,
    return_train_score=True
)

search.fit(X_train, y_train)

# ============================================================
# 7. DISPLAY BEST PARAMETERS
# ============================================================

print("\n" + "=" * 75)
print("BEST HYPERPARAMETERS")
print("=" * 75)

print(search.best_params_)

best_cv_mae = -search.best_score_

print(f"\nBest cross-validation MAE: {best_cv_mae:.6f} km/L")

# ============================================================
# 8. EVALUATE ON HELD-OUT TEST DATA
# ============================================================

best_model = search.best_estimator_

predictions = best_model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, predictions)

print("\n" + "=" * 75)
print("FINAL TUNED MODEL EVALUATION")
print("=" * 75)

print(f"MAE:  {mae:.6f} km/L")
print(f"MSE:  {mse:.6f}")
print(f"RMSE: {rmse:.6f} km/L")
print(f"R2:   {r2:.6f}")

# ============================================================
# 9. SAVE MODEL
# ============================================================

joblib.dump(best_model, MODEL_PATH)

print("\nTuned model saved:")
print(MODEL_PATH)

# ============================================================
# 10. SAVE SEARCH RESULTS
# ============================================================

search_results = pd.DataFrame(search.cv_results_)

search_results = search_results.sort_values(
    "rank_test_score"
)

search_results.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "randomized_search_results.csv"
    ),
    index=False
)

# ============================================================
# 11. SAVE BEST PARAMETERS
# ============================================================

best_parameters = pd.DataFrame([
    {
        "Parameter": key,
        "Value": value
    }
    for key, value in search.best_params_.items()
])

best_parameters.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "best_hyperparameters.csv"
    ),
    index=False
)

# ============================================================
# 12. SAVE EVALUATION
# ============================================================

evaluation = pd.DataFrame([{
    "Dataset_Records": len(df),
    "Training_Records": len(train_df),
    "Testing_Records": len(test_df),
    "CV_MAE": best_cv_mae,
    "Test_MAE": mae,
    "Test_MSE": mse,
    "Test_RMSE": rmse,
    "Test_R2": r2
}])

evaluation.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "final_tuned_model_evaluation.csv"
    ),
    index=False
)

# ============================================================
# 13. SAVE TEST PREDICTIONS
# ============================================================

prediction_results = test_df.copy()

prediction_results["Actual_Mileage"] = y_test.values
prediction_results["Predicted_Mileage"] = predictions

prediction_results["Residual"] = (
    y_test.values - predictions
)

prediction_results["Absolute_Error"] = abs(
    prediction_results["Residual"]
)

prediction_results.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "final_tuned_model_predictions.csv"
    ),
    index=False
)

# ============================================================
# 14. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("FINAL INDIAN HYPERPARAMETER TUNING COMPLETED")
print("=" * 75)

print(f"Dataset records: {len(df)}")
print(f"Training records: {len(train_df)}")
print(f"Testing records: {len(test_df)}")

print(f"Best CV MAE: {best_cv_mae:.4f} km/L")
print(f"Test MAE: {mae:.4f} km/L")
print(f"Test RMSE: {rmse:.4f} km/L")
print(f"Test R2: {r2:.4f}")

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nAll operations completed successfully.")
