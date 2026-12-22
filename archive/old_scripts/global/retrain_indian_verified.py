
import os
import joblib
import pandas as pd

from sklearn.base import clone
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
    "dataset/india/processed/indian_conventional_verified.csv"
)

OLD_MODEL_PATH = os.path.join(
    ROOT,
    "models/india/random_forest_indian_tuned.pkl"
)

MODEL_DIR = os.path.join(ROOT, "models/india")
OUTPUT_DIR = os.path.join(
    ROOT,
    "outputs/global/india/verified_model"
)

NEW_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "random_forest_indian_verified.pkl"
)

EVALUATION_PATH = os.path.join(
    OUTPUT_DIR,
    "verified_model_evaluation.csv"
)

COMPARISON_PATH = os.path.join(
    OUTPUT_DIR,
    "old_vs_verified_model_comparison.csv"
)

PREDICTIONS_PATH = os.path.join(
    OUTPUT_DIR,
    "verified_model_predictions.csv"
)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 2. LOAD DATA
# ============================================================

print("\nLoading verified Indian dataset...")

df = pd.read_csv(DATA_PATH)

print(f"Dataset records: {len(df)}")

# ============================================================
# 3. LOAD PREVIOUS TUNED MODEL
# ============================================================

print("\nLoading previous tuned Random Forest...")

old_model = joblib.load(OLD_MODEL_PATH)

# Clone the previous pipeline.
# This preserves its preprocessing and tuned RF parameters
# while creating a fresh, unfitted model.

new_model = clone(old_model)

# ============================================================
# 4. TEMPORAL TRAIN-TEST SPLIT
# ============================================================

TARGET = "Mileage (km/L)"

train_df = df[df["Model year"] < 2018].copy()

test_df = df[df["Model year"] >= 2018].copy()

print("\nTemporal split:")
print(f"Training records: {len(train_df)}")
print(f"Testing records: {len(test_df)}")

print("\nTest records by year:")
print(test_df["Model year"].value_counts().sort_index())

# ============================================================
# 5. PREPARE FEATURES AND TARGET
# ============================================================

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]

# ============================================================
# 6. TRAIN VERIFIED MODEL
# ============================================================

print("\nTraining new Random Forest...")

new_model.fit(X_train, y_train)

print("Training completed.")

# ============================================================
# 7. GENERATE PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

# Both models are evaluated on exactly the same test records.

old_predictions = old_model.predict(X_test)
new_predictions = new_model.predict(X_test)

# ============================================================
# 8. EVALUATION FUNCTION
# ============================================================

def evaluate_model(name, actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    mse = mean_squared_error(actual, predicted)

    rmse = mse ** 0.5

    r2 = r2_score(actual, predicted)

    return {
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "Test_Records": len(actual)
    }


old_results = evaluate_model(
    "Previous Tuned Random Forest",
    y_test,
    old_predictions
)

new_results = evaluate_model(
    "Verified Tuned Random Forest",
    y_test,
    new_predictions
)

comparison = pd.DataFrame([
    old_results,
    new_results
])

# ============================================================
# 9. DISPLAY COMPARISON
# ============================================================

print("\n" + "=" * 75)
print("OLD MODEL VS VERIFIED MODEL")
print("=" * 75)

print(comparison.to_string(index=False))

# ============================================================
# 10. CALCULATE IMPROVEMENT
# ============================================================

old_mae = old_results["MAE"]
new_mae = new_results["MAE"]

old_rmse = old_results["RMSE"]
new_rmse = new_results["RMSE"]

mae_change = old_mae - new_mae
rmse_change = old_rmse - new_rmse

print("\n" + "=" * 75)
print("PERFORMANCE CHANGE")
print("=" * 75)

print(f"MAE improvement:  {mae_change:.6f} km/L")
print(f"RMSE improvement: {rmse_change:.6f} km/L")

if mae_change > 0:
    print("MAE: Verified model improved.")
elif mae_change < 0:
    print("MAE: Previous model performed better.")
else:
    print("MAE: Both models performed equally.")

if rmse_change > 0:
    print("RMSE: Verified model improved.")
elif rmse_change < 0:
    print("RMSE: Previous model performed better.")
else:
    print("RMSE: Both models performed equally.")

# ============================================================
# 11. SAVE NEW MODEL
# ============================================================

joblib.dump(new_model, NEW_MODEL_PATH)

print("\nVerified model saved:")
print(NEW_MODEL_PATH)

# ============================================================
# 12. SAVE EVALUATION RESULTS
# ============================================================

new_evaluation = pd.DataFrame([
    new_results
])

new_evaluation.to_csv(
    EVALUATION_PATH,
    index=False
)

comparison.to_csv(
    COMPARISON_PATH,
    index=False
)

# ============================================================
# 13. SAVE PREDICTIONS
# ============================================================

prediction_results = test_df.copy()

prediction_results["Actual_Mileage"] = y_test.values

prediction_results["Previous_Predicted_Mileage"] = (
    old_predictions
)

prediction_results["Verified_Predicted_Mileage"] = (
    new_predictions
)

prediction_results["Previous_Absolute_Error"] = (
    abs(y_test.values - old_predictions)
)

prediction_results["Verified_Absolute_Error"] = (
    abs(y_test.values - new_predictions)
)

prediction_results.to_csv(
    PREDICTIONS_PATH,
    index=False
)

# ============================================================
# 14. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("VERIFIED INDIAN MODEL TRAINING COMPLETED")
print("=" * 75)

print(f"Training records: {len(train_df)}")
print(f"Testing records: {len(test_df)}")

print(f"\nPrevious MAE: {old_mae:.4f} km/L")
print(f"Verified MAE: {new_mae:.4f} km/L")

print(f"\nPrevious RMSE: {old_rmse:.4f} km/L")
print(f"Verified RMSE: {new_rmse:.4f} km/L")

print("\nGenerated files:")
print(f"1. {NEW_MODEL_PATH}")
print(f"2. {EVALUATION_PATH}")
print(f"3. {COMPARISON_PATH}")
print(f"4. {PREDICTIONS_PATH}")

print("\nAll operations completed successfully.")
