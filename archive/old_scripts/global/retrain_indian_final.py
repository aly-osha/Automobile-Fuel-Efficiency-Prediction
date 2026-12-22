
import os
import joblib
import numpy as np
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
    "dataset/india/processed/indian_conventional_final.csv"
)

PREVIOUS_MODEL_PATH = os.path.join(
    ROOT,
    "models/india/random_forest_indian_verified.pkl"
)

MODEL_DIR = os.path.join(ROOT, "models/india")

OUTPUT_DIR = os.path.join(
    ROOT,
    "outputs/global/india/final_model"
)

FINAL_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "random_forest_indian_final.pkl"
)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 2. LOAD DATASET AND PREVIOUS MODEL
# ============================================================

print("\nLoading final Indian conventional dataset...")

df = pd.read_csv(DATA_PATH)

print(f"Dataset records: {len(df)}")

print("\nLoading previous verified model...")

previous_model = joblib.load(PREVIOUS_MODEL_PATH)

# Clone preserves the previous pipeline configuration
# while creating a fresh, unfitted estimator.

final_model = clone(previous_model)

# ============================================================
# 3. TEMPORAL TRAIN-TEST SPLIT
# ============================================================

TARGET = "Mileage (km/L)"

train_df = df[df["Model year"] < 2018].copy()
test_df = df[df["Model year"] >= 2018].copy()

print("\n" + "=" * 70)
print("TEMPORAL DATA SPLIT")
print("=" * 70)

print(f"Total records: {len(df)}")
print(f"Training records: {len(train_df)}")
print(f"Testing records: {len(test_df)}")

print("\nTraining records by year:")
print(train_df["Model year"].value_counts().sort_index())

print("\nTesting records by year:")
print(test_df["Model year"].value_counts().sort_index())

# ============================================================
# 4. PREPARE FEATURES AND TARGET
# ============================================================

X_train = train_df.drop(columns=[TARGET])
y_train = train_df[TARGET]

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]

# ============================================================
# 5. TRAIN FINAL RANDOM FOREST
# ============================================================

print("\nTraining final Random Forest model...")

final_model.fit(X_train, y_train)

print("Training completed successfully.")

# ============================================================
# 6. GENERATE PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

previous_predictions = previous_model.predict(X_test)
final_predictions = final_model.predict(X_test)

# ============================================================
# 7. EVALUATION FUNCTION
# ============================================================

def evaluate_model(name, actual, predicted):

    mse = mean_squared_error(actual, predicted)

    return {
        "Model": name,
        "MAE": mean_absolute_error(actual, predicted),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": r2_score(actual, predicted),
        "Test_Records": len(actual)
    }


previous_results = evaluate_model(
    "Previous Verified Random Forest",
    y_test,
    previous_predictions
)

final_results = evaluate_model(
    "Final Conventional Random Forest",
    y_test,
    final_predictions
)

comparison = pd.DataFrame([
    previous_results,
    final_results
])

# ============================================================
# 8. DISPLAY MODEL COMPARISON
# ============================================================

print("\n" + "=" * 75)
print("PREVIOUS VERIFIED MODEL VS FINAL MODEL")
print("=" * 75)

print(comparison.to_string(index=False))

# ============================================================
# 9. PERFORMANCE CHANGE
# ============================================================

mae_change = (
    previous_results["MAE"] - final_results["MAE"]
)

rmse_change = (
    previous_results["RMSE"] - final_results["RMSE"]
)

r2_change = (
    final_results["R2"] - previous_results["R2"]
)

print("\n" + "=" * 75)
print("PERFORMANCE CHANGE")
print("=" * 75)

print(f"MAE improvement: {mae_change:.6f} km/L")
print(f"RMSE improvement: {rmse_change:.6f} km/L")
print(f"R2 improvement: {r2_change:.6f}")

if mae_change > 0:
    print("MAE: Final model improved.")
elif mae_change < 0:
    print("MAE: Previous model performed better.")
else:
    print("MAE: No change.")

if rmse_change > 0:
    print("RMSE: Final model improved.")
elif rmse_change < 0:
    print("RMSE: Previous model performed better.")
else:
    print("RMSE: No change.")

# ============================================================
# 10. SAVE FINAL MODEL
# ============================================================

joblib.dump(final_model, FINAL_MODEL_PATH)

print("\nFinal model saved:")
print(FINAL_MODEL_PATH)

# ============================================================
# 11. SAVE COMPARISON RESULTS
# ============================================================

comparison_path = os.path.join(
    OUTPUT_DIR,
    "previous_vs_final_model_comparison.csv"
)

comparison.to_csv(
    comparison_path,
    index=False
)

# ============================================================
# 12. SAVE FINAL EVALUATION
# ============================================================

evaluation_path = os.path.join(
    OUTPUT_DIR,
    "final_model_evaluation.csv"
)

pd.DataFrame([final_results]).to_csv(
    evaluation_path,
    index=False
)

# ============================================================
# 13. SAVE TEST PREDICTIONS
# ============================================================

prediction_results = test_df.copy()

prediction_results["Actual_Mileage"] = y_test.values

prediction_results["Previous_Predicted_Mileage"] = (
    previous_predictions
)

prediction_results["Final_Predicted_Mileage"] = (
    final_predictions
)

prediction_results["Previous_Absolute_Error"] = (
    np.abs(y_test.values - previous_predictions)
)

prediction_results["Final_Absolute_Error"] = (
    np.abs(y_test.values - final_predictions)
)

predictions_path = os.path.join(
    OUTPUT_DIR,
    "final_model_predictions.csv"
)

prediction_results.to_csv(
    predictions_path,
    index=False
)

# ============================================================
# 14. SAVE DATASET SUMMARY
# ============================================================

dataset_summary = pd.DataFrame([{
    "Dataset_Records": len(df),
    "Training_Records": len(train_df),
    "Testing_Records": len(test_df),
    "Training_Last_Year": train_df["Model year"].max(),
    "Testing_First_Year": test_df["Model year"].min(),
    "Missing_Values": int(df.isnull().sum().sum()),
    "Exact_Duplicates": int(df.duplicated().sum())
}])

dataset_summary.to_csv(
    os.path.join(OUTPUT_DIR, "final_dataset_summary.csv"),
    index=False
)

# ============================================================
# 15. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("FINAL INDIAN MODEL TRAINING COMPLETED")
print("=" * 75)

print(f"Dataset records: {len(df)}")
print(f"Training records: {len(train_df)}")
print(f"Testing records: {len(test_df)}")

print("\nFinal model performance:")
print(f"MAE: {final_results['MAE']:.4f} km/L")
print(f"RMSE: {final_results['RMSE']:.4f} km/L")
print(f"R2: {final_results['R2']:.4f}")

print("\nGenerated files:")
print(FINAL_MODEL_PATH)
print(comparison_path)
print(evaluation_path)
print(predictions_path)

print("\nAll operations completed successfully.")
