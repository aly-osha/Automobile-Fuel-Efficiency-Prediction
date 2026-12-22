
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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

MODEL_PATH = os.path.join(
    ROOT,
    "models/india/random_forest_indian_verified.pkl"
)

PREDICTIONS_PATH = os.path.join(
    ROOT,
    "outputs/global/india/verified_model/verified_model_predictions.csv"
)

OUTPUT_DIR = os.path.join(
    ROOT,
    "outputs/global/india/verified_error_analysis"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 2. LOAD DATA AND MODEL
# ============================================================

print("\nLoading verified Indian dataset...")

df = pd.read_csv(DATA_PATH)

print("Loading verified Random Forest model...")

model = joblib.load(MODEL_PATH)

predictions_df = pd.read_csv(PREDICTIONS_PATH)

TARGET = "Mileage (km/L)"

# ============================================================
# 3. PREPARE TEST DATA
# ============================================================

test_df = df[df["Model year"] >= 2018].copy()

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]

# Generate predictions directly from the saved model.
predictions = model.predict(X_test)

results = test_df.copy()

results["Actual_Mileage"] = y_test.values
results["Predicted_Mileage"] = predictions

results["Residual"] = (
    results["Actual_Mileage"]
    - results["Predicted_Mileage"]
)

results["Absolute_Error"] = abs(
    results["Residual"]
)

# ============================================================
# 4. OVERALL MODEL EVALUATION
# ============================================================

mae = mean_absolute_error(
    results["Actual_Mileage"],
    results["Predicted_Mileage"]
)

mse = mean_squared_error(
    results["Actual_Mileage"],
    results["Predicted_Mileage"]
)

rmse = np.sqrt(mse)

r2 = r2_score(
    results["Actual_Mileage"],
    results["Predicted_Mileage"]
)

evaluation = pd.DataFrame([{
    "Test_Records": len(results),
    "MAE": mae,
    "MSE": mse,
    "RMSE": rmse,
    "R2": r2,
    "Mean_Residual": results["Residual"].mean(),
    "Median_Absolute_Error": results["Absolute_Error"].median(),
    "Maximum_Absolute_Error": results["Absolute_Error"].max()
}])

print("\n" + "=" * 70)
print("OVERALL MODEL EVALUATION")
print("=" * 70)

print(evaluation.to_string(index=False))

evaluation.to_csv(
    os.path.join(OUTPUT_DIR, "overall_evaluation.csv"),
    index=False
)

# ============================================================
# 5. OVERPREDICTION AND UNDERPREDICTION
# ============================================================

overpredictions = (
    results["Residual"] < 0
).sum()

underpredictions = (
    results["Residual"] > 0
).sum()

exact_predictions = (
    results["Residual"] == 0
).sum()

print("\n" + "=" * 70)
print("PREDICTION DIRECTION ANALYSIS")
print("=" * 70)

print(f"Overpredictions: {overpredictions}")
print(f"Underpredictions: {underpredictions}")
print(f"Exact predictions: {exact_predictions}")

print(
    f"Mean residual: {results['Residual'].mean():.4f}"
)

direction_summary = pd.DataFrame([{
    "Overpredictions": overpredictions,
    "Underpredictions": underpredictions,
    "Exact_Predictions": exact_predictions,
    "Mean_Residual": results["Residual"].mean()
}])

direction_summary.to_csv(
    os.path.join(OUTPUT_DIR, "prediction_direction.csv"),
    index=False
)

# ============================================================
# 6. ERROR ANALYSIS BY MODEL YEAR
# ============================================================

print("\n" + "=" * 70)
print("ERROR BY MODEL YEAR")
print("=" * 70)

year_analysis = results.groupby("Model year").agg(
    Records=("Absolute_Error", "count"),
    MAE=("Absolute_Error", "mean"),
    RMSE=("Residual", lambda x: np.sqrt(np.mean(x ** 2))),
    Mean_Residual=("Residual", "mean")
).reset_index()

print(year_analysis.to_string(index=False))

year_analysis.to_csv(
    os.path.join(OUTPUT_DIR, "error_by_year.csv"),
    index=False
)

# ============================================================
# 7. ERROR ANALYSIS BY FUEL TYPE
# ============================================================

print("\n" + "=" * 70)
print("ERROR BY FUEL TYPE")
print("=" * 70)

fuel_analysis = results.groupby("Fuel type").agg(
    Records=("Absolute_Error", "count"),
    MAE=("Absolute_Error", "mean"),
    RMSE=("Residual", lambda x: np.sqrt(np.mean(x ** 2))),
    Mean_Residual=("Residual", "mean")
).reset_index()

print(fuel_analysis.to_string(index=False))

fuel_analysis.to_csv(
    os.path.join(OUTPUT_DIR, "error_by_fuel.csv"),
    index=False
)

# ============================================================
# 8. ERROR ANALYSIS BY TRANSMISSION
# ============================================================

print("\n" + "=" * 70)
print("ERROR BY TRANSMISSION")
print("=" * 70)

transmission_analysis = results.groupby("Transmission").agg(
    Records=("Absolute_Error", "count"),
    MAE=("Absolute_Error", "mean"),
    RMSE=("Residual", lambda x: np.sqrt(np.mean(x ** 2))),
    Mean_Residual=("Residual", "mean")
).reset_index()

print(transmission_analysis.to_string(index=False))

transmission_analysis.to_csv(
    os.path.join(OUTPUT_DIR, "error_by_transmission.csv"),
    index=False
)

# ============================================================
# 9. ERROR BY FUEL AND TRANSMISSION
# ============================================================

fuel_transmission = results.groupby(
    ["Fuel type", "Transmission"]
).agg(
    Records=("Absolute_Error", "count"),
    MAE=("Absolute_Error", "mean"),
    RMSE=("Residual", lambda x: np.sqrt(np.mean(x ** 2)))
).reset_index()

fuel_transmission.to_csv(
    os.path.join(OUTPUT_DIR, "error_by_fuel_transmission.csv"),
    index=False
)

# ============================================================
# 10. EXTREME PREDICTION ERRORS
# ============================================================

print("\n" + "=" * 70)
print("TOP 20 PREDICTION ERRORS")
print("=" * 70)

top_errors = results.sort_values(
    "Absolute_Error",
    ascending=False
).head(20)

display_columns = [
    "Model",
    "Make",
    "Model year",
    "Fuel type",
    "Transmission",
    "Engine size (CC)",
    "Max power (BHP)",
    "Actual_Mileage",
    "Predicted_Mileage",
    "Residual",
    "Absolute_Error"
]

print(
    top_errors[display_columns].to_string(index=False)
)

top_errors[display_columns].to_csv(
    os.path.join(OUTPUT_DIR, "top_20_prediction_errors.csv"),
    index=False
)

# ============================================================
# 11. ERROR DISTRIBUTION
# ============================================================

bins = [
    0,
    0.5,
    1,
    2,
    3,
    5,
    float("inf")
]

labels = [
    "0-0.5",
    "0.5-1",
    "1-2",
    "2-3",
    "3-5",
    ">5"
]

results["Error_Category"] = pd.cut(
    results["Absolute_Error"],
    bins=bins,
    labels=labels,
    include_lowest=True,
    right=True
)

error_distribution = (
    results["Error_Category"]
    .value_counts(sort=False)
    .reset_index()
)

error_distribution.columns = [
    "Error_Range",
    "Records"
]

error_distribution["Percentage"] = (
    error_distribution["Records"]
    / len(results)
    * 100
)

print("\n" + "=" * 70)
print("ERROR DISTRIBUTION")
print("=" * 70)

print(error_distribution.to_string(index=False))

error_distribution.to_csv(
    os.path.join(OUTPUT_DIR, "error_distribution.csv"),
    index=False
)


# ============================================================
# 12. FEATURE IMPORTANCE
# ============================================================

print("\n" + "=" * 70)
print("FEATURE IMPORTANCE")
print("=" * 70)

# Display actual pipeline step names.
print("\nPipeline steps:")

for step_name, step_object in model.named_steps.items():
    print(f"{step_name}: {type(step_object).__name__}")

# Find the fitted estimator automatically.
random_forest = None

for step_name, step_object in model.named_steps.items():

    if hasattr(step_object, "feature_importances_"):
        random_forest = step_object
        break

if random_forest is None:
    raise ValueError(
        "Could not find an estimator with feature_importances_."
    )

# Find the fitted preprocessing step.
preprocessor = None

for step_name, step_object in model.named_steps.items():

    if hasattr(step_object, "get_feature_names_out"):
        preprocessor = step_object
        break

if preprocessor is None:
    raise ValueError(
        "Could not find a preprocessor with get_feature_names_out()."
    )

feature_names = preprocessor.get_feature_names_out()

importance = random_forest.feature_importances_

if len(feature_names) != len(importance):
    raise ValueError(
        "Feature names and importance counts do not match."
    )

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    "Importance",
    ascending=False
)

print("\nTop 20 important features:")

print(
    feature_importance.head(20).to_string(index=False)
)

feature_importance.to_csv(
    os.path.join(OUTPUT_DIR, "feature_importance.csv"),
    index=False
)


# ============================================================
# 13. INVESTIGATE HIGH MILEAGE RECORDS
# ============================================================

print("\n" + "=" * 70)
print("HIGH MILEAGE RECORD INVESTIGATION")
print("=" * 70)

high_mileage = df[
    df["Mileage (km/L)"] >= 35
].copy()

print(
    high_mileage[
        [
            "Model",
            "Make",
            "Model year",
            "Fuel type",
            "Transmission",
            "Mileage (km/L)"
        ]
    ].to_string(index=False)
)

high_mileage.to_csv(
    os.path.join(OUTPUT_DIR, "high_mileage_records.csv"),
    index=False
)

# ============================================================
# 14. CREATE VISUALIZATIONS
# ============================================================

# Actual vs predicted

plt.figure(figsize=(8, 6))

plt.scatter(
    results["Actual_Mileage"],
    results["Predicted_Mileage"],
    alpha=0.6
)

minimum = min(
    results["Actual_Mileage"].min(),
    results["Predicted_Mileage"].min()
)

maximum = max(
    results["Actual_Mileage"].max(),
    results["Predicted_Mileage"].max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.xlabel("Actual Mileage (km/L)")
plt.ylabel("Predicted Mileage (km/L)")
plt.title("Actual vs Predicted Mileage")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "actual_vs_predicted.png"),
    dpi=300
)

plt.close()

# Residual distribution

plt.figure(figsize=(8, 6))

plt.hist(
    results["Residual"],
    bins=30,
    edgecolor="black"
)

plt.axvline(
    0,
    linestyle="--"
)

plt.xlabel("Residual (Actual - Predicted)")
plt.ylabel("Frequency")
plt.title("Residual Distribution")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "residual_distribution.png"),
    dpi=300
)

plt.close()

# Absolute error by year

plt.figure(figsize=(8, 6))

plt.bar(
    year_analysis["Model year"].astype(str),
    year_analysis["MAE"]
)

plt.xlabel("Model Year")
plt.ylabel("MAE (km/L)")
plt.title("Prediction Error by Model Year")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "error_by_year.png"),
    dpi=300
)

plt.close()

# Feature importance

top_features = feature_importance.head(15).sort_values(
    "Importance"
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Top 15 Feature Importances")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "feature_importance.png"),
    dpi=300
)

plt.close()

# ============================================================
# 15. SAVE COMPLETE TEST PREDICTIONS
# ============================================================

results.to_csv(
    os.path.join(OUTPUT_DIR, "complete_test_predictions.csv"),
    index=False
)

# ============================================================
# 16. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("VERIFIED INDIAN MODEL ANALYSIS COMPLETED")
print("=" * 70)

print(f"Test records: {len(results)}")
print(f"MAE: {mae:.4f} km/L")
print(f"RMSE: {rmse:.4f} km/L")
print(f"R2: {r2:.4f}")

print(f"\nOutput directory:\n{OUTPUT_DIR}")

print("\nGenerated analysis files successfully.")
