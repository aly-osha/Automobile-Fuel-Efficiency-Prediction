
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error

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

FINAL_MODEL_PATH = os.path.join(
    ROOT,
    "models/india/random_forest_indian_final.pkl"
)

OUTPUT_DIR = os.path.join(
    ROOT,
    "outputs/global/india/final_error_comparison"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 2. LOAD DATA AND MODELS
# ============================================================

print("\nLoading final Indian dataset...")

df = pd.read_csv(DATA_PATH)

print("Loading previous verified model...")
previous_model = joblib.load(PREVIOUS_MODEL_PATH)

print("Loading final conventional model...")
final_model = joblib.load(FINAL_MODEL_PATH)

TARGET = "Mileage (km/L)"

# ============================================================
# 3. CREATE COMMON TEST DATASET
# ============================================================

test_df = df[df["Model year"] >= 2018].copy()

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET].values

print("\nCommon test records:", len(test_df))

# ============================================================
# 4. GENERATE PREDICTIONS
# ============================================================

previous_predictions = previous_model.predict(X_test)
final_predictions = final_model.predict(X_test)

results = test_df.copy()

results["Actual_Mileage"] = y_test

results["Previous_Prediction"] = previous_predictions

results["Final_Prediction"] = final_predictions

results["Previous_Residual"] = (
    results["Actual_Mileage"]
    - results["Previous_Prediction"]
)

results["Final_Residual"] = (
    results["Actual_Mileage"]
    - results["Final_Prediction"]
)

results["Previous_Absolute_Error"] = abs(
    results["Previous_Residual"]
)

results["Final_Absolute_Error"] = abs(
    results["Final_Residual"]
)

results["Error_Change"] = (
    results["Final_Absolute_Error"]
    - results["Previous_Absolute_Error"]
)

# ============================================================
# 5. OVERALL ERROR COMPARISON
# ============================================================

print("\n" + "=" * 75)
print("1. OVERALL ERROR COMPARISON")
print("=" * 75)

previous_mae = mean_absolute_error(
    y_test,
    previous_predictions
)

final_mae = mean_absolute_error(
    y_test,
    final_predictions
)

previous_rmse = np.sqrt(
    mean_squared_error(y_test, previous_predictions)
)

final_rmse = np.sqrt(
    mean_squared_error(y_test, final_predictions)
)

overall = pd.DataFrame([
    {
        "Model": "Previous Verified Model",
        "MAE": previous_mae,
        "RMSE": previous_rmse
    },
    {
        "Model": "Final Conventional Model",
        "MAE": final_mae,
        "RMSE": final_rmse
    }
])

print(overall.to_string(index=False))

overall.to_csv(
    os.path.join(OUTPUT_DIR, "overall_comparison.csv"),
    index=False
)

# ============================================================
# 6. IMPROVED AND WORSE PREDICTIONS
# ============================================================

print("\n" + "=" * 75)
print("2. PREDICTION IMPROVEMENT ANALYSIS")
print("=" * 75)

# A small tolerance avoids treating floating-point noise
# as a meaningful change.

tolerance = 1e-9

improved = (
    results["Error_Change"] < -tolerance
)

worsened = (
    results["Error_Change"] > tolerance
)

unchanged = ~improved & ~worsened

print(f"Improved predictions: {improved.sum()}")
print(f"Worsened predictions: {worsened.sum()}")
print(f"Unchanged predictions: {unchanged.sum()}")

improvement_summary = pd.DataFrame([{
    "Improved": int(improved.sum()),
    "Worsened": int(worsened.sum()),
    "Unchanged": int(unchanged.sum()),
    "Total": len(results)
}])

improvement_summary.to_csv(
    os.path.join(OUTPUT_DIR, "improvement_summary.csv"),
    index=False
)

# ============================================================
# 7. BIGGEST IMPROVEMENTS
# ============================================================

print("\n" + "=" * 75)
print("3. TOP 20 BIGGEST IMPROVEMENTS")
print("=" * 75)

biggest_improvements = results.sort_values(
    "Error_Change",
    ascending=True
).head(20)

columns = [
    "Model",
    "Make",
    "Model year",
    "Fuel type",
    "Transmission",
    "Actual_Mileage",
    "Previous_Prediction",
    "Final_Prediction",
    "Previous_Absolute_Error",
    "Final_Absolute_Error",
    "Error_Change"
]

print(
    biggest_improvements[columns].to_string(index=False)
)

biggest_improvements[columns].to_csv(
    os.path.join(OUTPUT_DIR, "top_20_improvements.csv"),
    index=False
)

# ============================================================
# 8. BIGGEST PERFORMANCE DECLINES
# ============================================================

print("\n" + "=" * 75)
print("4. TOP 20 BIGGEST PERFORMANCE DECLINES")
print("=" * 75)

biggest_declines = results.sort_values(
    "Error_Change",
    ascending=False
).head(20)

print(
    biggest_declines[columns].to_string(index=False)
)

biggest_declines[columns].to_csv(
    os.path.join(OUTPUT_DIR, "top_20_declines.csv"),
    index=False
)

# ============================================================
# 9. ERROR THRESHOLD COMPARISON
# ============================================================

print("\n" + "=" * 75)
print("5. ERROR THRESHOLD COMPARISON")
print("=" * 75)

thresholds = [0.5, 1, 2, 3, 5]

threshold_rows = []

for threshold in thresholds:

    previous_count = (
        results["Previous_Absolute_Error"] > threshold
    ).sum()

    final_count = (
        results["Final_Absolute_Error"] > threshold
    ).sum()

    threshold_rows.append({
        "Error_Threshold_km_L": threshold,
        "Previous_Records_Above": int(previous_count),
        "Final_Records_Above": int(final_count),
        "Change": int(final_count - previous_count)
    })

threshold_comparison = pd.DataFrame(threshold_rows)

print(threshold_comparison.to_string(index=False))

threshold_comparison.to_csv(
    os.path.join(OUTPUT_DIR, "error_threshold_comparison.csv"),
    index=False
)

# ============================================================
# 10. ERROR COMPARISON BY YEAR
# ============================================================

print("\n" + "=" * 75)
print("6. ERROR COMPARISON BY MODEL YEAR")
print("=" * 75)

year_comparison = results.groupby("Model year").agg(
    Records=("Actual_Mileage", "count"),
    Previous_MAE=("Previous_Absolute_Error", "mean"),
    Final_MAE=("Final_Absolute_Error", "mean"),
    Previous_RMSE=(
        "Previous_Residual",
        lambda x: np.sqrt(np.mean(x ** 2))
    ),
    Final_RMSE=(
        "Final_Residual",
        lambda x: np.sqrt(np.mean(x ** 2))
    )
).reset_index()

year_comparison["MAE_Change"] = (
    year_comparison["Final_MAE"]
    - year_comparison["Previous_MAE"]
)

print(year_comparison.to_string(index=False))

year_comparison.to_csv(
    os.path.join(OUTPUT_DIR, "comparison_by_year.csv"),
    index=False
)

# ============================================================
# 11. ERROR COMPARISON BY FUEL
# ============================================================

print("\n" + "=" * 75)
print("7. ERROR COMPARISON BY FUEL TYPE")
print("=" * 75)

fuel_comparison = results.groupby("Fuel type").agg(
    Records=("Actual_Mileage", "count"),
    Previous_MAE=("Previous_Absolute_Error", "mean"),
    Final_MAE=("Final_Absolute_Error", "mean"),
    Previous_RMSE=(
        "Previous_Residual",
        lambda x: np.sqrt(np.mean(x ** 2))
    ),
    Final_RMSE=(
        "Final_Residual",
        lambda x: np.sqrt(np.mean(x ** 2))
    )
).reset_index()

print(fuel_comparison.to_string(index=False))

fuel_comparison.to_csv(
    os.path.join(OUTPUT_DIR, "comparison_by_fuel.csv"),
    index=False
)

# ============================================================
# 12. ERROR COMPARISON BY TRANSMISSION
# ============================================================

print("\n" + "=" * 75)
print("8. ERROR COMPARISON BY TRANSMISSION")
print("=" * 75)

transmission_comparison = results.groupby(
    "Transmission"
).agg(
    Records=("Actual_Mileage", "count"),
    Previous_MAE=("Previous_Absolute_Error", "mean"),
    Final_MAE=("Final_Absolute_Error", "mean"),
    Previous_RMSE=(
        "Previous_Residual",
        lambda x: np.sqrt(np.mean(x ** 2))
    ),
    Final_RMSE=(
        "Final_Residual",
        lambda x: np.sqrt(np.mean(x ** 2))
    )
).reset_index()

print(transmission_comparison.to_string(index=False))

transmission_comparison.to_csv(
    os.path.join(OUTPUT_DIR, "comparison_by_transmission.csv"),
    index=False
)

# ============================================================
# 13. IDENTIFY PREDICTION DIFFERENCES
# ============================================================

print("\n" + "=" * 75)
print("9. PREDICTION DIFFERENCE ANALYSIS")
print("=" * 75)

results["Prediction_Difference"] = (
    results["Final_Prediction"]
    - results["Previous_Prediction"]
)

prediction_difference = pd.DataFrame([{
    "Mean_Prediction_Difference": (
        results["Prediction_Difference"].mean()
    ),
    "Mean_Absolute_Prediction_Difference": (
        results["Prediction_Difference"].abs().mean()
    ),
    "Maximum_Absolute_Prediction_Difference": (
        results["Prediction_Difference"].abs().max()
    ),
    "Identical_Predictions": int(
        np.isclose(
            previous_predictions,
            final_predictions,
            rtol=0,
            atol=1e-12
        ).sum()
    )
}])

print(prediction_difference.to_string(index=False))

prediction_difference.to_csv(
    os.path.join(OUTPUT_DIR, "prediction_difference_summary.csv"),
    index=False
)

# ============================================================
# 14. SAVE COMPLETE COMPARISON
# ============================================================

results.to_csv(
    os.path.join(OUTPUT_DIR, "complete_error_comparison.csv"),
    index=False
)

# ============================================================
# 15. VISUALIZATIONS
# ============================================================

# MAE comparison

plt.figure(figsize=(8, 6))

plt.bar(
    overall["Model"],
    overall["MAE"]
)

plt.ylabel("MAE (km/L)")
plt.title("Previous vs Final Model MAE")
plt.xticks(rotation=10)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "mae_comparison.png"),
    dpi=300
)

plt.close()

# Error comparison by year

x = np.arange(len(year_comparison))
width = 0.35

plt.figure(figsize=(8, 6))

plt.bar(
    x - width / 2,
    year_comparison["Previous_MAE"],
    width,
    label="Previous Model"
)

plt.bar(
    x + width / 2,
    year_comparison["Final_MAE"],
    width,
    label="Final Model"
)

plt.xticks(
    x,
    year_comparison["Model year"].astype(str)
)

plt.xlabel("Model Year")
plt.ylabel("MAE (km/L)")
plt.title("MAE Comparison by Model Year")
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "mae_by_year_comparison.png"),
    dpi=300
)

plt.close()

# Prediction difference distribution

plt.figure(figsize=(8, 6))

plt.hist(
    results["Prediction_Difference"],
    bins=30,
    edgecolor="black"
)

plt.axvline(
    0,
    linestyle="--"
)

plt.xlabel("Final Prediction - Previous Prediction (km/L)")
plt.ylabel("Frequency")
plt.title("Prediction Difference Distribution")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "prediction_difference_distribution.png"),
    dpi=300
)

plt.close()

# ============================================================
# 16. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("FINAL ERROR COMPARISON COMPLETED")
print("=" * 75)

print(f"Test records: {len(results)}")

print(f"Previous MAE: {previous_mae:.6f}")
print(f"Final MAE: {final_mae:.6f}")

print(f"Improved predictions: {improved.sum()}")
print(f"Worsened predictions: {worsened.sum()}")
print(f"Unchanged predictions: {unchanged.sum()}")

print(f"\nOutput directory:\n{OUTPUT_DIR}")

print("\nAll comparison files generated successfully.")
