
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import mean_absolute_error

# ==================================================
# 1. CONFIGURATION
# ==================================================

DATA_PATH = "dataset/global/processed/canada_conventional_cleaned.csv"

MODEL_PATH = "models/global/random_forest_tuned_global.pkl"

OUTPUT_DIR = "outputs/global/error_analysis"

os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")

# ==================================================
# 2. LOAD DATASET
# ==================================================

print("\nLoading Canadian dataset...")

df = pd.read_csv(DATA_PATH)

numerical_features = [
    "Model year",
    "Engine size (L)",
    "Cylinders"
]

categorical_features = [
    "Make",
    "Vehicle class",
    "Transmission",
    "Fuel type"
]

features = numerical_features + categorical_features

target = "combined_mpg_us"

# Preserve the original temporal test split
train_df = df[df["Model year"] < 2024].copy()
test_df = df[df["Model year"] >= 2024].copy()

X_test = test_df[features]
y_test = test_df[target]

print(f"Training records: {len(train_df)}")
print(f"Testing records: {len(test_df)}")

# ==================================================
# 3. LOAD TUNED MODEL
# ==================================================

print("\nLoading tuned Random Forest...")

model = joblib.load(MODEL_PATH)

# ==================================================
# 4. GENERATE PREDICTIONS
# ==================================================

print("\nGenerating predictions...")

predictions = model.predict(X_test)

results = test_df.copy()

results["Actual MPG"] = y_test.values
results["Predicted MPG"] = predictions

# Positive residual = underprediction
# Negative residual = overprediction

results["Residual"] = (
    results["Actual MPG"] - results["Predicted MPG"]
)

results["Absolute Error"] = results["Residual"].abs()

results["Error Percentage"] = (
    results["Absolute Error"] /
    results["Actual MPG"].replace(0, np.nan)
) * 100

# ==================================================
# 5. SAVE COMPLETE ERROR DATASET
# ==================================================

results.to_csv(
    f"{OUTPUT_DIR}/complete_error_analysis.csv",
    index=False
)

# ==================================================
# 6. ERROR ANALYSIS BY VEHICLE CLASS
# ==================================================

print("\nAnalyzing errors by vehicle class...")

class_analysis = (
    results.groupby("Vehicle class")
    .agg(
        Vehicle_Count=("Absolute Error", "count"),
        MAE=("Absolute Error", "mean"),
        Mean_Residual=("Residual", "mean"),
        RMSE=("Residual", lambda x: np.sqrt(np.mean(x ** 2)))
    )
    .sort_values("MAE", ascending=False)
    .reset_index()
)

class_analysis.to_csv(
    f"{OUTPUT_DIR}/error_by_vehicle_class.csv",
    index=False
)

plt.figure(figsize=(12, 7))

sns.barplot(
    data=class_analysis,
    x="MAE",
    y="Vehicle class"
)

plt.title("Prediction Error by Vehicle Class")
plt.xlabel("Mean Absolute Error (MPG)")
plt.ylabel("Vehicle Class")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/error_by_vehicle_class.png",
    dpi=300
)

plt.close()

# ==================================================
# 7. ERROR ANALYSIS BY FUEL TYPE
# ==================================================

print("\nAnalyzing errors by fuel type...")

fuel_analysis = (
    results.groupby("Fuel type")
    .agg(
        Vehicle_Count=("Absolute Error", "count"),
        MAE=("Absolute Error", "mean"),
        Mean_Residual=("Residual", "mean"),
        RMSE=("Residual", lambda x: np.sqrt(np.mean(x ** 2)))
    )
    .sort_values("MAE", ascending=False)
    .reset_index()
)

fuel_analysis.to_csv(
    f"{OUTPUT_DIR}/error_by_fuel_type.csv",
    index=False
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=fuel_analysis,
    x="Fuel type",
    y="MAE"
)

plt.title("Prediction Error by Fuel Type")
plt.xlabel("Fuel Type")
plt.ylabel("Mean Absolute Error (MPG)")

plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/error_by_fuel_type.png",
    dpi=300
)

plt.close()

# ==================================================
# 8. ERROR ANALYSIS BY MODEL YEAR
# ==================================================

print("\nAnalyzing errors by model year...")

year_analysis = (
    results.groupby("Model year")
    .agg(
        Vehicle_Count=("Absolute Error", "count"),
        MAE=("Absolute Error", "mean"),
        Mean_Residual=("Residual", "mean"),
        RMSE=("Residual", lambda x: np.sqrt(np.mean(x ** 2)))
    )
    .sort_index()
    .reset_index()
)

year_analysis.to_csv(
    f"{OUTPUT_DIR}/error_by_model_year.csv",
    index=False
)

plt.figure(figsize=(10, 6))

sns.lineplot(
    data=year_analysis,
    x="Model year",
    y="MAE",
    marker="o"
)

plt.title("Prediction Error Across Model Years")
plt.xlabel("Model Year")
plt.ylabel("Mean Absolute Error (MPG)")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/error_by_model_year.png",
    dpi=300
)

plt.close()

# ==================================================
# 9. LARGEST PREDICTION ERRORS
# ==================================================

print("\nIdentifying largest prediction errors...")

largest_errors = results.sort_values(
    by="Absolute Error",
    ascending=False
).head(20)

display_columns = [
    "Model year",
    "Make",
    "Model",
    "Vehicle class",
    "Fuel type",
    "Actual MPG",
    "Predicted MPG",
    "Residual",
    "Absolute Error",
    "Error Percentage"
]

largest_errors = largest_errors[display_columns]

largest_errors.to_csv(
    f"{OUTPUT_DIR}/largest_prediction_errors.csv",
    index=False
)

print("\nTOP 20 LARGEST PREDICTION ERRORS")
print(largest_errors.to_string(index=False))

# ==================================================
# 10. PREDICTION BIAS ANALYSIS
# ==================================================

print("\nAnalyzing prediction bias...")

mean_residual = results["Residual"].mean()

overpredictions = (
    results["Residual"] < 0
).sum()

underpredictions = (
    results["Residual"] > 0
).sum()

exact_predictions = (
    results["Residual"] == 0
).sum()

bias_summary = pd.DataFrame({
    "Metric": [
        "Mean Residual",
        "Overpredictions",
        "Underpredictions",
        "Exact Predictions",
        "Total Predictions"
    ],
    "Value": [
        mean_residual,
        overpredictions,
        underpredictions,
        exact_predictions,
        len(results)
    ]
})

bias_summary.to_csv(
    f"{OUTPUT_DIR}/prediction_bias_summary.csv",
    index=False
)

print("\nPREDICTION BIAS SUMMARY")
print(bias_summary.to_string(index=False))

plt.figure(figsize=(9, 6))

bias_counts = pd.DataFrame({
    "Prediction Type": [
        "Overprediction",
        "Underprediction",
        "Exact"
    ],
    "Count": [
        overpredictions,
        underpredictions,
        exact_predictions
    ]
})

sns.barplot(
    data=bias_counts,
    x="Prediction Type",
    y="Count"
)

plt.title("Prediction Bias Distribution")
plt.xlabel("Prediction Type")
plt.ylabel("Number of Predictions")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/prediction_bias_distribution.png",
    dpi=300
)

plt.close()

# ==================================================
# 11. ACTUAL VS PREDICTED ERROR DISTRIBUTION
# ==================================================

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=results,
    x="Actual MPG",
    y="Predicted MPG",
    alpha=0.5
)

minimum = min(
    results["Actual MPG"].min(),
    results["Predicted MPG"].min()
)

maximum = max(
    results["Actual MPG"].max(),
    results["Predicted MPG"].max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.title("Actual vs Predicted MPG: Error Analysis")
plt.xlabel("Actual MPG")
plt.ylabel("Predicted MPG")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/actual_vs_predicted_error_analysis.png",
    dpi=300
)

plt.close()

# ==================================================
# 12. RESIDUAL DISTRIBUTION
# ==================================================

plt.figure(figsize=(10, 6))

sns.histplot(
    data=results,
    x="Residual",
    bins=30,
    kde=True
)

plt.axvline(
    0,
    linestyle="--"
)

plt.title("Residual Distribution")
plt.xlabel("Residual (Actual - Predicted MPG)")
plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/residual_distribution.png",
    dpi=300
)

plt.close()

# ==================================================
# 13. FINAL SUMMARY
# ==================================================

overall_mae = mean_absolute_error(
    results["Actual MPG"],
    results["Predicted MPG"]
)

overall_rmse = np.sqrt(
    np.mean(results["Residual"] ** 2)
)

print("\n" + "=" * 65)
print("ERROR ANALYSIS COMPLETED")
print("=" * 65)

print(f"Total test records: {len(results)}")
print(f"Overall MAE: {overall_mae:.4f} MPG")
print(f"Overall RMSE: {overall_rmse:.4f} MPG")
print(f"Mean residual: {mean_residual:.4f} MPG")

print("\nVehicle class with highest MAE:")
print(class_analysis.iloc[0]["Vehicle class"])

print("\nFuel type with highest MAE:")
print(fuel_analysis.iloc[0]["Fuel type"])

print("\nGenerated files:")

for file in sorted(os.listdir(OUTPUT_DIR)):
    print(f" - {file}")

print("\nAll error analysis outputs saved successfully!")
