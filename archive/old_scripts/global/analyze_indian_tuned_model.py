
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# PATH CONFIGURATION
# ============================================================

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

DATA_PATH = os.path.join(
    ROOT,
    "dataset/india/processed/indian_refined_cleaned.csv"
)

MODEL_PATH = os.path.join(
    ROOT,
    "models/india/random_forest_indian_tuned.pkl"
)

OUTPUT_DIR = os.path.join(
    ROOT,
    "outputs/global/india/tuned_error_analysis"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET = "Mileage (km/L)"
YEAR_COLUMN = "Model year"

# ============================================================
# LOAD DATA AND MODEL
# ============================================================

print("\nLoading Indian dataset and tuned model...")

df = pd.read_csv(DATA_PATH)

model = joblib.load(MODEL_PATH)

# Same temporal test split used during training
test_df = df[df[YEAR_COLUMN] >= 2018].copy()

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]

print(f"Test records: {len(test_df)}")

# ============================================================
# GENERATE PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

y_pred = model.predict(X_test)

results = test_df.copy()

results["Predicted_Mileage"] = y_pred

results["Residual"] = (
    results[TARGET] - results["Predicted_Mileage"]
)

results["Absolute_Error"] = (
    results["Residual"].abs()
)

# ============================================================
# OVERALL MODEL EVALUATION
# ============================================================

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nTUNED MODEL ERROR ANALYSIS")
print("=" * 65)

print(f"MAE      : {mae:.4f} km/L")
print(f"MSE      : {mse:.4f}")
print(f"RMSE     : {rmse:.4f} km/L")
print(f"R2 Score : {r2:.4f}")

over = (results["Residual"] < 0).sum()
under = (results["Residual"] > 0).sum()
exact = (results["Residual"] == 0).sum()

print(f"\nOverpredictions : {over}")
print(f"Underpredictions: {under}")
print(f"Exact predictions: {exact}")

print(
    f"Mean residual   : "
    f"{results['Residual'].mean():.4f} km/L"
)

print(
    f"Maximum absolute error: "
    f"{results['Absolute_Error'].max():.4f} km/L"
)

# ============================================================
# ERROR BY MODEL YEAR
# ============================================================

print("\nERROR BY MODEL YEAR")
print("=" * 65)

year_analysis = results.groupby(YEAR_COLUMN).agg(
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
# ERROR BY FUEL TYPE
# ============================================================

print("\nERROR BY FUEL TYPE")
print("=" * 65)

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
# ERROR BY TRANSMISSION
# ============================================================

print("\nERROR BY TRANSMISSION")
print("=" * 65)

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
# TOP 20 LARGEST PREDICTION ERRORS
# ============================================================

print("\nTOP 20 LARGEST PREDICTION ERRORS")
print("=" * 65)

top_errors = results.nlargest(
    20,
    "Absolute_Error"
)

columns_to_show = [
    "Model",
    "Make",
    YEAR_COLUMN,
    "Fuel type",
    "Transmission",
    TARGET,
    "Predicted_Mileage",
    "Absolute_Error"
]

print(
    top_errors[columns_to_show].to_string(index=False)
)

top_errors.to_csv(
    os.path.join(OUTPUT_DIR, "top_20_prediction_errors.csv"),
    index=False
)

# ============================================================
# SAVE COMPLETE PREDICTION RESULTS
# ============================================================

results.to_csv(
    os.path.join(OUTPUT_DIR, "all_test_predictions.csv"),
    index=False
)

# ============================================================
# RESIDUAL ANALYSIS
# ============================================================

print("\nRESIDUAL STATISTICS")
print("=" * 65)

print(results["Residual"].describe())

# ============================================================
# VISUALIZATIONS
# ============================================================

print("\nGenerating error analysis plots...")

# 1. Actual vs Predicted
plt.figure(figsize=(8, 6))

plt.scatter(
    results[TARGET],
    results["Predicted_Mileage"],
    alpha=0.6
)

minimum = min(
    results[TARGET].min(),
    results["Predicted_Mileage"].min()
)

maximum = max(
    results[TARGET].max(),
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

# 2. Residual distribution
plt.figure(figsize=(8, 6))

sns.histplot(
    results["Residual"],
    kde=True
)

plt.axvline(0, linestyle="--")

plt.xlabel("Residual (km/L)")
plt.title("Residual Distribution")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "residual_distribution.png"),
    dpi=300
)

plt.close()

# 3. Absolute error by model year
plt.figure(figsize=(8, 6))

sns.boxplot(
    data=results,
    x=YEAR_COLUMN,
    y="Absolute_Error"
)

plt.title("Absolute Prediction Error by Model Year")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "error_by_year.png"),
    dpi=300
)

plt.close()

# 4. Absolute error by fuel type
plt.figure(figsize=(8, 6))

sns.boxplot(
    data=results,
    x="Fuel type",
    y="Absolute_Error"
)

plt.title("Absolute Prediction Error by Fuel Type")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "error_by_fuel.png"),
    dpi=300
)

plt.close()

# 5. Absolute error by transmission
plt.figure(figsize=(8, 6))

sns.boxplot(
    data=results,
    x="Transmission",
    y="Absolute_Error"
)

plt.title("Absolute Prediction Error by Transmission")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "error_by_transmission.png"),
    dpi=300
)

plt.close()

# ============================================================
# FEATURE IMPORTANCE
# ============================================================

print("\nExtracting feature importance...")

preprocessor = model.named_steps["preprocessor"]
regressor = model.named_steps["regressor"]

feature_names = preprocessor.get_feature_names_out()

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": regressor.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP 20 IMPORTANT FEATURES")
print("=" * 65)

print(
    importance_df.head(20).to_string(index=False)
)

importance_df.to_csv(
    os.path.join(OUTPUT_DIR, "feature_importance.csv"),
    index=False
)

plt.figure(figsize=(10, 8))

sns.barplot(
    data=importance_df.head(20),
    x="Importance",
    y="Feature"
)

plt.title("Top 20 Feature Importances")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "feature_importance.png"),
    dpi=300
)

plt.close()

# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("TUNED INDIAN MODEL ERROR ANALYSIS COMPLETED")
print("=" * 65)

print(f"\nOutput directory: {OUTPUT_DIR}")

print("\nGenerated files:")
for filename in sorted(os.listdir(OUTPUT_DIR)):
    print(f" - {filename}")
