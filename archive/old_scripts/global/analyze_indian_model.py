
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    ROOT_DIR
    / "dataset"
    / "india"
    / "processed"
    / "indian_conventional_cleaned.csv"
)

MODEL_PATH = (
    ROOT_DIR
    / "models"
    / "india"
    / "random_forest_indian.pkl"
)

PREDICTIONS_PATH = (
    ROOT_DIR
    / "outputs"
    / "global"
    / "india"
    / "indian_test_predictions.csv"
)

OUTPUT_DIR = ROOT_DIR / "outputs" / "global" / "india" / "error_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

TARGET = "Mileage (km/L)"
TEST_YEAR = 2018

sns.set_theme(style="whitegrid")


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading Indian model and dataset...")

df = pd.read_csv(DATASET_PATH)
model = joblib.load(MODEL_PATH)

predictions = pd.read_csv(PREDICTIONS_PATH)

print(f"Dataset shape: {df.shape}")
print(f"Prediction records: {len(predictions)}")


# ============================================================
# PREPARE TEST DATA
# ============================================================

test_df = df[df["Model year"] >= TEST_YEAR].copy()

if len(test_df) != len(predictions):
    raise ValueError(
        "Test dataset and prediction file have different row counts. "
        "Check the training split and prediction file."
    )

# Use the actual and predicted target values from the saved
# prediction file when available.

actual_candidates = [
    "Actual_Mileage",
    "Actual Mileage",
    "Actual",
    "y_test",
]

predicted_candidates = [
    "Predicted_Mileage",
    "Predicted Mileage",
    "Predicted",
    "y_pred",
]

actual_column = next(
    (column for column in actual_candidates if column in predictions.columns),
    None,
)

predicted_column = next(
    (column for column in predicted_candidates if column in predictions.columns),
    None,
)

if actual_column is None or predicted_column is None:
    raise ValueError(
        "Could not identify actual and predicted mileage columns. "
        f"Available columns: {list(predictions.columns)}"
    )

analysis_df = test_df.reset_index(drop=True).copy()

analysis_df["Actual_Mileage"] = predictions[actual_column].values
analysis_df["Predicted_Mileage"] = predictions[predicted_column].values

analysis_df["Residual"] = (
    analysis_df["Actual_Mileage"]
    - analysis_df["Predicted_Mileage"]
)

analysis_df["Absolute_Error"] = analysis_df["Residual"].abs()

analysis_df["Squared_Error"] = analysis_df["Residual"] ** 2


# ============================================================
# OVERALL MODEL EVALUATION
# ============================================================

actual = analysis_df["Actual_Mileage"]
predicted = analysis_df["Predicted_Mileage"]

mae = mean_absolute_error(actual, predicted)
mse = mean_squared_error(actual, predicted)
rmse = np.sqrt(mse)
r2 = r2_score(actual, predicted)

print("\nINDIAN RANDOM FOREST EVALUATION")
print("=" * 65)

print(f"Test records : {len(analysis_df)}")
print(f"MAE          : {mae:.4f} km/L")
print(f"MSE          : {mse:.4f}")
print(f"RMSE         : {rmse:.4f} km/L")
print(f"R2 Score     : {r2:.4f}")


# ============================================================
# PREDICTION ERROR SUMMARY
# ============================================================

overpredictions = (analysis_df["Residual"] < 0).sum()
underpredictions = (analysis_df["Residual"] > 0).sum()
exact_predictions = (analysis_df["Residual"] == 0).sum()

print("\nPREDICTION ERROR SUMMARY")
print("=" * 65)

print(f"Overpredictions : {overpredictions}")
print(f"Underpredictions: {underpredictions}")
print(f"Exact predictions: {exact_predictions}")

print(
    f"Mean residual   : "
    f"{analysis_df['Residual'].mean():.4f}"
)

print(
    f"Maximum absolute error: "
    f"{analysis_df['Absolute_Error'].max():.4f} km/L"
)


# ============================================================
# ERROR ANALYSIS BY YEAR
# ============================================================

year_analysis = (
    analysis_df.groupby("Model year")
    .agg(
        Records=("Actual_Mileage", "count"),
        MAE=("Absolute_Error", "mean"),
        RMSE=("Squared_Error", lambda x: np.sqrt(x.mean())),
        Mean_Actual=("Actual_Mileage", "mean"),
        Mean_Predicted=("Predicted_Mileage", "mean"),
    )
    .reset_index()
)

print("\nERROR ANALYSIS BY MODEL YEAR")
print("=" * 65)
print(year_analysis.to_string(index=False))

year_analysis.to_csv(
    OUTPUT_DIR / "error_by_year.csv",
    index=False,
)


# ============================================================
# ERROR ANALYSIS BY FUEL TYPE
# ============================================================

fuel_analysis = (
    analysis_df.groupby("Fuel type")
    .agg(
        Records=("Actual_Mileage", "count"),
        MAE=("Absolute_Error", "mean"),
        RMSE=("Squared_Error", lambda x: np.sqrt(x.mean())),
        Mean_Actual=("Actual_Mileage", "mean"),
        Mean_Predicted=("Predicted_Mileage", "mean"),
    )
    .reset_index()
)

print("\nERROR ANALYSIS BY FUEL TYPE")
print("=" * 65)
print(fuel_analysis.to_string(index=False))

fuel_analysis.to_csv(
    OUTPUT_DIR / "error_by_fuel_type.csv",
    index=False,
)


# ============================================================
# ERROR ANALYSIS BY TRANSMISSION
# ============================================================

transmission_analysis = (
    analysis_df.groupby("Transmission")
    .agg(
        Records=("Actual_Mileage", "count"),
        MAE=("Absolute_Error", "mean"),
        RMSE=("Squared_Error", lambda x: np.sqrt(x.mean())),
        Mean_Actual=("Actual_Mileage", "mean"),
        Mean_Predicted=("Predicted_Mileage", "mean"),
    )
    .reset_index()
)

print("\nERROR ANALYSIS BY TRANSMISSION")
print("=" * 65)
print(transmission_analysis.to_string(index=False))

transmission_analysis.to_csv(
    OUTPUT_DIR / "error_by_transmission.csv",
    index=False,
)


# ============================================================
# LARGEST PREDICTION ERRORS
# ============================================================

largest_errors = analysis_df.sort_values(
    by="Absolute_Error",
    ascending=False,
).head(20)

error_columns = [
    column
    for column in [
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
        "Absolute_Error",
    ]
    if column in largest_errors.columns
]

print("\nTOP 20 LARGEST PREDICTION ERRORS")
print("=" * 65)

print(
    largest_errors[error_columns].to_string(index=False)
)

largest_errors[error_columns].to_csv(
    OUTPUT_DIR / "largest_prediction_errors.csv",
    index=False,
)


# ============================================================
# VISUALISATION 1: ACTUAL VS PREDICTED
# ============================================================

plt.figure(figsize=(9, 7))

sns.scatterplot(
    data=analysis_df,
    x="Actual_Mileage",
    y="Predicted_Mileage",
    alpha=0.65,
)

minimum = min(actual.min(), predicted.min())
maximum = max(actual.max(), predicted.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--",
    label="Perfect prediction",
)

plt.title("Indian Model: Actual vs Predicted Mileage")
plt.xlabel("Actual Mileage (km/L)")
plt.ylabel("Predicted Mileage (km/L)")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "actual_vs_predicted.png",
    dpi=300,
)

plt.close()


# ============================================================
# VISUALISATION 2: RESIDUAL DISTRIBUTION
# ============================================================

plt.figure(figsize=(9, 6))

sns.histplot(
    analysis_df["Residual"],
    kde=True,
    bins=30,
)

plt.axvline(0, linestyle="--")

plt.title("Indian Model: Residual Distribution")
plt.xlabel("Residual (Actual - Predicted) km/L")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "residual_distribution.png",
    dpi=300,
)

plt.close()


# ============================================================
# VISUALISATION 3: ABSOLUTE ERROR BY YEAR
# ============================================================

plt.figure(figsize=(9, 6))

sns.barplot(
    data=year_analysis,
    x="Model year",
    y="MAE",
)

plt.title("Prediction MAE by Model Year")
plt.xlabel("Model Year")
plt.ylabel("MAE (km/L)")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "mae_by_year.png",
    dpi=300,
)

plt.close()


# ============================================================
# VISUALISATION 4: MAE BY FUEL TYPE
# ============================================================

plt.figure(figsize=(8, 6))

sns.barplot(
    data=fuel_analysis,
    x="Fuel type",
    y="MAE",
)

plt.title("Prediction MAE by Fuel Type")
plt.xlabel("Fuel Type")
plt.ylabel("MAE (km/L)")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "mae_by_fuel_type.png",
    dpi=300,
)

plt.close()


# ============================================================
# VISUALISATION 5: MAE BY TRANSMISSION
# ============================================================

plt.figure(figsize=(8, 6))

sns.barplot(
    data=transmission_analysis,
    x="Transmission",
    y="MAE",
)

plt.title("Prediction MAE by Transmission")
plt.xlabel("Transmission")
plt.ylabel("MAE (km/L)")
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "mae_by_transmission.png",
    dpi=300,
)

plt.close()


# ============================================================
# VISUALISATION 6: RESIDUALS VS PREDICTED
# ============================================================

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=analysis_df,
    x="Predicted_Mileage",
    y="Residual",
    alpha=0.65,
)

plt.axhline(0, linestyle="--")

plt.title("Residuals vs Predicted Mileage")
plt.xlabel("Predicted Mileage (km/L)")
plt.ylabel("Residual (km/L)")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "residuals_vs_predicted.png",
    dpi=300,
)

plt.close()


# ============================================================
# SAVE COMPLETE ANALYSIS
# ============================================================

analysis_df.to_csv(
    OUTPUT_DIR / "complete_prediction_error_analysis.csv",
    index=False,
)

print("\nANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 65)

print(f"Output directory: {OUTPUT_DIR}")

print("\nGenerated files:")

for file in sorted(OUTPUT_DIR.iterdir()):
    if file.is_file():
        print(f" - {file.name}")
