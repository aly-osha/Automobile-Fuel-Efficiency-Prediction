
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ============================================================
# PATHS
# ============================================================

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

DATA_PATH = os.path.join(
    ROOT,
    "dataset/india/processed/indian_refined_cleaned.csv"
)

ORIGINAL_MODEL_PATH = os.path.join(
    ROOT,
    "models/india/random_forest_indian.pkl"
)

REFINED_MODEL_PATH = os.path.join(
    ROOT,
    "models/india/random_forest_indian_refined.pkl"
)

TUNED_MODEL_PATH = os.path.join(
    ROOT,
    "models/india/random_forest_indian_tuned.pkl"
)

OUTPUT_DIR = os.path.join(
    ROOT,
    "outputs/global/india/model_comparison"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET = "Mileage (km/L)"
YEAR_COLUMN = "Model year"

# ============================================================
# LOAD DATA AND MODELS
# ============================================================

print("\nLoading datasets and models...")

df = pd.read_csv(DATA_PATH)

original_model = joblib.load(ORIGINAL_MODEL_PATH)
refined_model = joblib.load(REFINED_MODEL_PATH)
tuned_model = joblib.load(TUNED_MODEL_PATH)

# ============================================================
# CREATE COMMON TEST POPULATION
# ============================================================

print("\nCreating common test population...")

train_df = df[df[YEAR_COLUMN] < 2018].copy()
test_df = df[df[YEAR_COLUMN] >= 2018].copy()

X_test = test_df.drop(columns=[TARGET])
y_test = test_df[TARGET]

print(f"Common test records: {len(test_df)}")
print(
    f"Test years: {test_df[YEAR_COLUMN].min()} - "
    f"{test_df[YEAR_COLUMN].max()}"
)

# ============================================================
# GENERATE PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

predictions = {
    "Original Random Forest": original_model.predict(X_test),
    "Refined Random Forest": refined_model.predict(X_test),
    "Tuned Random Forest": tuned_model.predict(X_test)
}

# ============================================================
# OVERALL EVALUATION
# ============================================================

print("\nTHREE-MODEL COMPARISON")
print("=" * 85)

comparison_rows = []

for model_name, y_pred in predictions.items():

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    comparison_rows.append({
        "Model": model_name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2
    })

overall_df = pd.DataFrame(comparison_rows)

overall_df = overall_df.sort_values(
    by="MAE"
).reset_index(drop=True)

print(overall_df.to_string(index=False))

overall_df.to_csv(
    os.path.join(OUTPUT_DIR, "three_model_comparison.csv"),
    index=False
)

# ============================================================
# SAVE COMMON TEST PREDICTIONS
# ============================================================

prediction_df = test_df.copy().reset_index(drop=True)

for model_name, y_pred in predictions.items():

    safe_name = model_name.lower().replace(" ", "_")

    prediction_df[f"{safe_name}_prediction"] = y_pred

    prediction_df[f"{safe_name}_absolute_error"] = (
        np.abs(y_test.reset_index(drop=True) - y_pred)
    )

prediction_df.to_csv(
    os.path.join(OUTPUT_DIR, "three_model_predictions.csv"),
    index=False
)

# ============================================================
# GROUP-WISE EVALUATION
# ============================================================

def evaluate_by_group(group_column, output_filename):

    print(f"\nCOMPARISON BY {group_column.upper()}")
    print("=" * 85)

    results = []

    grouped = prediction_df.groupby(group_column)

    for group_value, group_data in grouped:

        actual = group_data[TARGET].to_numpy()

        for model_name in predictions:

            safe_name = model_name.lower().replace(" ", "_")

            predicted = group_data[
                f"{safe_name}_prediction"
            ].to_numpy()

            mae = mean_absolute_error(actual, predicted)
            rmse = np.sqrt(
                mean_squared_error(actual, predicted)
            )

            results.append({
                group_column: group_value,
                "Model": model_name,
                "Records": len(group_data),
                "MAE": mae,
                "RMSE": rmse
            })

    result_df = pd.DataFrame(results)

    print(result_df.to_string(index=False))

    result_df.to_csv(
        os.path.join(OUTPUT_DIR, output_filename),
        index=False
    )


# ============================================================
# RUN GROUP-WISE COMPARISONS
# ============================================================

evaluate_by_group(
    "Model year",
    "three_model_by_year.csv"
)

evaluate_by_group(
    "Fuel type",
    "three_model_by_fuel.csv"
)

evaluate_by_group(
    "Transmission",
    "three_model_by_transmission.csv"
)

# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 85)
print("THREE-MODEL COMPARISON COMPLETED")
print("=" * 85)

print("\nBest model based on MAE:")

best_model = overall_df.iloc[0]

print(f"Model : {best_model['Model']}")
print(f"MAE   : {best_model['MAE']:.4f} km/L")
print(f"RMSE  : {best_model['RMSE']:.4f} km/L")
print(f"R2    : {best_model['R2 Score']:.4f}")

print("\nResults saved to:")
print(OUTPUT_DIR)

print("\nGenerated files:")
print("- three_model_comparison.csv")
print("- three_model_predictions.csv")
print("- three_model_by_year.csv")
print("- three_model_by_fuel.csv")
print("- three_model_by_transmission.csv")
