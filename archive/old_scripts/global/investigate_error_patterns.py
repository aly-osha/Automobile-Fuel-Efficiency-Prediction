
import os
import re
import joblib
import numpy as np
import pandas as pd

# ==================================================
# 1. CONFIGURATION
# ==================================================

DATA_PATH = "dataset/global/processed/canada_conventional_cleaned.csv"

MODEL_PATH = "models/global/random_forest_tuned_global.pkl"

OUTPUT_DIR = "outputs/global/error_analysis/investigation"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================================================
# 2. LOAD DATA
# ==================================================

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

features = [
    "Model year",
    "Engine size (L)",
    "Cylinders",
    "Make",
    "Vehicle class",
    "Transmission",
    "Fuel type"
]

target = "combined_mpg_us"

train_df = df[df["Model year"] < 2024].copy()
test_df = df[df["Model year"] >= 2024].copy()

X_train = train_df[features]
X_test = test_df[features]

y_test = test_df[target]

print(f"Training records: {len(train_df)}")
print(f"Testing records: {len(test_df)}")

# ==================================================
# 3. LOAD MODEL AND PREDICT
# ==================================================

print("\nLoading tuned Random Forest...")

model = joblib.load(MODEL_PATH)

predictions = model.predict(X_test)

results = test_df.copy()

results["Predicted MPG"] = predictions

results["Residual"] = (
    results[target] - results["Predicted MPG"]
)

results["Absolute Error"] = results["Residual"].abs()

# ==================================================
# 4. INVESTIGATE POSSIBLE HYBRID VEHICLES
# ==================================================

print("\nInvestigating possible hybrid vehicles...")

hybrid_pattern = re.compile(
    r"hybrid|plug.?in|phev|hev|ehev",
    re.IGNORECASE
)

results["Possible Hybrid"] = (
    results["Model"].fillna("").astype(str).apply(
        lambda value: bool(hybrid_pattern.search(value))
    )
)

hybrid_records = results[
    results["Possible Hybrid"]
].copy()

hybrid_records.to_csv(
    f"{OUTPUT_DIR}/possible_hybrid_test_records.csv",
    index=False
)

print(f"Possible hybrid-labelled test records: {len(hybrid_records)}")

if len(hybrid_records) > 0:

    hybrid_summary = (
        hybrid_records.groupby("Possible Hybrid")
        .agg(
            Vehicle_Count=("Absolute Error", "count"),
            MAE=("Absolute Error", "mean"),
            Mean_Residual=("Residual", "mean")
        )
        .reset_index()
    )

    print("\nPossible hybrid-labelled vehicle errors:")
    print(hybrid_summary.to_string(index=False))

else:

    print("No hybrid-labelled records found in test data.")

# ==================================================
# 5. COMPARE HYBRID-LABELLED AND OTHER RECORDS
# ==================================================

print("\nComparing possible hybrid-labelled records...")

results["Hybrid Group"] = np.where(
    results["Possible Hybrid"],
    "Possible Hybrid",
    "Not Hybrid Labelled"
)

hybrid_comparison = (
    results.groupby("Hybrid Group")
    .agg(
        Vehicle_Count=("Absolute Error", "count"),
        MAE=("Absolute Error", "mean"),
        RMSE=("Residual", lambda x: np.sqrt(np.mean(x ** 2))),
        Mean_Residual=("Residual", "mean")
    )
    .reset_index()
)

hybrid_comparison.to_csv(
    f"{OUTPUT_DIR}/hybrid_error_comparison.csv",
    index=False
)

print(hybrid_comparison.to_string(index=False))

# ==================================================
# 6. INVESTIGATE REPEATED PREDICTIONS
# ==================================================

print("\nInvestigating repeated predictions...")

repeated_predictions = (
    results.groupby("Predicted MPG")
    .agg(
        Prediction_Count=("Predicted MPG", "size"),
        Unique_Makes=("Make", "nunique"),
        Unique_Models=("Model", "nunique"),
        Mean_Absolute_Error=("Absolute Error", "mean")
    )
    .reset_index()
)

repeated_predictions = repeated_predictions[
    repeated_predictions["Prediction_Count"] > 1
].sort_values(
    "Prediction_Count",
    ascending=False
)

repeated_predictions.to_csv(
    f"{OUTPUT_DIR}/repeated_predictions.csv",
    index=False
)

print("\nMost frequently repeated predictions:")
print(repeated_predictions.head(20).to_string(index=False))

# ==================================================
# 7. CHECK IDENTICAL MODEL INPUTS
# ==================================================

print("\nChecking identical input combinations...")

input_duplicates = (
    results.groupby(features, dropna=False)
    .agg(
        Vehicle_Count=("Predicted MPG", "size"),
        Unique_Models=("Model", "nunique"),
        Unique_Makes=("Make", "nunique"),
        Actual_MPG_Values=(target, "nunique"),
        Prediction=("Predicted MPG", "first"),
        Mean_Absolute_Error=("Absolute Error", "mean")
    )
    .reset_index()
)

input_duplicates = input_duplicates[
    input_duplicates["Vehicle_Count"] > 1
].sort_values(
    "Vehicle_Count",
    ascending=False
)

input_duplicates.to_csv(
    f"{OUTPUT_DIR}/identical_input_combinations.csv",
    index=False
)

print(
    f"Repeated input combinations: {len(input_duplicates)}"
)

# ==================================================
# 8. INVESTIGATE MODEL YEAR PATTERNS
# ==================================================

print("\nInvestigating model year patterns...")

year_analysis = (
    results.groupby("Model year")
    .agg(
        Vehicle_Count=("Absolute Error", "count"),
        MAE=("Absolute Error", "mean"),
        RMSE=("Residual", lambda x: np.sqrt(np.mean(x ** 2))),
        Mean_Residual=("Residual", "mean")
    )
    .reset_index()
    .sort_values("Model year")
)

year_analysis.to_csv(
    f"{OUTPUT_DIR}/year_error_analysis.csv",
    index=False
)

print(year_analysis.to_string(index=False))

# ==================================================
# 9. CHECK UNSEEN CATEGORIES
# ==================================================

print("\nChecking unseen categorical values...")

categorical_features = [
    "Make",
    "Vehicle class",
    "Transmission",
    "Fuel type"
]

unseen_summary = []

for column in categorical_features:

    train_values = set(
        train_df[column].dropna().unique()
    )

    test_values = set(
        test_df[column].dropna().unique()
    )

    unseen_values = sorted(
        test_values - train_values
    )

    unseen_summary.append({
        "Feature": column,
        "Unseen_Category_Count": len(unseen_values),
        "Unseen_Categories": ", ".join(
            str(value) for value in unseen_values
        )
    })

unseen_df = pd.DataFrame(unseen_summary)

unseen_df.to_csv(
    f"{OUTPUT_DIR}/unseen_categories.csv",
    index=False
)

print(unseen_df.to_string(index=False))

# ==================================================
# 10. SAVE SUMMARY
# ==================================================

summary = pd.DataFrame({
    "Metric": [
        "Total test records",
        "Possible hybrid-labelled records",
        "Repeated prediction values",
        "Identical input combinations",
        "Mean absolute error",
        "Mean residual"
    ],
    "Value": [
        len(results),
        len(hybrid_records),
        len(repeated_predictions),
        len(input_duplicates),
        results["Absolute Error"].mean(),
        results["Residual"].mean()
    ]
})

summary.to_csv(
    f"{OUTPUT_DIR}/investigation_summary.csv",
    index=False
)

print("\n" + "=" * 65)
print("ERROR PATTERN INVESTIGATION COMPLETED")
print("=" * 65)

print("\nInvestigation Summary:")
print(summary.to_string(index=False))

print("\nGenerated files:")

for file in sorted(os.listdir(OUTPUT_DIR)):
    print(f" - {file}")

print("\nAll investigation results saved successfully!")
