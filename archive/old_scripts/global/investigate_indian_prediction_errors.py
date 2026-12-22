
import os
import re
import joblib
import numpy as np
import pandas as pd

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

PREDICTIONS_PATH = os.path.join(
    ROOT,
    "outputs/global/india/tuned_error_analysis/all_test_predictions.csv"
)

OUTPUT_DIR = os.path.join(
    ROOT,
    "outputs/global/india/prediction_error_investigation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET = "Mileage (km/L)"
YEAR = "Model year"

# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading dataset, model and predictions...")

df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)
results = pd.read_csv(PREDICTIONS_PATH)

print(f"Dataset records: {len(df)}")
print(f"Test records: {len(results)}")

# ============================================================
# 1. HYBRID VEHICLE INVESTIGATION
# ============================================================

print("\n" + "=" * 75)
print("1. HYBRID VEHICLE INVESTIGATION")
print("=" * 75)

# Look for common hybrid indicators in model names.
# Do not use an unbounded 'hev' pattern because it matches Chevrolet.

hybrid_pattern = re.compile(
    r"\b(?:hybrid|hev|phev|mhev)\b"
    r"|\bplug[\s-]?in\b"
    r"|\bself[\s-]?charging\b",
    flags=re.IGNORECASE
)

hybrid_matches = results[
    results["Model"].astype(str).str.contains(
        hybrid_pattern,
        na=False
    )
].copy()

# Additional known hybrid model family indicators.
# These are review candidates, not automatic proof of hybrid status.
known_candidate_pattern = re.compile(
    r"\b(?:300h|330e|530e|740e|745e|"
    r"i8|e-tron|ioniq|prius|camry hybrid)\b",
    flags=re.IGNORECASE
)

candidate_matches = results[
    results["Model"].astype(str).str.contains(
        known_candidate_pattern,
        na=False
    )
].copy()

hybrid_matches["Detection_reason"] = "Explicit hybrid label"
candidate_matches["Detection_reason"] = "Known hybrid model indicator"

hybrid_review = pd.concat(
    [hybrid_matches, candidate_matches],
    ignore_index=True
).drop_duplicates(subset=["Model", YEAR, TARGET])

print(
    f"Explicit hybrid-labelled test records: "
    f"{len(hybrid_matches)}"
)

print(
    f"Additional known-hybrid candidates: "
    f"{len(candidate_matches)}"
)

if len(hybrid_review) > 0:

    columns = [
        "Model",
        "Make",
        YEAR,
        "Fuel type",
        TARGET,
        "Predicted_Mileage",
        "Absolute_Error",
        "Detection_reason"
    ]

    print("\nHybrid review candidates:")
    print(
        hybrid_review[columns].to_string(index=False)
    )

hybrid_review.to_csv(
    os.path.join(OUTPUT_DIR, "hybrid_review_candidates.csv"),
    index=False
)

# ============================================================
# 2. IDENTICAL INPUT CONFIGURATION INVESTIGATION
# ============================================================

print("\n" + "=" * 75)
print("2. IDENTICAL VEHICLE INPUT INVESTIGATION")
print("=" * 75)

feature_columns = [
    "Make",
    "Model year",
    "Fuel type",
    "Transmission",
    "Engine size (CC)",
    "Max power (BHP)",
    "Seats"
]

available_features = [
    col for col in feature_columns
    if col in results.columns
]

configuration_groups = (
    results.groupby(available_features, dropna=False)
    .agg(
        Records=(TARGET, "size"),
        Distinct_Actual_Mileage=(TARGET, "nunique"),
        Actual_Mileage_Min=(TARGET, "min"),
        Actual_Mileage_Max=(TARGET, "max"),
        Mean_Actual_Mileage=(TARGET, "mean"),
        Mean_Predicted_Mileage=("Predicted_Mileage", "mean"),
        Mean_Absolute_Error=("Absolute_Error", "mean")
    )
    .reset_index()
)

configuration_groups["Actual_Mileage_Range"] = (
    configuration_groups["Actual_Mileage_Max"]
    - configuration_groups["Actual_Mileage_Min"]
)

conflicting_configurations = configuration_groups[
    (configuration_groups["Records"] > 1)
    & (configuration_groups["Distinct_Actual_Mileage"] > 1)
].copy()

print(
    f"Repeated input configurations: "
    f"{(configuration_groups['Records'] > 1).sum()}"
)

print(
    f"Configurations with different actual mileage: "
    f"{len(conflicting_configurations)}"
)

if len(conflicting_configurations) > 0:

    conflicting_configurations = (
        conflicting_configurations.sort_values(
            by="Actual_Mileage_Range",
            ascending=False
        )
    )

    print("\nTop conflicting configurations:")

    print(
        conflicting_configurations.head(20).to_string(
            index=False
        )
    )

conflicting_configurations.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "conflicting_vehicle_configurations.csv"
    ),
    index=False
)

# ============================================================
# 3. ERROR BY ENGINE SIZE
# ============================================================

print("\n" + "=" * 75)
print("3. ERROR BY ENGINE SIZE")
print("=" * 75)

results["Engine_Size_Group"] = pd.cut(
    results["Engine size (CC)"],
    bins=[0, 1000, 1500, 2000, 2500, 3000, np.inf],
    labels=[
        "Below 1000 CC",
        "1000-1500 CC",
        "1500-2000 CC",
        "2000-2500 CC",
        "2500-3000 CC",
        "Above 3000 CC"
    ],
    include_lowest=True
)

engine_analysis = results.groupby(
    "Engine_Size_Group",
    observed=False
).agg(
    Records=("Absolute_Error", "count"),
    MAE=("Absolute_Error", "mean"),
    RMSE=("Residual", lambda x: np.sqrt(np.mean(x ** 2))),
    Mean_Residual=("Residual", "mean")
).reset_index()

print(engine_analysis.to_string(index=False))

engine_analysis.to_csv(
    os.path.join(OUTPUT_DIR, "error_by_engine_size.csv"),
    index=False
)

# ============================================================
# 4. ERROR BY MAX POWER
# ============================================================

print("\n" + "=" * 75)
print("4. ERROR BY MAX POWER")
print("=" * 75)

results["Power_Group"] = pd.cut(
    results["Max power (BHP)"],
    bins=[0, 50, 75, 100, 150, 200, np.inf],
    labels=[
        "Below 50 BHP",
        "50-75 BHP",
        "75-100 BHP",
        "100-150 BHP",
        "150-200 BHP",
        "Above 200 BHP"
    ],
    include_lowest=True
)

power_analysis = results.groupby(
    "Power_Group",
    observed=False
).agg(
    Records=("Absolute_Error", "count"),
    MAE=("Absolute_Error", "mean"),
    RMSE=("Residual", lambda x: np.sqrt(np.mean(x ** 2))),
    Mean_Residual=("Residual", "mean")
).reset_index()

print(power_analysis.to_string(index=False))

power_analysis.to_csv(
    os.path.join(OUTPUT_DIR, "error_by_power.csv"),
    index=False
)

# ============================================================
# 5. EXTREME ERROR INVESTIGATION
# ============================================================

print("\n" + "=" * 75)
print("5. EXTREME ERROR INVESTIGATION")
print("=" * 75)

error_threshold = 3.0

extreme_errors = results[
    results["Absolute_Error"] > error_threshold
].copy()

print(
    f"Records with absolute error above "
    f"{error_threshold} km/L: {len(extreme_errors)}"
)

print(
    f"Percentage of test records: "
    f"{len(extreme_errors) / len(results) * 100:.2f}%"
)

extreme_columns = [
    "Model",
    "Make",
    YEAR,
    "Fuel type",
    "Transmission",
    "Engine size (CC)",
    "Max power (BHP)",
    TARGET,
    "Predicted_Mileage",
    "Residual",
    "Absolute_Error"
]

print("\nExtreme-error records:")

print(
    extreme_errors[extreme_columns]
    .sort_values("Absolute_Error", ascending=False)
    .to_string(index=False)
)

extreme_errors.to_csv(
    os.path.join(OUTPUT_DIR, "extreme_prediction_errors.csv"),
    index=False
)

# ============================================================
# 6. ERROR BY TRANSMISSION AND FUEL TYPE
# ============================================================

print("\n" + "=" * 75)
print("6. ERROR BY TRANSMISSION AND FUEL TYPE")
print("=" * 75)

combined_analysis = results.groupby(
    ["Transmission", "Fuel type"]
).agg(
    Records=("Absolute_Error", "count"),
    MAE=("Absolute_Error", "mean"),
    RMSE=("Residual", lambda x: np.sqrt(np.mean(x ** 2))),
    Mean_Residual=("Residual", "mean")
).reset_index()

print(combined_analysis.to_string(index=False))

combined_analysis.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "error_by_transmission_and_fuel.csv"
    ),
    index=False
)

# ============================================================
# 7. ERROR DISTRIBUTION
# ============================================================

print("\n" + "=" * 75)
print("7. ERROR DISTRIBUTION")
print("=" * 75)

error_bins = [
    0,
    0.5,
    1,
    2,
    3,
    5,
    np.inf
]

error_labels = [
    "0-0.5",
    "0.5-1",
    "1-2",
    "2-3",
    "3-5",
    "Above 5"
]

results["Error_Range"] = pd.cut(
    results["Absolute_Error"],
    bins=error_bins,
    labels=error_labels,
    include_lowest=True
)

error_distribution = (
    results["Error_Range"]
    .value_counts(sort=False)
    .rename_axis("Error_Range")
    .reset_index(name="Records")
)

error_distribution["Percentage"] = (
    error_distribution["Records"] / len(results) * 100
)

print(error_distribution.to_string(index=False))

error_distribution.to_csv(
    os.path.join(OUTPUT_DIR, "error_distribution.csv"),
    index=False
)

# ============================================================
# 8. FEATURE IMPORTANCE SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("8. FEATURE IMPORTANCE SUMMARY")
print("=" * 75)

preprocessor = model.named_steps["preprocessor"]
regressor = model.named_steps["regressor"]

feature_names = preprocessor.get_feature_names_out()

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": regressor.feature_importances_
})

importance_df = importance_df.sort_values(
    "Importance",
    ascending=False
)

print(
    importance_df.head(15).to_string(index=False)
)

importance_df.to_csv(
    os.path.join(OUTPUT_DIR, "feature_importance.csv"),
    index=False
)

# ============================================================
# 9. SAVE COMPLETE INVESTIGATION DATA
# ============================================================

results.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "complete_prediction_investigation.csv"
    ),
    index=False
)

# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 75)
print("INDIAN PREDICTION ERROR INVESTIGATION COMPLETED")
print("=" * 75)

print(f"\nOutput directory:\n{OUTPUT_DIR}")

print("\nGenerated files:")

for filename in sorted(os.listdir(OUTPUT_DIR)):
    print(f" - {filename}")
