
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

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

DATA_PATH = "dataset/global/processed/canada_conventional_cleaned.csv"

ORIGINAL_MODEL_PATH = "models/global/random_forest_global.pkl"
TUNED_MODEL_PATH = "models/global/random_forest_tuned_global.pkl"

OUTPUT_DIR = "outputs/global/tuning"

os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")

# --------------------------------------------------
# 2. Load Dataset
# --------------------------------------------------

print("\nLoading Canadian dataset...")

df = pd.read_csv(DATA_PATH)

# Same features used during model training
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

# --------------------------------------------------
# 3. Load Models
# --------------------------------------------------

print("\nLoading models...")

original_model = joblib.load(ORIGINAL_MODEL_PATH)
tuned_model = joblib.load(TUNED_MODEL_PATH)

# --------------------------------------------------
# 4. Generate Predictions
# --------------------------------------------------

print("\nGenerating predictions...")

original_predictions = original_model.predict(X_test)
tuned_predictions = tuned_model.predict(X_test)

# --------------------------------------------------
# 5. Evaluate Models
# --------------------------------------------------

def evaluate_model(y_true, predictions):

    mae = mean_absolute_error(y_true, predictions)
    mse = mean_squared_error(y_true, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, predictions)

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2
    }


original_metrics = evaluate_model(y_test, original_predictions)
tuned_metrics = evaluate_model(y_test, tuned_predictions)

comparison = pd.DataFrame({
    "Original Random Forest": original_metrics,
    "Tuned Random Forest": tuned_metrics
}).T

print("\nMODEL PERFORMANCE COMPARISON")
print("=" * 65)
print(comparison.round(4))

comparison.to_csv(
    f"{OUTPUT_DIR}/final_model_comparison.csv"
)

# --------------------------------------------------
# 6. Save Tuned Model Predictions
# --------------------------------------------------

prediction_results = pd.DataFrame({
    "Actual MPG": y_test.values,
    "Original RF Prediction": original_predictions,
    "Tuned RF Prediction": tuned_predictions,
    "Tuned Residual": y_test.values - tuned_predictions
})

prediction_results.to_csv(
    f"{OUTPUT_DIR}/tuned_test_predictions.csv",
    index=False
)

# --------------------------------------------------
# 7. Actual vs Predicted Plot
# --------------------------------------------------

plt.figure(figsize=(9, 7))

plt.scatter(
    y_test,
    tuned_predictions,
    alpha=0.5
)

min_value = min(y_test.min(), tuned_predictions.min())
max_value = max(y_test.max(), tuned_predictions.max())

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle="--"
)

plt.xlabel("Actual MPG")
plt.ylabel("Predicted MPG")
plt.title("Tuned Random Forest: Actual vs Predicted")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/tuned_actual_vs_predicted.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 8. Residual Plot
# --------------------------------------------------

residuals = y_test.values - tuned_predictions

plt.figure(figsize=(9, 7))

plt.scatter(
    tuned_predictions,
    residuals,
    alpha=0.5
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.xlabel("Predicted MPG")
plt.ylabel("Residuals")
plt.title("Tuned Random Forest: Residual Plot")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/tuned_residual_plot.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 9. Residual Distribution
# --------------------------------------------------

plt.figure(figsize=(9, 7))

sns.histplot(
    residuals,
    kde=True,
    bins=30
)

plt.axvline(
    x=0,
    linestyle="--"
)

plt.xlabel("Residuals")
plt.ylabel("Frequency")
plt.title("Tuned Random Forest: Residual Distribution")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/tuned_residual_distribution.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 10. Original vs Tuned Model Comparison
# --------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

model_names = [
    "Original Random Forest",
    "Tuned Random Forest"
]

mae_values = [
    original_metrics["MAE"],
    tuned_metrics["MAE"]
]

r2_values = [
    original_metrics["R2 Score"],
    tuned_metrics["R2 Score"]
]

axes[0].bar(model_names, mae_values)
axes[0].set_title("MAE Comparison (Lower is Better)")
axes[0].set_ylabel("MAE (MPG)")
axes[0].tick_params(axis="x", rotation=15)

axes[1].bar(model_names, r2_values)
axes[1].set_title("R² Score Comparison (Higher is Better)")
axes[1].set_ylabel("R² Score")
axes[1].tick_params(axis="x", rotation=15)

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/original_vs_tuned_comparison.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 11. Tuned Model Feature Importance
# --------------------------------------------------

print("\nCalculating feature importance...")

# Pipeline structure:
# Preprocessor + Random Forest
preprocessor = tuned_model.named_steps["preprocessor"]
random_forest = tuned_model.named_steps["regressor"]

encoded_feature_names = preprocessor.get_feature_names_out()
importance_values = random_forest.feature_importances_

encoded_importance = pd.DataFrame({
    "Feature": encoded_feature_names,
    "Importance": importance_values
})

encoded_importance = encoded_importance.sort_values(
    by="Importance",
    ascending=False
)

encoded_importance.to_csv(
    f"{OUTPUT_DIR}/tuned_encoded_feature_importance.csv",
    index=False
)

# Group encoded features by original feature
def get_original_feature(encoded_name):

    if encoded_name.startswith("numerical__"):
        return encoded_name.replace("numerical__", "")

    if encoded_name.startswith("categorical__Make_"):
        return "Make"

    if encoded_name.startswith("categorical__Vehicle class_"):
        return "Vehicle class"

    if encoded_name.startswith("categorical__Transmission_"):
        return "Transmission"

    if encoded_name.startswith("categorical__Fuel type_"):
        return "Fuel type"

    return encoded_name


encoded_importance["Original Feature"] = (
    encoded_importance["Feature"].apply(get_original_feature)
)

grouped_importance = (
    encoded_importance
    .groupby("Original Feature")["Importance"]
    .sum()
    .sort_values(ascending=False)
    .reset_index()
)

grouped_importance.to_csv(
    f"{OUTPUT_DIR}/tuned_feature_importance.csv",
    index=False
)

# --------------------------------------------------
# 12. Feature Importance Visualization
# --------------------------------------------------

plt.figure(figsize=(10, 6))

sns.barplot(
    data=grouped_importance,
    x="Importance",
    y="Original Feature"
)

plt.title("Tuned Random Forest: Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Feature")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/tuned_feature_importance.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 13. Display Results
# --------------------------------------------------

print("\n" + "=" * 65)
print("FINAL EVALUATION COMPLETED")
print("=" * 65)

print("\nTuned Model Metrics:")
for metric, value in tuned_metrics.items():
    print(f"{metric}: {value:.4f}")

print("\nFeature Importance:")
print(grouped_importance.to_string(index=False))

print("\nGenerated files:")
for file in sorted(os.listdir(OUTPUT_DIR)):
    print(f" - {file}")

print("\nAll evaluation outputs saved successfully!")
