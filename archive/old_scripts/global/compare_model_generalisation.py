
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

DATA_PATH = (
    "dataset/global/processed/"
    "canada_conventional_cleaned.csv"
)

BASELINE_PATH = (
    "models/global/random_forest_tuned_global.pkl"
)

ENHANCED_PATH = (
    "models/global/random_forest_model_feature.pkl"
)

OUTPUT_DIR = "outputs/global/feature_engineering"

import os
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("\nLoading dataset...")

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

enhanced_features = categorical_features + ["Model"]

features = numerical_features + categorical_features

train_df = df[df["Model year"] < 2024]
test_df = df[df["Model year"] >= 2024]

y_test = test_df["combined_mpg_us"]

print("\nLoading both models...")

baseline = joblib.load(BASELINE_PATH)
enhanced = joblib.load(ENHANCED_PATH)

print("\nGenerating predictions...")

baseline_predictions = baseline.predict(
    test_df[features]
)

enhanced_predictions = enhanced.predict(
    test_df[features + ["Model"]]
)

train_models = set(train_df["Model"].unique())

seen_mask = test_df["Model"].isin(train_models).to_numpy()

groups = {
    "All Test Records": np.ones(len(test_df), dtype=bool),
    "Seen Models": seen_mask,
    "Unseen Models": ~seen_mask
}

results = []

for group_name, mask in groups.items():

    actual = y_test.to_numpy()[mask]

    for model_name, predictions in [
        ("Existing Tuned RF", baseline_predictions),
        ("RF with Model Feature", enhanced_predictions)
    ]:

        predicted = predictions[mask]

        mse = mean_squared_error(actual, predicted)

        results.append({
            "Group": group_name,
            "Model": model_name,
            "Vehicle Count": len(actual),
            "MAE": mean_absolute_error(actual, predicted),
            "RMSE": np.sqrt(mse),
            "R2 Score": r2_score(actual, predicted)
        })

comparison = pd.DataFrame(results)

print("\nGENERALISATION COMPARISON")
print("=" * 85)
print(comparison.round(4).to_string(index=False))

comparison.to_csv(
    f"{OUTPUT_DIR}/seen_unseen_model_comparison.csv",
    index=False
)

print("\nComparison saved successfully!")
