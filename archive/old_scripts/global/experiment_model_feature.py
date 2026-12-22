
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==================================================
# 1. CONFIGURATION
# ==================================================

DATA_PATH = (
    "dataset/global/processed/"
    "canada_conventional_cleaned.csv"
)

BASELINE_MODEL_PATH = (
    "models/global/random_forest_tuned_global.pkl"
)

OUTPUT_DIR = "outputs/global/feature_engineering"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================================================
# 2. LOAD DATA
# ==================================================

print("\nLoading Canadian dataset...")

df = pd.read_csv(DATA_PATH)

target = "combined_mpg_us"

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

# Experiment B adds Model
enhanced_categorical_features = (
    categorical_features + ["Model"]
)

# Preserve original temporal split
train_df = df[df["Model year"] < 2024].copy()
test_df = df[df["Model year"] >= 2024].copy()

X_train = train_df[
    numerical_features + categorical_features
]

X_test = test_df[
    numerical_features + categorical_features
]

X_train_enhanced = train_df[
    numerical_features + enhanced_categorical_features
]

X_test_enhanced = test_df[
    numerical_features + enhanced_categorical_features
]

y_train = train_df[target]
y_test = test_df[target]

print(f"Training records: {len(train_df)}")
print(f"Testing records: {len(test_df)}")

# ==================================================
# 3. LOAD BASELINE MODEL
# ==================================================

print("\nLoading existing tuned Random Forest...")

baseline_model = joblib.load(BASELINE_MODEL_PATH)

baseline_predictions = baseline_model.predict(X_test)

# ==================================================
# 4. BUILD ENHANCED PREPROCESSING PIPELINE
# ==================================================

print("\nBuilding enhanced preprocessing pipeline...")

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    (
        "encoder",
        OneHotEncoder(
            handle_unknown="ignore",
            min_frequency=5
        )
    )
])

preprocessor = ColumnTransformer([
    (
        "numerical",
        numerical_pipeline,
        numerical_features
    ),
    (
        "categorical",
        categorical_pipeline,
        enhanced_categorical_features
    )
])

# Use the tuned hyperparameters from the previous experiment
enhanced_regressor = RandomForestRegressor(
    n_estimators=300,
    max_depth=20,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features=0.8,
    random_state=42,
    n_jobs=-1
)

enhanced_model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", enhanced_regressor)
])

# ==================================================
# 5. TRAIN ENHANCED MODEL
# ==================================================

print("\nTraining enhanced Random Forest...")

enhanced_model.fit(
    X_train_enhanced,
    y_train
)

enhanced_predictions = enhanced_model.predict(
    X_test_enhanced
)

# ==================================================
# 6. EVALUATION
# ==================================================

def evaluate_model(actual, predicted):

    mse = mean_squared_error(actual, predicted)

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2 Score": r2_score(actual, predicted)
    }


baseline_metrics = evaluate_model(
    y_test,
    baseline_predictions
)

enhanced_metrics = evaluate_model(
    y_test,
    enhanced_predictions
)

comparison = pd.DataFrame({
    "Existing Tuned RF": baseline_metrics,
    "RF with Model Feature": enhanced_metrics
}).T

print("\n" + "=" * 70)
print("MODEL FEATURE EXPERIMENT")
print("=" * 70)

print(comparison.round(4))

comparison.to_csv(
    f"{OUTPUT_DIR}/model_feature_comparison.csv"
)

# ==================================================
# 7. GENERALISATION ANALYSIS
# ==================================================

train_models = set(
    train_df["Model"].dropna().unique()
)

test_models = set(
    test_df["Model"].dropna().unique()
)

unseen_models = test_models - train_models

unseen_mask = ~test_df["Model"].isin(train_models)

unseen_predictions = enhanced_predictions[unseen_mask]

unseen_actual = y_test.loc[unseen_mask]

seen_predictions = enhanced_predictions[~unseen_mask]

seen_actual = y_test.loc[~unseen_mask]

generalisation_results = []

for group, actual, predicted in [
    ("Seen Models", seen_actual, seen_predictions),
    ("Unseen Models", unseen_actual, unseen_predictions)
]:

    if len(actual) == 0:
        continue

    generalisation_results.append({
        "Group": group,
        "Vehicle Count": len(actual),
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2 Score": r2_score(actual, predicted)
        if len(actual) > 1 else np.nan
    })

generalisation_df = pd.DataFrame(
    generalisation_results
)

generalisation_df.to_csv(
    f"{OUTPUT_DIR}/model_generalisation_analysis.csv",
    index=False
)

print("\nMODEL GENERALISATION")
print(generalisation_df.to_string(index=False))

print(f"\nUnique unseen model names: {len(unseen_models)}")
print(f"Unseen-model test records: {unseen_mask.sum()}")

# ==================================================
# 8. SAVE PREDICTIONS
# ==================================================

prediction_results = pd.DataFrame({
    "Model year": test_df["Model year"].values,
    "Make": test_df["Make"].values,
    "Model": test_df["Model"].values,
    "Actual MPG": y_test.values,
    "Baseline Prediction": baseline_predictions,
    "Enhanced Prediction": enhanced_predictions
})

prediction_results.to_csv(
    f"{OUTPUT_DIR}/model_feature_predictions.csv",
    index=False
)

# ==================================================
# 9. SAVE ENHANCED MODEL
# ==================================================

joblib.dump(
    enhanced_model,
    "models/global/random_forest_model_feature.pkl"
)

# ==================================================
# 10. FINAL SUMMARY
# ==================================================

print("\n" + "=" * 70)
print("FEATURE ENGINEERING EXPERIMENT COMPLETED")
print("=" * 70)

print("\nBaseline R2:", round(
    baseline_metrics["R2 Score"], 4
))

print("Enhanced R2:", round(
    enhanced_metrics["R2 Score"], 4
))

mae_change = (
    baseline_metrics["MAE"] -
    enhanced_metrics["MAE"]
)

print(f"MAE improvement: {mae_change:.4f} MPG")

print("\nGenerated files:")

for file in sorted(os.listdir(OUTPUT_DIR)):
    print(" -", file)

print("\nExperiment completed successfully!")
