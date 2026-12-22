
import os
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
import joblib


DATA_PATH = "dataset/global/processed/canada_conventional_cleaned.csv"

BASELINE_MODEL_PATH = "models/global/random_forest_tuned_global.pkl"

OUTPUT_DIR = "outputs/global/feature_engineering/validation"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def engineer_transmission(data):

    data = data.copy()

    def classify(value):

        value = str(value).upper()

        if value.startswith("AM"):
            return "Automated Manual"
        elif value.startswith("AS"):
            return "Automatic Select Shift"
        elif value.startswith("AV"):
            return "CVT"
        elif value.startswith("A"):
            return "Automatic"
        elif value.startswith("M"):
            return "Manual"

        return "Other"

    data["Transmission_Type"] = (
        data["Transmission"].apply(classify)
    )

    return data


print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

train_df = df[df["Model year"] < 2024].copy()
test_df = df[df["Model year"] >= 2024].copy()

train_models = set(train_df["Model"].unique())

test_df = engineer_transmission(test_df)
train_df = engineer_transmission(train_df)

print("Loading existing champion...")

baseline_model = joblib.load(BASELINE_MODEL_PATH)


numerical_features = [
    "Model year",
    "Engine size (L)",
    "Cylinders"
]

categorical_features = [
    "Make",
    "Vehicle class",
    "Transmission",
    "Fuel type",
    "Transmission_Type"
]

preprocessor = ColumnTransformer([
    (
        "numerical",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]),
        numerical_features
    ),
    (
        "categorical",
        Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]),
        categorical_features
    )
])

transmission_model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=300,
        max_depth=20,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=0.8,
        random_state=42,
        n_jobs=-1
    ))
])

print("Training transmission model...")

X_train = train_df[
    numerical_features + categorical_features
]

y_train = train_df["combined_mpg_us"]

transmission_model.fit(X_train, y_train)


# --------------------------------------------------
# PREDICTIONS
# --------------------------------------------------

baseline_features = [
    "Model year",
    "Engine size (L)",
    "Cylinders",
    "Make",
    "Vehicle class",
    "Transmission",
    "Fuel type"
]

X_test_baseline = test_df[baseline_features]

X_test_transmission = test_df[
    numerical_features + categorical_features
]

y_test = test_df["combined_mpg_us"]

baseline_predictions = baseline_model.predict(
    X_test_baseline
)

transmission_predictions = transmission_model.predict(
    X_test_transmission
)


# --------------------------------------------------
# GROUP DEFINITIONS
# --------------------------------------------------

seen_mask = test_df["Model"].isin(train_models)
unseen_mask = ~seen_mask

groups = {
    "All Test Records": np.ones(len(test_df), dtype=bool),
    "Seen Models": seen_mask.to_numpy(),
    "Unseen Models": unseen_mask.to_numpy()
}

for year in sorted(test_df["Model year"].unique()):
    groups[f"Year {int(year)}"] = (
        test_df["Model year"].to_numpy() == year
    )

for fuel in sorted(test_df["Fuel type"].unique()):
    groups[f"Fuel: {fuel}"] = (
        test_df["Fuel type"].to_numpy() == fuel
    )


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

results = []

for group_name, mask in groups.items():

    if mask.sum() == 0:
        continue

    actual = y_test.to_numpy()[mask]

    predictions_by_model = {
        "Existing Tuned RF": baseline_predictions[mask],
        "RF with Transmission Type": transmission_predictions[mask]
    }

    for model_name, predictions in predictions_by_model.items():

        results.append({
            "Group": group_name,
            "Model": model_name,
            "Vehicle Count": int(mask.sum()),
            "MAE": mean_absolute_error(actual, predictions),
            "RMSE": np.sqrt(
                mean_squared_error(actual, predictions)
            ),
            "R2 Score": (
                r2_score(actual, predictions)
                if len(actual) > 1 else np.nan
            )
        })


results_df = pd.DataFrame(results)

results_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "transmission_feature_validation.csv"
    ),
    index=False
)

print("\nTRANSMISSION FEATURE VALIDATION")
print("=" * 100)

print(
    results_df.to_string(
        index=False,
        formatters={
            "MAE": "{:.4f}".format,
            "RMSE": "{:.4f}".format,
            "R2 Score": lambda x: (
                f"{x:.4f}" if pd.notna(x) else "N/A"
            )
        }
    )
)

print("\nValidation results saved successfully.")
