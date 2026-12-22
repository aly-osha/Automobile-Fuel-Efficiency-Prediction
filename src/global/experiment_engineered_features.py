
import os
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# PATHS
# --------------------------------------------------

DATA_PATH = "dataset/global/processed/canada_conventional_cleaned.csv"

OUTPUT_DIR = "outputs/global/feature_engineering"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

df["Model year"] = pd.to_numeric(df["Model year"])
df["Engine size (L)"] = pd.to_numeric(df["Engine size (L)"])
df["Cylinders"] = pd.to_numeric(df["Cylinders"])

TARGET = "combined_mpg_us"

# Preserve original temporal split
train_df = df[df["Model year"] < 2024].copy()
test_df = df[df["Model year"] >= 2024].copy()

print(f"Training records: {len(train_df)}")
print(f"Testing records: {len(test_df)}")


# --------------------------------------------------
# FEATURE ENGINEERING
# --------------------------------------------------

def engineer_features(data):

    data = data.copy()

    # Transmission category
    def transmission_type(value):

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
        data["Transmission"].apply(transmission_type)
    )

    # Engine size category
    data["Engine_Size_Category"] = pd.cut(
        data["Engine size (L)"],
        bins=[0, 2.0, 3.5, np.inf],
        labels=["Small", "Medium", "Large"]
    ).astype(str)

    # Cylinder category
    def cylinder_category(value):

        if value <= 4:
            return "4 or fewer"

        elif value <= 6:
            return "5 to 6"

        else:
            return "8 or more"

    data["Cylinder_Category"] = (
        data["Cylinders"].apply(cylinder_category)
    )

    # Vehicle age using fixed reference year
    data["Vehicle_Age"] = 2026 - data["Model year"]

    return data


train_df = engineer_features(train_df)
test_df = engineer_features(test_df)


# --------------------------------------------------
# FEATURE CONFIGURATIONS
# --------------------------------------------------

numerical_base = [
    "Model year",
    "Engine size (L)",
    "Cylinders"
]

categorical_base = [
    "Make",
    "Vehicle class",
    "Transmission",
    "Fuel type"
]

experiments = {

    "Baseline": (
        numerical_base,
        categorical_base
    ),

    "Transmission Engineered": (
        numerical_base,
        categorical_base + ["Transmission_Type"]
    ),

    "Engine Size Engineered": (
        numerical_base,
        categorical_base + ["Engine_Size_Category"]
    ),

    "Cylinder Engineered": (
        numerical_base,
        categorical_base + ["Cylinder_Category"]
    ),

    "Vehicle Age Engineered": (
        numerical_base + ["Vehicle_Age"],
        categorical_base
    ),

    "All Engineered Features": (
        numerical_base + ["Vehicle_Age"],
        categorical_base + [
            "Transmission_Type",
            "Engine_Size_Category",
            "Cylinder_Category"
        ]
    )
}


# --------------------------------------------------
# MODEL EVALUATION
# --------------------------------------------------

results = []

print("\nRunning feature engineering experiments...\n")

for experiment_name, (numerical_features, categorical_features) in experiments.items():

    print(f"Running: {experiment_name}")

    X_train = train_df[
        numerical_features + categorical_features
    ]

    X_test = test_df[
        numerical_features + categorical_features
    ]

    y_train = train_df[TARGET]
    y_test = test_df[TARGET]

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    model = Pipeline([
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

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    results.append({
        "Experiment": experiment_name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2
    })

    print(
        f"MAE: {mae:.4f} | "
        f"RMSE: {rmse:.4f} | "
        f"R2: {r2:.4f}\n"
    )


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values("MAE")

output_path = os.path.join(
    OUTPUT_DIR,
    "engineered_feature_comparison.csv"
)

results_df.to_csv(output_path, index=False)

print("\nFINAL FEATURE ENGINEERING COMPARISON")
print("=" * 85)
print(results_df.to_string(index=False))

print(f"\nResults saved to: {output_path}")
