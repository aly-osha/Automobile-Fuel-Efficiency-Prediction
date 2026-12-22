
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_PATH = (
    "dataset/india/processed/"
    "indian_conventional_cleaned.csv"
)

MODEL_DIR = "models/india"
OUTPUT_DIR = "outputs/global/india"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET = "Mileage (km/L)"


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("\nLoading Indian dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)


# --------------------------------------------------
# TEMPORAL TRAIN-TEST SPLIT
# --------------------------------------------------

train_df = df[df["Model year"] < 2018].copy()

test_df = df[df["Model year"] >= 2018].copy()

print("\nDATASET SPLIT")
print("=" * 60)

print("Training records:", len(train_df))
print("Testing records:", len(test_df))

print(
    "Training years:",
    train_df["Model year"].min(),
    "-",
    train_df["Model year"].max()
)

print(
    "Testing years:",
    test_df["Model year"].min(),
    "-",
    test_df["Model year"].max()
)


# --------------------------------------------------
# FEATURE SELECTION
# --------------------------------------------------

numerical_features = [
    "Model year",
    "Engine size (CC)",
    "Max power (BHP)",
    "Seats"
]

categorical_features = [
    "Make",
    "Fuel type",
    "Transmission"
]

features = numerical_features + categorical_features

X_train = train_df[features]
X_test = test_df[features]

y_train = train_df[TARGET]
y_test = test_df[TARGET]


# --------------------------------------------------
# PREPROCESSING PIPELINE
# --------------------------------------------------

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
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
        categorical_features
    )
])


# --------------------------------------------------
# BASELINE MODEL
# --------------------------------------------------

print("\nTraining baseline model...")

baseline_model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", DummyRegressor(strategy="mean"))
])

baseline_model.fit(X_train, y_train)

baseline_predictions = baseline_model.predict(X_test)


# --------------------------------------------------
# RANDOM FOREST MODEL
# --------------------------------------------------

print("\nTraining Random Forest Regressor...")

random_forest_model = Pipeline([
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

random_forest_model.fit(X_train, y_train)

rf_predictions = random_forest_model.predict(X_test)


# --------------------------------------------------
# EVALUATION FUNCTION
# --------------------------------------------------

def evaluate_model(name, actual, predictions):

    mae = mean_absolute_error(actual, predictions)

    mse = mean_squared_error(actual, predictions)

    rmse = np.sqrt(mse)

    r2 = r2_score(actual, predictions)

    return {
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2
    }


baseline_results = evaluate_model(
    "Dummy Baseline",
    y_test,
    baseline_predictions
)

rf_results = evaluate_model(
    "Random Forest",
    y_test,
    rf_predictions
)


# --------------------------------------------------
# SAVE EVALUATION RESULTS
# --------------------------------------------------

results_df = pd.DataFrame([
    baseline_results,
    rf_results
])

results_path = os.path.join(
    OUTPUT_DIR,
    "indian_model_evaluation.csv"
)

results_df.to_csv(
    results_path,
    index=False
)


# --------------------------------------------------
# SAVE TRAINED MODEL
# --------------------------------------------------

model_path = os.path.join(
    MODEL_DIR,
    "random_forest_indian.pkl"
)

joblib.dump(
    random_forest_model,
    model_path
)


# --------------------------------------------------
# SAVE PREDICTIONS
# --------------------------------------------------

prediction_df = test_df[
    [
        "Model",
        "Make",
        "Model year",
        "Fuel type",
        "Transmission"
    ]
].copy()

prediction_df["Actual Mileage"] = y_test.to_numpy()

prediction_df["Predicted Mileage"] = rf_predictions

prediction_df["Residual"] = (
    prediction_df["Actual Mileage"] -
    prediction_df["Predicted Mileage"]
)

prediction_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "indian_test_predictions.csv"
    ),
    index=False
)


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

print("\nINDIAN MODEL EVALUATION")
print("=" * 75)

print(
    results_df.to_string(
        index=False,
        formatters={
            "MAE": "{:.4f}".format,
            "MSE": "{:.4f}".format,
            "RMSE": "{:.4f}".format,
            "R2 Score": "{:.4f}".format
        }
    )
)

print("\nMODEL SAVED:", model_path)

print("\nEVALUATION SAVED:", results_path)

print("\nTraining completed successfully!")
