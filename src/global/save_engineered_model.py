
import os
import joblib
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


DATA_PATH = "dataset/global/processed/canada_conventional_cleaned.csv"

MODEL_DIR = "models/global"
OUTPUT_DIR = "outputs/global/feature_engineering"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def add_transmission_type(df):

    df = df.copy()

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

    df["Transmission_Type"] = (
        df["Transmission"].apply(classify)
    )

    return df


print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

df = add_transmission_type(df)

train_df = df[df["Model year"] < 2024].copy()
test_df = df[df["Model year"] >= 2024].copy()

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

features = numerical_features + categorical_features

X_train = train_df[features]
X_test = test_df[features]

y_train = train_df["combined_mpg_us"]
y_test = test_df["combined_mpg_us"]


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


print("\nTraining engineered Random Forest...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, predictions)


# Save complete pipeline
model_path = os.path.join(
    MODEL_DIR,
    "random_forest_transmission_global.pkl"
)

joblib.dump(model, model_path)


# Save evaluation metrics
metrics = pd.DataFrame([{
    "Model": "Random Forest with Transmission Type",
    "Training Records": len(train_df),
    "Testing Records": len(test_df),
    "MAE": mae,
    "MSE": mse,
    "RMSE": rmse,
    "R2 Score": r2
}])

metrics_path = os.path.join(
    OUTPUT_DIR,
    "transmission_model_metrics.csv"
)

metrics.to_csv(metrics_path, index=False)


# Save predictions
prediction_df = test_df[
    ["Model year", "Make", "Model", "Vehicle class", "Fuel type"]
].copy()

prediction_df["Actual MPG"] = y_test.to_numpy()
prediction_df["Predicted MPG"] = predictions
prediction_df["Residual"] = (
    prediction_df["Actual MPG"] -
    prediction_df["Predicted MPG"]
)

prediction_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "transmission_model_predictions.csv"
    ),
    index=False
)


print("\nENGINEERED MODEL SAVED")
print("=" * 60)

print(f"Model: {model_path}")
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R2 Score: {r2:.4f}")

print("\nEvaluation files saved successfully.")
