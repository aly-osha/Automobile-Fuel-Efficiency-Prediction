
from pathlib import Path

import pandas as pd
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = BASE_DIR / "outputs" / "train_data.csv"
TEST_PATH = BASE_DIR / "outputs" / "test_data.csv"

MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. LOAD PROCESSED DATA
# ==========================================

train_data = pd.read_csv(TRAIN_PATH)
test_data = pd.read_csv(TEST_PATH)

X_train = train_data.drop(columns=["mpg"])
y_train = train_data["mpg"]

X_test = test_data.drop(columns=["mpg"])
y_test = test_data["mpg"]

print("\nProcessed datasets loaded successfully!")

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# ==========================================
# 3. CREATE LINEAR REGRESSION MODEL
# ==========================================

model = LinearRegression()

# ==========================================
# 4. TRAIN THE MODEL
# ==========================================

print("\nTraining Linear Regression model...")

model.fit(X_train, y_train)

print("Model training completed successfully!")

# ==========================================
# 5. GENERATE PREDICTIONS
# ==========================================

y_pred = model.predict(X_test)

print("\nPredictions generated successfully!")

# ==========================================
# 6. EVALUATE MODEL
# ==========================================

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = mse ** 0.5

r2 = r2_score(y_test, y_pred)

print("\n========== MODEL EVALUATION ==========")

print(f"Mean Absolute Error (MAE): {mae:.4f}")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"R2 Score: {r2:.4f}")

print("\n========== MODEL COEFFICIENTS ==========")

print("Intercept:", model.intercept_)

for feature, coefficient in zip(
    X_train.columns,
    model.coef_
):
    print(f"{feature}: {coefficient:.4f}")

# ==========================================
# 7. SAVE TRAINED MODEL
# ==========================================

model_path = MODEL_DIR / "linear_regression_model.pkl"

joblib.dump(model, model_path)

print("\nTrained model saved successfully!")
print("Location:", model_path)

# ==========================================
# 8. SAVE EVALUATION RESULTS
# ==========================================

metrics = pd.DataFrame({
    "Metric": ["MAE", "MSE", "RMSE", "R2 Score"],
    "Value": [mae, mse, rmse, r2]
})

metrics.to_csv(
    OUTPUT_DIR / "evaluation_metrics.csv",
    index=False
)

# Save actual and predicted values
predictions = pd.DataFrame({
    "Actual MPG": y_test.values,
    "Predicted MPG": y_pred
})

predictions.to_csv(
    OUTPUT_DIR / "predictions.csv",
    index=False
)

print("\nEvaluation results saved successfully!")

print("\n==========================================")
print("LINEAR REGRESSION TRAINING COMPLETED")
print("==========================================")
