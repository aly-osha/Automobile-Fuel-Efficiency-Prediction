
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.metrics import r2_score

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "linear_regression_model.pkl"
TEST_PATH = BASE_DIR / "outputs" / "test_data.csv"

OUTPUT_DIR = BASE_DIR / "outputs" / "visualizations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

# ==========================================
# 2. LOAD MODEL AND TEST DATA
# ==========================================

model = joblib.load(MODEL_PATH)

test_data = pd.read_csv(TEST_PATH)

X_test = test_data.drop(columns=["mpg"])
y_test = test_data["mpg"]

# ==========================================
# 3. GENERATE PREDICTIONS
# ==========================================

y_pred = model.predict(X_test)

# Calculate residuals
residuals = y_test.values - y_pred

print("\nModel and testing data loaded successfully!")

print("Actual values:", len(y_test))
print("Predicted values:", len(y_pred))

# ==========================================
# 4. ACTUAL VS PREDICTED MPG
# ==========================================

plt.figure(figsize=(8, 6))

sns.scatterplot(
    x=y_test,
    y=y_pred,
    s=70
)

# Perfect prediction reference line
minimum = min(y_test.min(), y_pred.min())
maximum = max(y_test.max(), y_pred.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--",
    label="Perfect Prediction"
)

plt.title("Actual vs Predicted MPG")
plt.xlabel("Actual MPG")
plt.ylabel("Predicted MPG")
plt.legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "actual_vs_predicted.png",
    dpi=300
)

plt.close()

# ==========================================
# 5. RESIDUAL PLOT
# ==========================================

plt.figure(figsize=(8, 6))

sns.scatterplot(
    x=y_pred,
    y=residuals,
    s=70
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.title("Residual Plot")
plt.xlabel("Predicted MPG")
plt.ylabel("Residuals (Actual - Predicted)")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "residual_plot.png",
    dpi=300
)

plt.close()

# ==========================================
# 6. RESIDUAL DISTRIBUTION
# ==========================================

plt.figure(figsize=(8, 6))

sns.histplot(
    residuals,
    bins=20,
    kde=True
)

plt.axvline(
    x=0,
    linestyle="--"
)

plt.title("Distribution of Residuals")
plt.xlabel("Residual Value")
plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "residual_distribution.png",
    dpi=300
)

plt.close()

# ==========================================
# 7. DISPLAY VISUALIZATION SUMMARY
# ==========================================

print("\n========== VISUALIZATION SUMMARY ==========")

print("R2 Score:", round(r2_score(y_test, y_pred), 4))

print("\nGenerated visualizations:")

print("1. actual_vs_predicted.png")
print("2. residual_plot.png")
print("3. residual_distribution.png")

print("\nSaved location:", OUTPUT_DIR)

print("\n==========================================")
print("MODEL VISUALIZATION COMPLETED SUCCESSFULLY")
print("==========================================")
