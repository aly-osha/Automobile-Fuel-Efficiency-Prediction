
from pathlib import Path

import joblib
import pandas as pd

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "linear_regression_model.pkl"

# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

model = joblib.load(MODEL_PATH)

print("\n========================================")
print(" AUTOMOBILE FUEL EFFICIENCY PREDICTOR")
print("========================================")

# ==========================================
# 3. GET VEHICLE SPECIFICATIONS
# ==========================================

try:
    print("\nEnter Vehicle Specifications")
    print("----------------------------------------")

    cylinders = int(input("Number of cylinders: "))
    displacement = float(input("Displacement: "))
    horsepower = float(input("Horsepower: "))
    weight = float(input("Weight: "))
    acceleration = float(input("Acceleration: "))
    model_year = int(input("Model year (e.g. 1980): "))

    print("\nVehicle Origin:")
    print("1. USA")
    print("2. Europe")
    print("3. Japan")

    origin = int(input("Select origin (1/2/3): "))

    # ==========================================
    # 4. VALIDATE INPUTS
    # ==========================================

    if cylinders <= 0:
        raise ValueError("Cylinders must be positive.")

    if displacement <= 0 or horsepower <= 0 or weight <= 0:
        raise ValueError("Engine specifications and weight must be positive.")

    if acceleration <= 0:
        raise ValueError("Acceleration must be positive.")

    # Accept both 1980 and 80
    if 1970 <= model_year <= 1982:
        model_year -= 1900
    elif not 70 <= model_year <= 82:
        raise ValueError("Model year must be between 1970 and 1982.")

    if origin not in [1, 2, 3]:
        raise ValueError("Invalid vehicle origin.")

    # ==========================================
    # 5. PREPARE INPUT DATA
    # ==========================================

    vehicle_data = pd.DataFrame({
        "cylinders": [cylinders],
        "displacement": [displacement],
        "horsepower": [horsepower],
        "weight": [weight],
        "acceleration": [acceleration],
        "model_year": [model_year],
        "origin_2.0": [1 if origin == 2 else 0],
        "origin_3.0": [1 if origin == 3 else 0]
    })

    # ==========================================
    # 6. PREDICT FUEL EFFICIENCY
    # ==========================================

    predicted_mpg = model.predict(vehicle_data)[0]

    # ==========================================
    # 7. DISPLAY RESULT
    # ==========================================

    print("\n========================================")
    print("          PREDICTION RESULT")
    print("========================================")

    print(f"\nPredicted Fuel Efficiency: {predicted_mpg:.2f} MPG")

    km_per_litre = predicted_mpg * 0.425144

    print(f"Equivalent Fuel Efficiency: {km_per_litre:.2f} km/L")

    print("\n========================================")
    print("        PREDICTION COMPLETED")
    print("========================================")

except ValueError as error:
    print("\nInvalid Input:", error)

except Exception as error:
    print("\nPrediction Error:", error)
