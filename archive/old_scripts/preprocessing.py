
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "auto-mpg.data"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. LOAD DATASET
# ==========================================

columns = [
    "mpg",
    "cylinders",
    "displacement",
    "horsepower",
    "weight",
    "acceleration",
    "model_year",
    "origin",
    "car_name"
]

rows = []

with open(DATA_PATH, "r") as file:
    for line in file:
        values = line.strip().split(maxsplit=8)

        if len(values) == 9:
            rows.append(values)

df = pd.DataFrame(rows, columns=columns)

# ==========================================
# 3. CLEAN DATA
# ==========================================

# Remove quotation marks from car names
df["car_name"] = df["car_name"].str.strip('"')

# Replace missing horsepower values
df["horsepower"] = df["horsepower"].replace("?", pd.NA)

# Convert numerical columns
numerical_columns = columns[:-1]

for column in numerical_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

print("\nDataset loaded and cleaned.")
print("Original shape:", df.shape)

# ==========================================
# 4. SELECT FEATURES AND TARGET
# ==========================================

X = df.drop(columns=["mpg", "car_name"])
y = df["mpg"]

print("\nInput features:", list(X.columns))
print("Target variable: mpg")

# ==========================================
# 5. SPLIT DATASET
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nDataset split completed.")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# ==========================================
# 6. HANDLE MISSING VALUES
# ==========================================

imputer = SimpleImputer(strategy="median")

# Learn median values from training data only
X_train_imputed = imputer.fit_transform(X_train)

# Apply the same values to testing data
X_test_imputed = imputer.transform(X_test)

# Convert back to DataFrames
X_train = pd.DataFrame(
    X_train_imputed,
    columns=X.columns,
    index=X_train.index
)

X_test = pd.DataFrame(
    X_test_imputed,
    columns=X.columns,
    index=X_test.index
)

# ==========================================
# 7. ONE-HOT ENCODE ORIGIN
# ==========================================

X_train = pd.get_dummies(
    X_train,
    columns=["origin"],
    drop_first=True,
    dtype=int
)

X_test = pd.get_dummies(
    X_test,
    columns=["origin"],
    drop_first=True,
    dtype=int
)

# Ensure training and testing columns match
X_test = X_test.reindex(
    columns=X_train.columns,
    fill_value=0
)

# ==========================================
# 8. SAVE PROCESSED DATA
# ==========================================

train_data = X_train.copy()
train_data["mpg"] = y_train

test_data = X_test.copy()
test_data["mpg"] = y_test

train_data.to_csv(
    OUTPUT_DIR / "train_data.csv",
    index=False
)

test_data.to_csv(
    OUTPUT_DIR / "test_data.csv",
    index=False
)

# ==========================================
# 9. DISPLAY RESULTS
# ==========================================

print("\n========== PREPROCESSING SUMMARY ==========")

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

print("\nTraining missing values:")
print(X_train.isnull().sum().sum())

print("\nTesting missing values:")
print(X_test.isnull().sum().sum())

print("\nFinal input features:")
print(list(X_train.columns))

print("\nProcessed datasets saved successfully!")

print("\n===========================================")
print("DATA PREPROCESSING COMPLETED SUCCESSFULLY")
print("===========================================")
