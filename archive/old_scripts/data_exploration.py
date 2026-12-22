
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. DATASET CONFIGURATION
# ==========================================

DATA_PATH = "dataset/auto-mpg.data"
OUTPUT_DIR = "outputs/visualizations"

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

# ==========================================
# 2. LOAD DATASET
# ==========================================

# Read dataset line by line to preserve car names
rows = []

with open(DATA_PATH, "r") as file:
    for line in file:
        values = line.strip().split(maxsplit=8)

        if len(values) == 9:
            rows.append(values)

df = pd.DataFrame(rows, columns=columns)

# Handle missing horsepower values
df["horsepower"] = df["horsepower"].replace("?", pd.NA)

# Convert numerical columns
numerical_columns = columns[:-1]

for column in numerical_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

print("\nDataset loaded successfully!")

# ==========================================
# 3. BASIC DATASET INFORMATION
# ==========================================

print("\n========== DATASET OVERVIEW ==========")

print("Shape:", df.shape)

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Information:")
df.info()

# ==========================================
# 4. MISSING VALUES
# ==========================================

print("\n========== MISSING VALUES ==========")

print(df.isnull().sum())

# ==========================================
# 5. DUPLICATE RECORDS
# ==========================================

print("\n========== DUPLICATE RECORDS ==========")

print("Duplicate Records:", df.duplicated().sum())

# ==========================================
# 6. STATISTICAL SUMMARY
# ==========================================

print("\n========== STATISTICAL SUMMARY ==========")

print(df.describe())

# ==========================================
# 7. MODEL YEAR DISTRIBUTION
# ==========================================

print("\n========== MODEL YEAR DISTRIBUTION ==========")

print(df["model_year"].value_counts().sort_index())

# ==========================================
# 8. VEHICLE ORIGIN DISTRIBUTION
# ==========================================

print("\n========== VEHICLE ORIGIN DISTRIBUTION ==========")

print(df["origin"].value_counts().sort_index())

# ==========================================
# 9. CREATE OUTPUT DIRECTORY
# ==========================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# 10. MPG DISTRIBUTION
# ==========================================

plt.figure(figsize=(8, 5))

sns.histplot(
    df["mpg"],
    bins=20,
    kde=True
)

plt.title("Distribution of Fuel Efficiency (MPG)")
plt.xlabel("Miles Per Gallon")
plt.ylabel("Number of Vehicles")

plt.tight_layout()

plt.savefig(f"{OUTPUT_DIR}/mpg_distribution.png")
plt.close()

# ==========================================
# 11. VEHICLE WEIGHT VS MPG
# ==========================================

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="weight",
    y="mpg"
)

plt.title("Vehicle Weight vs Fuel Efficiency")
plt.xlabel("Vehicle Weight")
plt.ylabel("Miles Per Gallon")

plt.tight_layout()

plt.savefig(f"{OUTPUT_DIR}/weight_vs_mpg.png")
plt.close()

# ==========================================
# 12. CORRELATION HEATMAP
# ==========================================

numerical_df = df.drop(columns=["car_name"])

plt.figure(figsize=(10, 7))

sns.heatmap(
    numerical_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Heatmap")

plt.tight_layout()

plt.savefig(f"{OUTPUT_DIR}/correlation_heatmap.png")
plt.close()

# ==========================================
# 13. COMPLETION
# ==========================================

print("\n========================================")
print("DATA EXPLORATION COMPLETED SUCCESSFULLY")
print("========================================")

print(f"\nVisualizations saved in: {OUTPUT_DIR}/")
