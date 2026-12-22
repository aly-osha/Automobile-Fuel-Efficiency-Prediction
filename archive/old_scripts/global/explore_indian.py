
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_PATH = "dataset/india/processed/indian_conventional_cleaned.csv"

OUTPUT_DIR = "outputs/global/india/eda"

os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("\nLoading cleaned Indian dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)

print("\nDataset information:")
print(df.info())

print("\nStatistical summary:")
print(df.describe())


# --------------------------------------------------
# 1. MILEAGE DISTRIBUTION
# --------------------------------------------------

plt.figure(figsize=(10, 6))

sns.histplot(
    data=df,
    x="Mileage (km/L)",
    bins=30,
    kde=True
)

plt.title("Distribution of Indian Vehicle Mileage")
plt.xlabel("Mileage (km/L)")
plt.ylabel("Number of Vehicles")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "mileage_distribution.png"),
    dpi=300
)

plt.close()


# --------------------------------------------------
# 2. VEHICLES BY YEAR
# --------------------------------------------------

plt.figure(figsize=(12, 6))

sns.countplot(
    data=df,
    x="Model year",
    order=sorted(df["Model year"].unique())
)

plt.title("Indian Vehicles by Manufacturing Year")
plt.xlabel("Model Year")
plt.ylabel("Number of Vehicles")

plt.xticks(rotation=90)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "vehicles_by_year.png"),
    dpi=300
)

plt.close()


# --------------------------------------------------
# 3. FUEL TYPE VS MILEAGE
# --------------------------------------------------

plt.figure(figsize=(9, 6))

sns.boxplot(
    data=df,
    x="Fuel type",
    y="Mileage (km/L)"
)

plt.title("Mileage by Fuel Type")
plt.xlabel("Fuel Type")
plt.ylabel("Mileage (km/L)")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "mileage_by_fuel_type.png"),
    dpi=300
)

plt.close()


# --------------------------------------------------
# 4. ENGINE SIZE VS MILEAGE
# --------------------------------------------------

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="Engine size (CC)",
    y="Mileage (km/L)",
    hue="Fuel type",
    alpha=0.5
)

plt.title("Engine Capacity vs Mileage")
plt.xlabel("Engine Capacity (CC)")
plt.ylabel("Mileage (km/L)")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "engine_size_vs_mileage.png"),
    dpi=300
)

plt.close()


# --------------------------------------------------
# 5. POWER VS MILEAGE
# --------------------------------------------------

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="Max power (BHP)",
    y="Mileage (km/L)",
    hue="Fuel type",
    alpha=0.5
)

plt.title("Maximum Power vs Mileage")
plt.xlabel("Maximum Power (BHP)")
plt.ylabel("Mileage (km/L)")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "power_vs_mileage.png"),
    dpi=300
)

plt.close()


# --------------------------------------------------
# 6. TRANSMISSION VS MILEAGE
# --------------------------------------------------

plt.figure(figsize=(9, 6))

sns.boxplot(
    data=df,
    x="Transmission",
    y="Mileage (km/L)"
)

plt.title("Mileage by Transmission Type")
plt.xlabel("Transmission")
plt.ylabel("Mileage (km/L)")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "mileage_by_transmission.png"),
    dpi=300
)

plt.close()


# --------------------------------------------------
# 7. CORRELATION HEATMAP
# --------------------------------------------------

numerical_columns = [
    "Model year",
    "Engine size (CC)",
    "Max power (BHP)",
    "Seats",
    "Mileage (km/L)"
]

correlation = df[numerical_columns].corr()

plt.figure(figsize=(9, 7))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Indian Vehicle Feature Correlation")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "correlation_heatmap.png"),
    dpi=300
)

plt.close()


# --------------------------------------------------
# SAVE EDA SUMMARY
# --------------------------------------------------

summary = df.groupby("Fuel type")["Mileage (km/L)"].agg([
    "count",
    "mean",
    "median",
    "std",
    "min",
    "max"
])

summary.to_csv(
    os.path.join(OUTPUT_DIR, "fuel_mileage_summary.csv")
)


print("\nINDIAN EDA COMPLETED")
print("=" * 60)

print(summary)

print("\nCharts saved in:", OUTPUT_DIR)
