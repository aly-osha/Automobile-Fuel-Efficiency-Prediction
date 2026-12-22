
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = (
    BASE_DIR
    / "dataset"
    / "global"
    / "processed"
    / "canada_conventional_cleaned.csv"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "global" / "eda"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

def load_data():

    print("Loading processed dataset...")

    df = pd.read_csv(DATA_PATH)

    print(f"Dataset shape: {df.shape}")

    return df


# --------------------------------------------------
# 3. BASIC DATASET ANALYSIS
# --------------------------------------------------

def analyse_data(df):

    print("\n" + "=" * 60)
    print("GLOBAL AUTOMOBILE DATASET: EDA")
    print("=" * 60)

    print("\nDataset information:")
    print(df.info())

    print("\nStatistical summary:")
    print(df.describe().round(2).to_string())

    print("\nFuel type distribution:")
    print(df["Fuel type"].value_counts().to_string())

    print("\nVehicles by model year:")
    print(
        df["Model year"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nTop 10 manufacturers:")
    print(df["Make"].value_counts().head(10).to_string())


# --------------------------------------------------
# 4. MPG DISTRIBUTION
# --------------------------------------------------

def plot_mpg_distribution(df):

    plt.figure(figsize=(10, 6))

    sns.histplot(
        data=df,
        x="combined_mpg_us",
        bins=35,
        kde=True
    )

    plt.title("Distribution of Automobile Fuel Efficiency")
    plt.xlabel("Fuel Efficiency (US MPG)")
    plt.ylabel("Number of Vehicles")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "mpg_distribution.png",
        dpi=300
    )

    plt.close()


# --------------------------------------------------
# 5. VEHICLES BY MODEL YEAR
# --------------------------------------------------

def plot_year_distribution(df):

    yearly_counts = (
        df["Model year"]
        .value_counts()
        .sort_index()
    )

    plt.figure(figsize=(12, 6))

    sns.lineplot(
        x=yearly_counts.index,
        y=yearly_counts.values,
        marker="o"
    )

    plt.title("Number of Vehicles by Model Year")
    plt.xlabel("Model Year")
    plt.ylabel("Number of Vehicles")

    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "vehicles_by_year.png",
        dpi=300
    )

    plt.close()


# --------------------------------------------------
# 6. FUEL TYPE DISTRIBUTION
# --------------------------------------------------

def plot_fuel_distribution(df):

    plt.figure(figsize=(9, 6))

    sns.countplot(
        data=df,
        x="Fuel type",
        order=df["Fuel type"].value_counts().index
    )

    plt.title("Vehicle Distribution by Fuel Type")
    plt.xlabel("Fuel Type")
    plt.ylabel("Number of Vehicles")

    plt.xticks(rotation=15)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "fuel_type_distribution.png",
        dpi=300
    )

    plt.close()


# --------------------------------------------------
# 7. ENGINE SIZE VS MPG
# --------------------------------------------------

def plot_engine_vs_mpg(df):

    plt.figure(figsize=(10, 6))

    sns.scatterplot(
        data=df,
        x="Engine size (L)",
        y="combined_mpg_us",
        hue="Fuel type",
        alpha=0.45
    )

    plt.title("Engine Size vs Fuel Efficiency")
    plt.xlabel("Engine Size (Litres)")
    plt.ylabel("Fuel Efficiency (US MPG)")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "engine_size_vs_mpg.png",
        dpi=300
    )

    plt.close()


# --------------------------------------------------
# 8. MPG BY FUEL TYPE
# --------------------------------------------------

def plot_mpg_by_fuel(df):

    plt.figure(figsize=(10, 6))

    sns.boxplot(
        data=df,
        x="Fuel type",
        y="combined_mpg_us"
    )

    plt.title("Fuel Efficiency Across Fuel Types")
    plt.xlabel("Fuel Type")
    plt.ylabel("Fuel Efficiency (US MPG)")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "mpg_by_fuel_type.png",
        dpi=300
    )

    plt.close()


# --------------------------------------------------
# 9. CORRELATION ANALYSIS
# --------------------------------------------------

def plot_correlation(df):

    numerical_columns = [
        "Model year",
        "Engine size (L)",
        "Cylinders",
        "City (L/100 km)",
        "Highway (L/100 km)",
        "Combined (L/100 km)",
        "combined_mpg_us"
    ]

    correlation = df[numerical_columns].corr()

    plt.figure(figsize=(11, 8))

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=0.5
    )

    plt.title("Correlation Between Numerical Features")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "correlation_heatmap.png",
        dpi=300
    )

    plt.close()


# --------------------------------------------------
# 10. MAIN FUNCTION
# --------------------------------------------------

def main():

    print("=" * 60)
    print("GLOBAL AUTOMOBILE EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    df = load_data()

    analyse_data(df)

    print("\nGenerating visualizations...")

    plot_mpg_distribution(df)
    plot_year_distribution(df)
    plot_fuel_distribution(df)
    plot_engine_vs_mpg(df)
    plot_mpg_by_fuel(df)
    plot_correlation(df)

    print("\nEDA completed successfully!")

    print(f"\nVisualizations saved in:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
