
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


warnings.filterwarnings("ignore")

# ============================================================
# PATH CONFIGURATION
# ============================================================

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

DATA_PATH = os.path.join(
    ROOT,
    "dataset/global/processed/global_model_ready.csv"
)

OUTPUT_DIR = os.path.join(
    ROOT,
    "outputs/global/eda"
)

FIGURE_DIR = os.path.join(
    OUTPUT_DIR,
    "figures"
)

REPORT_DIR = os.path.join(
    OUTPUT_DIR,
    "reports"
)

os.makedirs(FIGURE_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="Set2")


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("\nLOADING GLOBAL DATASET")

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(DATA_PATH)

    df = pd.read_csv(DATA_PATH)

    print(f"Dataset shape: {df.shape}")
    print(f"Regions: {df['region'].unique().tolist()}")

    return df


# ============================================================
# BASIC DATASET INFORMATION
# ============================================================

def basic_analysis(df):

    print("\nBASIC DATASET ANALYSIS")

    report_path = os.path.join(
        REPORT_DIR,
        "basic_dataset_information.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("GLOBAL DATASET INFORMATION\n")
        file.write("=" * 60 + "\n\n")

        file.write(f"Shape: {df.shape}\n\n")

        file.write("DATA TYPES\n")
        file.write(str(df.dtypes))

        file.write("\n\nMISSING VALUES\n")
        file.write(str(df.isnull().sum()))

        file.write("\n\nNUMERICAL SUMMARY\n")
        file.write(str(df.describe()))

        file.write("\n\nCATEGORICAL SUMMARY\n")
        file.write(
            str(
                df.select_dtypes(
                    include=["object"]
                ).describe()
            )
        )

        file.write("\n\nREGIONAL COUNTS\n")
        file.write(str(df["region"].value_counts()))

    print(f"Saved: {report_path}")


# ============================================================
# REGIONAL DISTRIBUTION
# ============================================================

def regional_analysis(df):

    print("\nREGIONAL DISTRIBUTION ANALYSIS")

    counts = df["region"].value_counts()

    counts.to_csv(
        os.path.join(
            REPORT_DIR,
            "regional_record_counts.csv"
        )
    )

    plt.figure(figsize=(9, 6))

    sns.countplot(
        data=df,
        x="region",
        order=counts.index
    )

    plt.title("Number of Vehicles by Region")
    plt.xlabel("Region")
    plt.ylabel("Number of Records")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            FIGURE_DIR,
            "regional_record_distribution.png"
        ),
        dpi=300
    )

    plt.close()


# ============================================================
# TARGET VARIABLE ANALYSIS
# ============================================================

def target_analysis(df):

    print("\nFUEL EFFICIENCY ANALYSIS")

    summary = (
        df.groupby("region")["combined_mpg"]
        .describe()
        .round(2)
    )

    summary.to_csv(
        os.path.join(
            REPORT_DIR,
            "regional_mpg_statistics.csv"
        )
    )

    # Overall distribution
    plt.figure(figsize=(10, 6))

    sns.histplot(
        data=df,
        x="combined_mpg",
        bins=40,
        kde=True
    )

    plt.title("Global Fuel Efficiency Distribution")
    plt.xlabel("Combined Fuel Efficiency (US MPG)")
    plt.ylabel("Frequency")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            FIGURE_DIR,
            "global_mpg_distribution.png"
        ),
        dpi=300
    )

    plt.close()

    # Regional distribution
    plt.figure(figsize=(10, 6))

    sns.boxplot(
        data=df,
        x="region",
        y="combined_mpg"
    )

    plt.title("Fuel Efficiency Distribution by Region")
    plt.xlabel("Region")
    plt.ylabel("Combined Fuel Efficiency (US MPG)")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            FIGURE_DIR,
            "regional_mpg_boxplot.png"
        ),
        dpi=300
    )

    plt.close()

    # Violin plot
    plt.figure(figsize=(10, 6))

    sns.violinplot(
        data=df,
        x="region",
        y="combined_mpg",
        inner="quartile"
    )

    plt.title("Regional Fuel Efficiency Distribution")
    plt.xlabel("Region")
    plt.ylabel("Combined Fuel Efficiency (US MPG)")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            FIGURE_DIR,
            "regional_mpg_violinplot.png"
        ),
        dpi=300
    )

    plt.close()


# ============================================================
# ENGINE SIZE ANALYSIS
# ============================================================

def engine_analysis(df):

    print("\nENGINE SIZE ANALYSIS")

    summary = (
        df.groupby("region")["engine_size_l"]
        .describe()
        .round(2)
    )

    summary.to_csv(
        os.path.join(
            REPORT_DIR,
            "regional_engine_statistics.csv"
        )
    )

    plt.figure(figsize=(10, 6))

    sns.boxplot(
        data=df,
        x="region",
        y="engine_size_l"
    )

    plt.title("Engine Size by Region")
    plt.xlabel("Region")
    plt.ylabel("Engine Size (Litres)")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            FIGURE_DIR,
            "regional_engine_size_boxplot.png"
        ),
        dpi=300
    )

    plt.close()

    plt.figure(figsize=(10, 6))

    sns.scatterplot(
        data=df.sample(
            min(5000, len(df)),
            random_state=42
        ),
        x="engine_size_l",
        y="combined_mpg",
        hue="region",
        alpha=0.6
    )

    plt.title("Engine Size vs Fuel Efficiency")
    plt.xlabel("Engine Size (Litres)")
    plt.ylabel("Combined Fuel Efficiency (US MPG)")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            FIGURE_DIR,
            "engine_size_vs_mpg.png"
        ),
        dpi=300
    )

    plt.close()


# ============================================================
# TRANSMISSION ANALYSIS
# ============================================================

def transmission_analysis(df):

    print("\nTRANSMISSION ANALYSIS")

    counts = pd.crosstab(
        df["region"],
        df["transmission"]
    )

    counts.to_csv(
        os.path.join(
            REPORT_DIR,
            "transmission_distribution.csv"
        )
    )

    plt.figure(figsize=(10, 6))

    sns.countplot(
        data=df,
        x="region",
        hue="transmission"
    )

    plt.title("Transmission Distribution by Region")
    plt.xlabel("Region")
    plt.ylabel("Number of Records")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            FIGURE_DIR,
            "regional_transmission_distribution.png"
        ),
        dpi=300
    )

    plt.close()

    # Regional percentages
    percentages = pd.crosstab(
        df["region"],
        df["transmission"],
        normalize="index"
    ) * 100

    percentages.round(2).to_csv(
        os.path.join(
            REPORT_DIR,
            "regional_transmission_percentages.csv"
        )
    )


# ============================================================
# FUEL TYPE ANALYSIS
# ============================================================

def fuel_analysis(df):

    print("\nFUEL TYPE ANALYSIS")

    counts = pd.crosstab(
        df["region"],
        df["fuel_type"]
    )

    counts.to_csv(
        os.path.join(
            REPORT_DIR,
            "fuel_type_distribution.csv"
        )
    )

    plt.figure(figsize=(11, 6))

    sns.countplot(
        data=df,
        x="region",
        hue="fuel_type"
    )

    plt.title("Fuel Type Distribution by Region")
    plt.xlabel("Region")
    plt.ylabel("Number of Records")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            FIGURE_DIR,
            "regional_fuel_type_distribution.png"
        ),
        dpi=300
    )

    plt.close()

    percentages = pd.crosstab(
        df["region"],
        df["fuel_type"],
        normalize="index"
    ) * 100

    percentages.round(2).to_csv(
        os.path.join(
            REPORT_DIR,
            "regional_fuel_type_percentages.csv"
        )
    )


# ============================================================
# MODEL YEAR ANALYSIS
# ============================================================

def year_analysis(df):

    print("\nMODEL YEAR ANALYSIS")

    yearly = (
        df.groupby(
            ["region", "model_year"]
        )
        .size()
        .reset_index(name="record_count")
    )

    yearly.to_csv(
        os.path.join(
            REPORT_DIR,
            "regional_yearly_record_counts.csv"
        ),
        index=False
    )

    plt.figure(figsize=(12, 6))

    sns.lineplot(
        data=yearly,
        x="model_year",
        y="record_count",
        hue="region",
        marker="o"
    )

    plt.title("Vehicle Records Across Model Years")
    plt.xlabel("Model Year")
    plt.ylabel("Number of Records")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            FIGURE_DIR,
            "regional_yearly_distribution.png"
        ),
        dpi=300
    )

    plt.close()

    # MPG trend by year
    yearly_mpg = (
        df.groupby(
            ["region", "model_year"]
        )["combined_mpg"]
        .mean()
        .reset_index()
    )

    yearly_mpg.to_csv(
        os.path.join(
            REPORT_DIR,
            "regional_yearly_mpg.csv"
        ),
        index=False
    )

    plt.figure(figsize=(12, 6))

    sns.lineplot(
        data=yearly_mpg,
        x="model_year",
        y="combined_mpg",
        hue="region",
        marker="o"
    )

    plt.title("Average Fuel Efficiency Across Model Years")
    plt.xlabel("Model Year")
    plt.ylabel("Average Combined MPG")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            FIGURE_DIR,
            "regional_yearly_mpg_trend.png"
        ),
        dpi=300
    )

    plt.close()


# ============================================================
# CORRELATION ANALYSIS
# ============================================================

def correlation_analysis(df):

    print("\nCORRELATION ANALYSIS")

    numeric_columns = [
        "model_year",
        "engine_size_l",
        "combined_mpg"
    ]

    correlation = df[numeric_columns].corr()

    correlation.to_csv(
        os.path.join(
            REPORT_DIR,
            "numeric_correlation_matrix.csv"
        )
    )

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5
    )

    plt.title("Numerical Feature Correlation Matrix")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            FIGURE_DIR,
            "correlation_heatmap.png"
        ),
        dpi=300
    )

    plt.close()


# ============================================================
# REGION AND TRANSMISSION MPG COMPARISON
# ============================================================

def categorical_target_analysis(df):

    print("\nCATEGORICAL FEATURE AND MPG ANALYSIS")

    transmission_mpg = (
        df.groupby(
            ["region", "transmission"]
        )["combined_mpg"]
        .agg(["count", "mean", "median"])
        .round(2)
    )

    transmission_mpg.to_csv(
        os.path.join(
            REPORT_DIR,
            "mpg_by_region_and_transmission.csv"
        )
    )

    fuel_mpg = (
        df.groupby(
            ["region", "fuel_type"]
        )["combined_mpg"]
        .agg(["count", "mean", "median"])
        .round(2)
    )

    fuel_mpg.to_csv(
        os.path.join(
            REPORT_DIR,
            "mpg_by_region_and_fuel_type.csv"
        )
    )

    plt.figure(figsize=(11, 6))

    sns.barplot(
        data=df,
        x="region",
        y="combined_mpg",
        hue="transmission",
        errorbar=None
    )

    plt.title("Average MPG by Region and Transmission")
    plt.xlabel("Region")
    plt.ylabel("Average Combined MPG")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            FIGURE_DIR,
            "mpg_by_region_transmission.png"
        ),
        dpi=300
    )

    plt.close()

    plt.figure(figsize=(11, 6))

    sns.barplot(
        data=df,
        x="region",
        y="combined_mpg",
        hue="fuel_type",
        errorbar=None
    )

    plt.title("Average MPG by Region and Fuel Type")
    plt.xlabel("Region")
    plt.ylabel("Average Combined MPG")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            FIGURE_DIR,
            "mpg_by_region_fuel_type.png"
        ),
        dpi=300
    )

    plt.close()


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("GLOBAL DATASET EXPLORATORY DATA ANALYSIS")
    print("=" * 75)

    df = load_data()

    basic_analysis(df)

    regional_analysis(df)

    target_analysis(df)

    engine_analysis(df)

    transmission_analysis(df)

    fuel_analysis(df)

    year_analysis(df)

    correlation_analysis(df)

    categorical_target_analysis(df)

    print("\n" + "=" * 75)
    print("GLOBAL DATASET EDA COMPLETED")
    print("=" * 75)

    print(f"\nFigures saved in:\n{FIGURE_DIR}")
    print(f"\nReports saved in:\n{REPORT_DIR}")


if __name__ == "__main__":
    main()
