
from pathlib import Path

import pandas as pd
import numpy as np


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    ROOT_DIR
    / "dataset"
    / "india"
    / "processed"
    / "indian_conventional_cleaned.csv"
)

OUTPUT_DIR = (
    ROOT_DIR
    / "outputs"
    / "global"
    / "india"
    / "data_quality"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD DATASET
# ============================================================

print("\nLoading Indian cleaned dataset...")

df = pd.read_csv(DATASET_PATH)

print(f"\nDataset shape: {df.shape}")
print("\nColumns:")
print(df.columns.tolist())


# ============================================================
# BASIC DATA QUALITY
# ============================================================

print("\n" + "=" * 75)
print("1. BASIC DATA QUALITY")
print("=" * 75)

print("\nMissing values:")

missing = df.isnull().sum()

print(missing[missing > 0].to_string() if missing.any() else "No missing values.")

print(f"\nExact duplicate rows: {df.duplicated().sum()}")

print("\nData types:")
print(df.dtypes.to_string())

print("\nNumerical summary:")
print(df.describe().round(2).to_string())


# ============================================================
# 2. HYBRID VEHICLE INVESTIGATION
# ============================================================

print("\n" + "=" * 75)
print("2. HYBRID VEHICLE INVESTIGATION")
print("=" * 75)

if "Model" in df.columns:

    hybrid_pattern = (
        r"hybrid|strong hybrid|mild hybrid|plug.?in|phev|hev|"
        r"self.?charging|electric hybrid"
    )

    hybrid_mask = df["Model"].astype(str).str.contains(
        hybrid_pattern,
        case=False,
        regex=True,
        na=False,
    )

    hybrid_records = df[hybrid_mask].copy()

    print(f"\nHybrid-labelled records: {len(hybrid_records)}")

    if not hybrid_records.empty:

        print("\nHybrid records by fuel type:")
        print(hybrid_records["Fuel type"].value_counts().to_string())

        print("\nHybrid records:")
        print(
            hybrid_records[
                [
                    column
                    for column in [
                        "Model",
                        "Make",
                        "Model year",
                        "Fuel type",
                        "Transmission",
                        "Mileage (km/L)",
                    ]
                    if column in hybrid_records.columns
                ]
            ].to_string(index=False)
        )

        hybrid_records.to_csv(
            OUTPUT_DIR / "hybrid_labelled_records.csv",
            index=False,
        )

    else:
        print("No hybrid-labelled model names found.")

else:
    print("Model column not found.")


# ============================================================
# 3. DUPLICATE RECORD INVESTIGATION
# ============================================================

print("\n" + "=" * 75)
print("3. DUPLICATE RECORD INVESTIGATION")
print("=" * 75)

exact_duplicates = df[df.duplicated(keep=False)].copy()

print(f"\nRows involved in exact duplicates: {len(exact_duplicates)}")

if not exact_duplicates.empty:

    exact_duplicates = exact_duplicates.sort_values(
        by=list(df.columns)
    )

    exact_duplicates.to_csv(
        OUTPUT_DIR / "exact_duplicate_records.csv",
        index=False,
    )


# ============================================================
# 4. DUPLICATE VEHICLE CONFIGURATIONS
# ============================================================

print("\n" + "=" * 75)
print("4. DUPLICATE VEHICLE CONFIGURATIONS")
print("=" * 75)

configuration_columns = [
    "Model",
    "Model year",
    "Fuel type",
    "Transmission",
    "Engine size (CC)",
    "Max power (BHP)",
    "Seats",
]

available_configuration_columns = [
    column
    for column in configuration_columns
    if column in df.columns
]

configuration_groups = (
    df.groupby(available_configuration_columns, dropna=False)
    .agg(
        Records=("Mileage (km/L)", "size"),
        Distinct_Mileage=("Mileage (km/L)", "nunique"),
        Minimum_Mileage=("Mileage (km/L)", "min"),
        Maximum_Mileage=("Mileage (km/L)", "max"),
        Mean_Mileage=("Mileage (km/L)", "mean"),
        Make_Count=("Make", "nunique"),
    )
    .reset_index()
)

repeated_configurations = configuration_groups[
    configuration_groups["Records"] > 1
].copy()

print(
    f"\nRepeated vehicle configurations: "
    f"{len(repeated_configurations)}"
)

print(
    f"Configurations with different mileage values: "
    f"{(repeated_configurations['Distinct_Mileage'] > 1).sum()}"
)

print("\nTop repeated configurations:")

print(
    repeated_configurations.sort_values(
        by="Records",
        ascending=False,
    ).head(20).to_string(index=False)
)

repeated_configurations.to_csv(
    OUTPUT_DIR / "repeated_vehicle_configurations.csv",
    index=False,
)


# ============================================================
# 5. MAKE AND MODEL NAMING INVESTIGATION
# ============================================================

print("\n" + "=" * 75)
print("5. MAKE AND MODEL NAMING INVESTIGATION")
print("=" * 75)

if "Make" in df.columns and "Model" in df.columns:

    print("\nVehicle counts by Make:")
    print(df["Make"].value_counts().head(30).to_string())

    make_model_counts = (
        df.groupby("Make")["Model"]
        .nunique()
        .sort_values(ascending=False)
    )

    print("\nDistinct models per manufacturer:")
    print(make_model_counts.head(30).to_string())

    model_make_groups = (
        df.groupby("Model")["Make"]
        .nunique()
    )

    inconsistent_models = model_make_groups[
        model_make_groups > 1
    ]

    print(
        f"\nModel names associated with multiple makes: "
        f"{len(inconsistent_models)}"
    )

    if not inconsistent_models.empty:

        inconsistent_records = df[
            df["Model"].isin(inconsistent_models.index)
        ].copy()

        inconsistent_records.to_csv(
            OUTPUT_DIR / "model_make_inconsistencies.csv",
            index=False,
        )


# ============================================================
# 6. MILEAGE OUTLIER INVESTIGATION
# ============================================================

print("\n" + "=" * 75)
print("6. MILEAGE OUTLIER INVESTIGATION")
print("=" * 75)

mileage = df["Mileage (km/L)"]

q1 = mileage.quantile(0.25)
q3 = mileage.quantile(0.75)

iqr = q3 - q1

lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr

outlier_mask = (
    (mileage < lower_bound)
    | (mileage > upper_bound)
)

outliers = df[outlier_mask].copy()

print(f"\nQ1: {q1:.2f}")
print(f"Q3: {q3:.2f}")
print(f"IQR: {iqr:.2f}")
print(f"Lower bound: {lower_bound:.2f}")
print(f"Upper bound: {upper_bound:.2f}")

print(f"\nPotential mileage outliers: {len(outliers)}")

if not outliers.empty:

    print("\nHighest mileage records:")

    print(
        outliers.sort_values(
            by="Mileage (km/L)",
            ascending=False,
        ).head(20).to_string(index=False)
    )

    outliers.to_csv(
        OUTPUT_DIR / "potential_mileage_outliers.csv",
        index=False,
    )


# ============================================================
# 7. MILEAGE BY FUEL AND TRANSMISSION
# ============================================================

print("\n" + "=" * 75)
print("7. MILEAGE DISTRIBUTION BY CATEGORY")
print("=" * 75)

for category in ["Fuel type", "Transmission"]:

    if category in df.columns:

        summary = (
            df.groupby(category)["Mileage (km/L)"]
            .agg(
                Records="count",
                Mean="mean",
                Median="median",
                Std="std",
                Minimum="min",
                Maximum="max",
            )
            .round(3)
        )

        print(f"\n{category}:")
        print(summary.to_string())

        summary.to_csv(
            OUTPUT_DIR
            / f"mileage_summary_{category.lower().replace(' ', '_')}.csv"
        )


# ============================================================
# 8. REPEATED MODEL CONFIGURATIONS ACROSS YEARS
# ============================================================

print("\n" + "=" * 75)
print("8. REPEATED CONFIGURATIONS ACROSS YEARS")
print("=" * 75)

year_configuration_columns = [
    "Model",
    "Fuel type",
    "Transmission",
    "Engine size (CC)",
    "Max power (BHP)",
    "Seats",
]

available_year_columns = [
    column
    for column in year_configuration_columns
    if column in df.columns
]

year_groups = (
    df.groupby(available_year_columns, dropna=False)
    .agg(
        Records=("Mileage (km/L)", "size"),
        Year_Count=("Model year", "nunique"),
        First_Year=("Model year", "min"),
        Last_Year=("Model year", "max"),
        Mean_Mileage=("Mileage (km/L)", "mean"),
    )
    .reset_index()
)

multiple_year_configurations = year_groups[
    year_groups["Year_Count"] > 1
].copy()

print(
    f"\nConfigurations appearing across multiple years: "
    f"{len(multiple_year_configurations)}"
)

print("\nTop examples:")

print(
    multiple_year_configurations.sort_values(
        by="Year_Count",
        ascending=False,
    ).head(20).to_string(index=False)
)

multiple_year_configurations.to_csv(
    OUTPUT_DIR / "configurations_across_years.csv",
    index=False,
)


# ============================================================
# 9. FINAL DATA QUALITY SUMMARY
# ============================================================

summary = {
    "Total_Records": len(df),
    "Total_Columns": len(df.columns),
    "Missing_Values": int(df.isnull().sum().sum()),
    "Exact_Duplicate_Rows": int(df.duplicated().sum()),
    "Hybrid_Labelled_Records": (
        int(hybrid_mask.sum())
        if "Model" in df.columns
        else 0
    ),
    "Repeated_Configurations": len(repeated_configurations),
    "Configurations_With_Different_Mileage": int(
        (repeated_configurations["Distinct_Mileage"] > 1).sum()
    ),
    "Potential_Mileage_Outliers": len(outliers),
    "Configurations_Across_Years": len(
        multiple_year_configurations
    ),
}

summary_df = pd.DataFrame(
    list(summary.items()),
    columns=["Metric", "Value"],
)

summary_df.to_csv(
    OUTPUT_DIR / "indian_data_quality_summary.csv",
    index=False,
)

print("\n" + "=" * 75)
print("FINAL DATA QUALITY SUMMARY")
print("=" * 75)

print(summary_df.to_string(index=False))

print("\nDATA QUALITY INVESTIGATION COMPLETED")

print(f"\nResults saved to:\n{OUTPUT_DIR}")
