
import pandas as pd

DATA_PATH = (
    "dataset/global/processed/"
    "canada_conventional_cleaned.csv"
)

print("\nLoading Canadian cleaned dataset...")

df = pd.read_csv(DATA_PATH)

print("\n" + "=" * 70)
print("FEATURE CANDIDATE AUDIT")
print("=" * 70)

# --------------------------------------------------
# 1. Dataset overview
# --------------------------------------------------

print("\nDATASET INFORMATION")
print("-" * 70)

print(f"Records: {len(df)}")
print(f"Columns: {len(df.columns)}")
print(f"Years: {df['Model year'].min()} - {df['Model year'].max()}")

print("\nAvailable columns:")

for column in df.columns:
    print(f" - {column}")

# --------------------------------------------------
# 2. Feature statistics
# --------------------------------------------------

print("\nFEATURE STATISTICS")
print("-" * 70)

feature_summary = []

for column in df.columns:

    feature_summary.append({
        "Feature": column,
        "Data Type": str(df[column].dtype),
        "Missing Values": df[column].isna().sum(),
        "Unique Values": df[column].nunique(),
        "Unique Percentage": round(
            df[column].nunique() / len(df) * 100, 2
        )
    })

summary_df = pd.DataFrame(feature_summary)

print(summary_df.to_string(index=False))

# --------------------------------------------------
# 3. Inspect Model feature
# --------------------------------------------------

print("\nMODEL FEATURE ANALYSIS")
print("-" * 70)

if "Model" in df.columns:

    print(f"Unique vehicle models: {df['Model'].nunique()}")

    print("\nMost common model names:")

    print(
        df["Model"]
        .value_counts()
        .head(20)
        .to_string()
    )

    print("\nSample model names:")

    for value in df["Model"].dropna().unique()[:30]:
        print(f" - {value}")

else:

    print("Model column is not available.")

# --------------------------------------------------
# 4. Temporal train-test split
# --------------------------------------------------

train_df = df[df["Model year"] < 2024].copy()

test_df = df[df["Model year"] >= 2024].copy()

print("\nTEMPORAL SPLIT")
print("-" * 70)

print(f"Training records: {len(train_df)}")
print(f"Testing records: {len(test_df)}")

# --------------------------------------------------
# 5. Check unseen model names
# --------------------------------------------------

if "Model" in df.columns:

    train_models = set(
        train_df["Model"].dropna().unique()
    )

    test_models = set(
        test_df["Model"].dropna().unique()
    )

    unseen_models = test_models - train_models

    print("\nMODEL GENERALISATION")
    print("-" * 70)

    print(f"Training unique models: {len(train_models)}")
    print(f"Testing unique models: {len(test_models)}")
    print(f"Unseen test models: {len(unseen_models)}")

    print("\nSample unseen models:")

    for model_name in sorted(unseen_models)[:30]:
        print(f" - {model_name}")

# --------------------------------------------------
# 6. Check other categorical features
# --------------------------------------------------

categorical_features = [
    "Make",
    "Vehicle class",
    "Transmission",
    "Fuel type"
]

print("\nCATEGORICAL FEATURE GENERALISATION")
print("-" * 70)

for column in categorical_features:

    if column not in df.columns:
        continue

    train_values = set(
        train_df[column].dropna().unique()
    )

    test_values = set(
        test_df[column].dropna().unique()
    )

    unseen = test_values - train_values

    print(f"\n{column}")
    print(f"Training categories: {len(train_values)}")
    print(f"Testing categories: {len(test_values)}")
    print(f"Unseen categories: {len(unseen)}")

    if unseen:
        print("Unseen values:", sorted(unseen))

# --------------------------------------------------
# 7. Check possible additional numerical features
# --------------------------------------------------

print("\nADDITIONAL NUMERICAL FEATURES")
print("-" * 70)

possible_numeric = [
    "City (L/100 km)",
    "Highway (L/100 km)",
    "CO2 emissions (g/km)",
    "CO2 rating",
    "Smog rating"
]

for column in possible_numeric:

    if column in df.columns:

        print(
            f"{column}: "
            f"{df[column].dtype}, "
            f"{df[column].nunique()} unique values"
        )

    else:

        print(f"{column}: Not available")

print("\nFEATURE AUDIT COMPLETED!")
