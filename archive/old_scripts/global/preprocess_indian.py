
import os
import re
import pandas as pd

# --------------------------------------------------
# PATHS
# --------------------------------------------------

INPUT_PATH = "dataset/india/Car details v3.csv"

OUTPUT_DIR = "dataset/india/processed"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("\nLoading Indian vehicle dataset...")

df = pd.read_csv(INPUT_PATH)

original_count = len(df)

print("Original records:", original_count)


# --------------------------------------------------
# EXTRACT NUMERICAL VALUES
# --------------------------------------------------

def extract_number(value):

    if pd.isna(value):
        return None

    match = re.search(
        r"\d+(?:\.\d+)?",
        str(value)
    )

    if match:
        return float(match.group())

    return None


# --------------------------------------------------
# EXTRACT MILEAGE AND UNIT
# --------------------------------------------------

def extract_mileage(value):

    if pd.isna(value):
        return None, None

    value = str(value).strip().lower()

    number = extract_number(value)

    if number is None:
        return None, None

    if "km/kg" in value:
        unit = "km/kg"

    elif "kmpl" in value or "km/l" in value:
        unit = "km/L"

    else:
        unit = "unknown"

    return number, unit


mileage_results = df["mileage"].apply(extract_mileage)

df["Mileage"] = mileage_results.apply(
    lambda x: x[0]
)

df["Mileage_Unit"] = mileage_results.apply(
    lambda x: x[1]
)


# --------------------------------------------------
# CONVERT ENGINE AND POWER
# --------------------------------------------------

df["Engine_CC"] = df["engine"].apply(extract_number)

df["Max_Power_BHP"] = df["max_power"].apply(
    extract_number
)

df["Seats"] = pd.to_numeric(
    df["seats"],
    errors="coerce"
)

df["Year"] = pd.to_numeric(
    df["year"],
    errors="coerce"
)


# --------------------------------------------------
# CLEAN TEXT
# --------------------------------------------------

df["Fuel"] = (
    df["fuel"]
    .astype("string")
    .str.strip()
    .str.title()
)

df["Transmission"] = (
    df["transmission"]
    .astype("string")
    .str.strip()
    .str.title()
)

df["Make"] = (
    df["name"]
    .astype("string")
    .str.strip()
    .str.split()
    .str[0]
    .str.title()
)


# --------------------------------------------------
# FILTER RECORDS
# --------------------------------------------------

print("\nStarting cleaning...")

# Keep only Petrol and Diesel for the initial km/L model
df = df[
    df["Fuel"].isin(["Petrol", "Diesel"])
].copy()

# Keep records with km/L
df = df[
    df["Mileage_Unit"] == "km/L"
].copy()

# Remove missing and zero mileage
df = df[
    df["Mileage"].notna() &
    (df["Mileage"] > 0)
].copy()

# Remove missing essential specifications
required_columns = [
    "Year",
    "Engine_CC",
    "Max_Power_BHP",
    "Seats",
    "Transmission",
    "Fuel",
    "Mileage"
]

df = df.dropna(
    subset=required_columns
)

# Remove exact duplicate records
# Remove only completely identical records
before_duplicates = len(df)

df = df.drop_duplicates()

removed_duplicates = before_duplicates - len(df)

print("Exact duplicate records removed:", removed_duplicates)


# --------------------------------------------------
# FINAL DATASET
# --------------------------------------------------

final_columns = [
    "name",
    "Make",
    "Year",
    "Fuel",
    "Transmission",
    "Engine_CC",
    "Max_Power_BHP",
    "Seats",
    "Mileage"
]

cleaned_df = df[final_columns].copy()

cleaned_df = cleaned_df.rename(columns={
    "name": "Model",
    "Year": "Model year",
    "Fuel": "Fuel type",
    "Transmission": "Transmission",
    "Engine_CC": "Engine size (CC)",
    "Max_Power_BHP": "Max power (BHP)",
    "Seats": "Seats",
    "Mileage": "Mileage (km/L)"
})


# --------------------------------------------------
# SAVE
# --------------------------------------------------

output_path = os.path.join(
    OUTPUT_DIR,
    "indian_conventional_cleaned.csv"
)

cleaned_df.to_csv(
    output_path,
    index=False
)


# --------------------------------------------------
# REPORT
# --------------------------------------------------

print("\nINDIAN DATA CLEANING SUMMARY")
print("=" * 65)

print("Original records:", original_count)
print("Final records:", len(cleaned_df))
print("Removed records:", original_count - len(cleaned_df))

print("\nFuel distribution:")
print(cleaned_df["Fuel type"].value_counts())

print("\nMileage statistics:")
print(
    cleaned_df["Mileage (km/L)"].describe()
)

print("\nMissing values:")
print(cleaned_df.isnull().sum())

print("\nSaved:", output_path)
