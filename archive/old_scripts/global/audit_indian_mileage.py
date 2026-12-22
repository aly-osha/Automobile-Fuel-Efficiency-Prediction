
import pandas as pd
import re

DATA_PATH = "dataset/india/Car details v3.csv"

print("\nLoading Indian vehicle dataset...")

df = pd.read_csv(DATA_PATH)

print("\nOriginal shape:", df.shape)

print("\nFuel type distribution:")
print(df["fuel"].value_counts(dropna=False))

print("\nMileage missing:", df["mileage"].isna().sum())

print("\nMileage examples:")
print(df["mileage"].dropna().head(30).to_string(index=False))


# --------------------------------------------------
# EXTRACT NUMERIC MILEAGE AND UNIT
# --------------------------------------------------

def extract_mileage(value):

    if pd.isna(value):
        return None, None

    value = str(value).strip().lower()

    number_match = re.search(r"\d+(?:\.\d+)?", value)

    if not number_match:
        return None, None

    number = float(number_match.group())

    if "km/kg" in value:
        unit = "km/kg"

    elif "kmpl" in value or "km/l" in value:
        unit = "km/L"

    else:
        unit = "unknown"

    return number, unit


extracted = df["mileage"].apply(extract_mileage)

df["mileage_numeric"] = extracted.apply(lambda x: x[0])
df["mileage_unit"] = extracted.apply(lambda x: x[1])


print("\nMILEAGE UNIT DISTRIBUTION")
print("=" * 60)

print(
    df["mileage_unit"]
    .value_counts(dropna=False)
    .to_string()
)


print("\nMILEAGE STATISTICS BY UNIT")
print("=" * 60)

print(
    df.groupby("mileage_unit", dropna=False)["mileage_numeric"]
    .describe()
    .to_string()
)


print("\nMILEAGE BY FUEL TYPE")
print("=" * 60)

print(
    df.groupby("fuel")["mileage_numeric"]
    .describe()
    .to_string()
)


print("\nMISSING AND INVALID MILEAGE")

print("Missing mileage:", df["mileage_numeric"].isna().sum())

print(
    "Unknown unit records:",
    (df["mileage_unit"] == "unknown").sum()
)


# Save audit
output_path = "outputs/global/india_audit/indian_mileage_analysis.csv"

import os
os.makedirs("outputs/global/india_audit", exist_ok=True)

df.to_csv(output_path, index=False)

print("\nAudit saved:", output_path)
