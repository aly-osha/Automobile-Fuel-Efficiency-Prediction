
import pandas as pd
import re

DATA_PATH = "dataset/india/Car details v3.csv"


def extract_mileage(value):

    if pd.isna(value):
        return None, None

    value = str(value).strip().lower()

    match = re.search(r"\d+(?:\.\d+)?", value)

    if not match:
        return None, None

    number = float(match.group())

    if "km/kg" in value:
        unit = "km/kg"
    elif "kmpl" in value or "km/l" in value:
        unit = "km/L"
    else:
        unit = "unknown"

    return number, unit


print("\nLoading Indian dataset...")

df = pd.read_csv(DATA_PATH)

extracted = df["mileage"].apply(extract_mileage)

df["mileage_numeric"] = extracted.apply(lambda x: x[0])
df["mileage_unit"] = extracted.apply(lambda x: x[1])


# --------------------------------------------------
# 1. FUEL TYPE VS MILEAGE UNIT
# --------------------------------------------------

print("\nFUEL TYPE VS MILEAGE UNIT")
print("=" * 75)

print(
    pd.crosstab(
        df["fuel"],
        df["mileage_unit"],
        margins=True,
        dropna=False
    ).to_string()
)


# --------------------------------------------------
# 2. ZERO MILEAGE RECORDS
# --------------------------------------------------

zero_df = df[df["mileage_numeric"] == 0]

print("\nZERO MILEAGE RECORDS")
print("=" * 75)

print("Count:", len(zero_df))

if len(zero_df) > 0:
    print(
        zero_df[
            ["name", "fuel", "mileage", "engine", "max_power"]
        ].to_string(index=False)
    )


# --------------------------------------------------
# 3. VERY LOW AND HIGH MILEAGE
# --------------------------------------------------

print("\nLOW MILEAGE RECORDS (0 < mileage < 5)")
print("=" * 75)

low_df = df[
    (df["mileage_numeric"] > 0) &
    (df["mileage_numeric"] < 5)
]

print("Count:", len(low_df))

print(
    low_df[
        ["name", "fuel", "mileage", "engine"]
    ].to_string(index=False)
)


print("\nHIGH MILEAGE RECORDS (> 35)")
print("=" * 75)

high_df = df[df["mileage_numeric"] > 35]

print("Count:", len(high_df))

print(
    high_df[
        ["name", "fuel", "mileage", "engine"]
    ].to_string(index=False)
)


# --------------------------------------------------
# 4. UNIT AND FUEL INCONSISTENCIES
# --------------------------------------------------

print("\nKM/KG RECORDS BY FUEL TYPE")
print("=" * 75)

kmkg_df = df[df["mileage_unit"] == "km/kg"]

print(
    kmkg_df[
        ["name", "fuel", "mileage", "engine"]
    ].to_string(index=False)
)


# --------------------------------------------------
# 5. SUMMARY
# --------------------------------------------------

print("\nINVESTIGATION SUMMARY")
print("=" * 75)

print("Total records:", len(df))
print("Zero mileage:", len(zero_df))
print("Below 5:", len(low_df))
print("Above 35:", len(high_df))
print("km/kg records:", len(kmkg_df))

print("\nInvestigation completed.")
