
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent


def audit_india():
    path = BASE_DIR / "dataset/india/Car details v3.csv"
    df = pd.read_csv(path)

    print("\n" + "=" * 65)
    print("INDIA DATA QUALITY AUDIT")
    print("=" * 65)

    # Extract numerical mileage
    df["mileage_value"] = pd.to_numeric(
        df["mileage"].str.extract(r"(\d+(?:\.\d+)?)")[0],
        errors="coerce"
    )

    df["mileage_unit"] = df["mileage"].str.extract(
        r"([a-zA-Z/]+)\s*$"
    )[0]

    # Initial scope: Petrol and Diesel
    selected = df[
        df["fuel"].isin(["Petrol", "Diesel"])
        & (df["mileage_unit"] == "kmpl")
    ].copy()

    print("\nOriginal records:", len(df))
    print("Petrol/Diesel records:", len(df[df["fuel"].isin(["Petrol", "Diesel"])]))
    print("Selected kmpl records:", len(selected))

    print("\nSelected fuel distribution:")
    print(selected["fuel"].value_counts())

    print("\nMileage statistics:")
    print(selected["mileage_value"].describe())

    print("\nZero mileage records:")
    print(selected[selected["mileage_value"] == 0][
        ["name", "year", "fuel", "mileage"]
    ].to_string(index=False))

    print("\nNon-positive mileage count:")
    print((selected["mileage_value"] <= 0).sum())

    print("\nMissing values in selected features:")
    features = [
        "year", "fuel", "transmission",
        "engine", "max_power", "seats", "mileage_value"
    ]
    print(selected[features].isnull().sum())

    print("\nDuplicate records in selected data:")
    print(selected.duplicated().sum())


def audit_global():
    path = BASE_DIR / "dataset/global/epa_2024.csv"
    df = pd.read_csv(path, low_memory=False)

    print("\n" + "=" * 65)
    print("GLOBAL EPA DATA QUALITY AUDIT")
    print("=" * 65)

    # Fuel type and measurement unit relationship
    print("\nFuel type vs measurement unit:")
    print(pd.crosstab(
        df["FUEL_USAGE_DESC"],
        df["FE_UNIT"],
        dropna=False
    ).to_string())

    # Conventional gasoline and diesel vehicles
    conventional = df[
        df["FUEL_USAGE_DESC"].str.contains(
            "Gasoline|Diesel",
            case=False,
            na=False
        )
        & (df["FE_UNIT"] == "MPG")
    ].copy()

    target = "MFR_COMB_FE_LABEL"

    conventional[target] = pd.to_numeric(
        conventional[target],
        errors="coerce"
    )

    print("\nConventional gasoline/diesel MPG records:", len(conventional))

    print("\nFuel type distribution:")
    print(conventional["FUEL_USAGE_DESC"].value_counts())

    print("\nCombined MPG statistics before sentinel removal:")
    print(conventional[target].describe())

    print("\nRecords with 999 MPG:")
    print(conventional[conventional[target] == 999][
        ["CARLINE_NAME", "FUEL_USAGE_DESC", target]
    ].to_string(index=False))

    # Remove invalid target values for the audit
    valid = conventional[
        conventional[target].notna()
        & (conventional[target] > 0)
        & (conventional[target] != 999)
    ].copy()

    print("\nValid records after target filtering:", len(valid))

    print("\nFinal MPG statistics:")
    print(valid[target].describe())

    features = [
        "MODEL_YEAR",
        "ENG_DISPL",
        "ENG_RATED_HP",
        "NUM_CYLINDRS_ROTORS",
        "TOTAL_NUM_TRANS_GEARS",
        "TRANS_TYPE_DESC",
        "DRIVE_SYSTEM_DESC"
    ]

    print("\nMissing values in selected features:")
    print(valid[features].isnull().sum())

    print("\nSample valid records:")
    print(valid[
        ["CARLINE_NAME", "FUEL_USAGE_DESC"] + features
        + [target]
    ].head(10).to_string(index=False))


if __name__ == "__main__":
    audit_india()
    audit_global()
