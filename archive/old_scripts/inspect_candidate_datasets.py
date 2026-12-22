
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent


def inspect_india():
    path = BASE_DIR / "dataset/india/Car details v3.csv"
    df = pd.read_csv(path)

    print("\n" + "=" * 65)
    print("INDIA DATASET: CAR DETAILS V3")
    print("=" * 65)

    print("\nFuel Type Distribution:")
    print(df["fuel"].value_counts(dropna=False))

    print("\nMileage Units:")
    print(
        df["mileage"]
        .dropna()
        .str.extract(r"([a-zA-Z/]+)\s*$")[0]
        .value_counts()
    )

    print("\nMileage Examples:")
    print(df["mileage"].dropna().head(15).to_list())

    mileage_numeric = pd.to_numeric(
        df["mileage"].str.extract(r"(\d+(?:\.\d+)?)")[0],
        errors="coerce"
    )

    print("\nParsed Mileage Summary:")
    print(mileage_numeric.describe())

    print("\nMileage Missing After Parsing:", mileage_numeric.isna().sum())

    print("\nEngine Examples:")
    print(df["engine"].dropna().head(10).to_list())

    print("\nPower Examples:")
    print(df["max_power"].dropna().head(10).to_list())

    print("\nTransmission Distribution:")
    print(df["transmission"].value_counts(dropna=False))


def inspect_global():
    path = BASE_DIR / "dataset/global/epa_2024.csv"
    df = pd.read_csv(path, low_memory=False)

    print("\n" + "=" * 65)
    print("GLOBAL DATASET: EPA 2024")
    print("=" * 65)

    print("\nModel Years:")
    print(df["MODEL_YEAR"].value_counts().sort_index())

    print("\nFuel Types:")
    print(df["FUEL_USAGE_DESC"].value_counts(dropna=False))

    print("\nFuel Economy Units:")
    print(df["FE_UNIT"].value_counts(dropna=False))

    target_columns = [
        "MFR_CITY_FE_LABEL",
        "MFR_HWY_FE_LABEL",
        "MFR_COMB_FE_LABEL",
        "UNRD_5C_ADJ_MT_COMB_FE",
        "RND_5C_ADJ_MT_COMB_FE"
    ]

    for column in target_columns:
        if column not in df.columns:
            continue

        values = pd.to_numeric(df[column], errors="coerce")

        print(f"\n{column}")
        print("Missing:", values.isna().sum())
        print("Zero values:", (values == 0).sum())
        print("999 values:", (values == 999).sum())
        print("Summary:")
        print(values.describe())

    print("\nVehicle Examples:")
    print(
        df[
            [
                "MODEL_YEAR",
                "CARLINE_NAME",
                "FUEL_USAGE_DESC",
                "ENG_DISPL",
                "ENG_RATED_HP",
                "MFR_COMB_FE_LABEL",
                "FE_UNIT"
            ]
        ].head(10).to_string(index=False)
    )


if __name__ == "__main__":
    inspect_india()
    inspect_global()
