
import os
import re
import pandas as pd


ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

DATASETS = {
    "India": (
        "dataset/india/processed/indian_conventional_final.csv",
        "Model year",
        "Make",
        "Model",
        "Engine size (CC)",
        "Transmission",
        "Fuel type",
        "Mileage (km/L)"
    ),

    "Canada": (
        "dataset/global/processed/canada_conventional_cleaned.csv",
        "Model year",
        "Make",
        "Model",
        "Engine size (L)",
        "Transmission",
        "Fuel type",
        "combined_mpg_us"
    ),

    "USA": (
        "dataset/usa/processed/usa_conventional_cleaned.csv",
        "model_year",
        "make",
        "model",
        "engine_size_l",
        "transmission",
        "fuel_type",
        "combined_mpg"
    )
}

OUTPUT_DIR = os.path.join(
    ROOT,
    "outputs/global/dataset_audit/category_harmonisation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


def standardise_make(value):

    if pd.isna(value):
        return pd.NA

    return str(value).strip().title()


def standardise_transmission(value):

    if pd.isna(value):
        return pd.NA

    value = str(value).strip().upper()

    # India
    if value == "MANUAL":
        return "Manual"

    # Canada
    if re.fullmatch(r"M\d+", value):
        return "Manual"

    if re.fullmatch(r"A\d+", value):
        return "Automatic"

    if re.fullmatch(r"AS\d+", value):
        return "Automatic"

    if re.fullmatch(r"AM\d+", value):
        return "Automatic"

    if re.fullmatch(r"AV\d*", value):
        return "Automatic"

    # USA and other explicit descriptions
    if "MANUAL" in value and "AUTOMATED" not in value:
        return "Manual"

    return "Automatic"


def standardise_fuel(value):

    if pd.isna(value):
        return pd.NA

    value = str(value).strip().lower()

    if "diesel" in value:
        return "Diesel"

    if "ethanol" in value or "e85" in value:
        return "Ethanol"

    if (
        "petrol" in value
        or "gasoline" in value
    ):
        return "Gasoline"

    return "Other"


def preprocess_region(region, config):

    (
        path,
        year_col,
        make_col,
        model_col,
        engine_col,
        transmission_col,
        fuel_col,
        target_col
    ) = config

    df = pd.read_csv(
        os.path.join(ROOT, path)
    )

    result = pd.DataFrame({

        "model_year": pd.to_numeric(
            df[year_col], errors="coerce"
        ),

        "make": df[make_col].apply(
            standardise_make
        ),

        "model": df[model_col].astype("string").str.strip(),

        "engine_size_l": pd.to_numeric(
            df[engine_col], errors="coerce"
        ),

        "transmission": df[transmission_col].apply(
            standardise_transmission
        ),

        "fuel_type": df[fuel_col].apply(
            standardise_fuel
        ),

        "region": region,

        "source": region,

        "original_transmission": df[transmission_col],

        "original_fuel_type": df[fuel_col]
    })

    # Convert Indian engine size from CC to litres.
    if region == "India":
        result["engine_size_l"] /= 1000

    # Convert Indian mileage from km/L to US MPG.
    if region == "India":
        result["combined_mpg"] = (
            pd.to_numeric(df[target_col], errors="coerce")
            * 2.35215
        )
    else:
        result["combined_mpg"] = pd.to_numeric(
            df[target_col], errors="coerce"
        )

    result = result[
        [
            "model_year",
            "make",
            "model",
            "engine_size_l",
            "transmission",
            "fuel_type",
            "combined_mpg",
            "region",
            "source",
            "original_transmission",
            "original_fuel_type"
        ]
    ]

    return result


def main():

    print("=" * 75)
    print("CATEGORY HARMONISATION")
    print("=" * 75)

    datasets = []

    for region, config in DATASETS.items():

        print(f"\nProcessing {region}...")

        df = preprocess_region(region, config)

        print(f"Records: {len(df)}")

        print("\nTransmission:")
        print(df["transmission"].value_counts())

        print("\nFuel type:")
        print(df["fuel_type"].value_counts())

        datasets.append(df)

    global_df = pd.concat(
        datasets,
        ignore_index=True
    )

    # Generate category reports.
    for column in ["make", "transmission", "fuel_type"]:

        report = (
            global_df.groupby(
                ["region", column],
                dropna=False
            )
            .size()
            .reset_index(name="count")
        )

        report.to_csv(
            os.path.join(
                OUTPUT_DIR,
                f"{column}_harmonisation_report.csv"
            ),
            index=False
        )

    output_path = os.path.join(
        OUTPUT_DIR,
        "harmonised_regional_datasets.csv"
    )

    global_df.to_csv(
        output_path,
        index=False
    )

    print("\n" + "=" * 75)
    print("HARMONISATION COMPLETED")
    print("=" * 75)

    print(f"\nTotal records: {len(global_df)}")

    print("\nRegion distribution:")
    print(global_df["region"].value_counts())

    print("\nTransmission categories:")
    print(global_df["transmission"].value_counts())

    print("\nFuel categories:")
    print(global_df["fuel_type"].value_counts())

    print(f"\nSaved to:\n{output_path}")


if __name__ == "__main__":
    main()
