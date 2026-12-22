
import os
import pandas as pd

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

EPA_PATH = os.path.join(
    ROOT,
    "dataset/global/epa_2024.csv"
)

OUTPUT_DIR = os.path.join(
    ROOT,
    "outputs/global/dataset_audit/epa_investigation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():

    df = pd.read_csv(
        EPA_PATH,
        low_memory=False
    )

    print("=" * 80)
    print("EPA 2024 INVESTIGATION")
    print("=" * 80)

    # --------------------------------------------------------
    # 1. UNIT DISTRIBUTION
    # --------------------------------------------------------

    print("\nFUEL ECONOMY UNITS:")
    print(df["FE_UNIT"].value_counts(dropna=False))

    # --------------------------------------------------------
    # 2. HYBRID DISTRIBUTION
    # --------------------------------------------------------

    print("\nHYBRID DISTRIBUTION:")
    print(df["HYBRID_YN"].value_counts(dropna=False))

    # --------------------------------------------------------
    # 3. DRIVE SOURCE DISTRIBUTION
    # --------------------------------------------------------

    print("\nDRIVE SOURCE:")
    print(
        df["DRIVE_SOURCE_DESC"]
        .value_counts(dropna=False)
    )

    # --------------------------------------------------------
    # 4. FUEL TYPE DISTRIBUTION
    # --------------------------------------------------------

    print("\nFUEL TYPES:")
    print(
        df["FUEL_USAGE_DESC"]
        .value_counts(dropna=False)
    )

    # --------------------------------------------------------
    # 5. FILTER COMBUSTION NON-HYBRID VEHICLES
    # --------------------------------------------------------

    conventional = df[
        (df["HYBRID_YN"] == "N") &
        (df["DRIVE_SOURCE_DESC"] == "Combustion Engine") &
        (df["FE_UNIT"] == "MPG")
    ].copy()

    print("\nFILTERED CONVENTIONAL VEHICLES:")
    print(f"Records: {len(conventional)}")

    # --------------------------------------------------------
    # 6. FILTERED FUEL DISTRIBUTION
    # --------------------------------------------------------

    print("\nFILTERED FUEL TYPES:")
    print(
        conventional["FUEL_USAGE_DESC"]
        .value_counts(dropna=False)
    )

    # --------------------------------------------------------
    # 7. TARGET DISTRIBUTION
    # --------------------------------------------------------

    target = "RND_5C_ADJ_MT_COMB_FE"

    conventional[target] = pd.to_numeric(
        conventional[target],
        errors="coerce"
    )

    print("\nTARGET SUMMARY:")
    print(
        conventional[target]
        .describe()
        .to_string()
    )

    print("\nTARGET OUTLIERS:")

    print(
        conventional[
            conventional[target] > 100
        ][[
            "CARLINE_NAME",
            "MFR_DIVISION_SHORT_NM",
            "FUEL_USAGE_DESC",
            "HYBRID_YN",
            "DRIVE_SOURCE_DESC",
            target
        ]].to_string(index=False)
    )

    # --------------------------------------------------------
    # 8. FEATURE MISSING VALUES
    # --------------------------------------------------------

    features = [
        "MODEL_YEAR",
        "MFR_DIVISION_SHORT_NM",
        "CARLINE_NAME",
        "TRANS_TYPE_DESC",
        "DRIVE_SYSTEM_DESC",
        "FUEL_USAGE_DESC",
        "NUM_CYLINDRS_ROTORS",
        "ENG_DISPL",
        "ENG_RATED_HP",
        "EPA_VEH_CLS_DESC"
    ]

    print("\nFILTERED FEATURE MISSING VALUES:")

    print(
        conventional[features]
        .isnull()
        .sum()
        .to_string()
    )

    # --------------------------------------------------------
    # 9. SAVE INVESTIGATION DATA
    # --------------------------------------------------------

    output_path = os.path.join(
        OUTPUT_DIR,
        "epa_conventional_investigation.csv"
    )

    conventional.to_csv(
        output_path,
        index=False
    )

    print("\nInvestigation saved:")
    print(output_path)


if __name__ == "__main__":
    main()
