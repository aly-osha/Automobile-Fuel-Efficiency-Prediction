
import os
import pandas as pd


# ============================================================
# PATH CONFIGURATION
# ============================================================

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

INPUT_PATH = os.path.join(
    ROOT,
    "dataset/global/epa_2024.csv"
)

OUTPUT_DIR = os.path.join(
    ROOT,
    "outputs/global/dataset_audit/usa/feature_analysis"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# FEATURE CANDIDATES
# ============================================================

CANDIDATE_FEATURES = [
    "MODEL_TYPE_INDEX",
    "Basic Engine Testgroup",
    "EMSys (Stop/Start Sys) Cd",
    "EMSys (Stop/Start Sys) Desc",
    "MODEL_TYPE_DESC",
    "FE_LABEL_CALC_APPROACH",
    "FE_LABEL_CALC_APPROACH_DESC",
    "FUEL_USAGE",
    "FUEL_USAGE_DESC",
    "BASE_LEVEL_INDEX",
    "SBCNFG_CARLINE_TESTGROUP",
    "SBCNFG_TESTGROUP_PROD_VOL",
    "Model_Type_Actual_Prod_Vol",
    "MODEL_TYPE_DRIVING_RANGE"
]


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    print("=" * 75)
    print("USA EPA FEATURE ANALYSIS")
    print("=" * 75)

    # --------------------------------------------------------
    # 1. LOAD DATA
    # --------------------------------------------------------

    df = pd.read_csv(
        INPUT_PATH,
        low_memory=False
    )

    print(f"\nOriginal records: {len(df)}")

    # --------------------------------------------------------
    # 2. FILTER CONVENTIONAL VEHICLES
    # --------------------------------------------------------

    df = df[
        (df["HYBRID_YN"] == "N") &
        (df["DRIVE_SOURCE_DESC"] == "Combustion Engine") &
        (df["FE_UNIT"] == "MPG")
    ].copy()

    print(f"Filtered records: {len(df)}")

    # --------------------------------------------------------
    # 3. FEATURE AVAILABILITY
    # --------------------------------------------------------

    available_features = [
        column
        for column in CANDIDATE_FEATURES
        if column in df.columns
    ]

    analysis = pd.DataFrame({
        "feature": available_features,
        "missing_count": [
            df[column].isna().sum()
            for column in available_features
        ],
        "missing_percentage": [
            round(df[column].isna().mean() * 100, 2)
            for column in available_features
        ],
        "unique_values": [
            df[column].nunique(dropna=True)
            for column in available_features
        ],
        "data_type": [
            str(df[column].dtype)
            for column in available_features
        ]
    })

    analysis = analysis.sort_values(
        by="missing_percentage"
    )

    print("\nFEATURE AVAILABILITY:")
    print(analysis.to_string(index=False))

    # --------------------------------------------------------
    # 4. FEATURE VALUE DISTRIBUTIONS
    # --------------------------------------------------------

    print("\nFEATURE VALUE DISTRIBUTIONS:")

    for column in available_features:

        print(f"\n{'-' * 65}")
        print(f"FEATURE: {column}")
        print("-" * 65)

        print(
            df[column]
            .value_counts(dropna=False)
            .head(15)
            .to_string()
        )

    # --------------------------------------------------------
    # 5. SAVE ANALYSIS
    # --------------------------------------------------------

    analysis_path = os.path.join(
        OUTPUT_DIR,
        "usa_feature_availability.csv"
    )

    analysis.to_csv(
        analysis_path,
        index=False
    )

    # --------------------------------------------------------
    # 6. SAVE FILTERED DATASET
    # --------------------------------------------------------

    output_path = os.path.join(
        OUTPUT_DIR,
        "usa_feature_analysis_data.csv"
    )

    df.to_csv(
        output_path,
        index=False
    )

    # --------------------------------------------------------
    # 7. SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("USA FEATURE ANALYSIS COMPLETED")
    print("=" * 75)

    print(f"\nAnalysed records: {len(df)}")
    print(f"Analysed features: {len(available_features)}")

    print(f"\nFeature report:\n{analysis_path}")
    print(f"\nFiltered data:\n{output_path}")


if __name__ == "__main__":
    main()
