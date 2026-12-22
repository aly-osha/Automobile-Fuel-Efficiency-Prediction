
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
    "dataset/usa/processed"
)

OUTPUT_PATH = os.path.join(
    OUTPUT_DIR,
    "usa_conventional_cleaned.csv"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# PREPROCESSING CONFIGURATION
# ============================================================

TARGET_COLUMN = "RND_5C_ADJ_MT_COMB_FE"

STANDARD_COLUMNS = [
    "model_year",
    "make",
    "model",
    "engine_size_l",
    "horsepower",
    "cylinders",
    "transmission",
    "drive_system",
    "fuel_type",
    "vehicle_class",
    "combined_mpg",
    "region",
    "source"
]


# ============================================================
# MAIN PREPROCESSING FUNCTION
# ============================================================

def preprocess_usa():

    print("=" * 70)
    print("USA EPA DATASET PREPROCESSING")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. LOAD DATASET
    # --------------------------------------------------------

    df = pd.read_csv(
        INPUT_PATH,
        low_memory=False
    )

    print(f"\nOriginal records: {len(df)}")

    # --------------------------------------------------------
    # 2. FILTER CONVENTIONAL COMBUSTION VEHICLES
    # --------------------------------------------------------

    df = df[
        (df["HYBRID_YN"] == "N") &
        (df["DRIVE_SOURCE_DESC"] == "Combustion Engine") &
        (df["FE_UNIT"] == "MPG")
    ].copy()

    print(f"Conventional vehicle records: {len(df)}")

    # --------------------------------------------------------
    # 3. SELECT REQUIRED FEATURES
    # --------------------------------------------------------

    selected = pd.DataFrame({

        "model_year": df["MODEL_YEAR"],

        "make": df["MFR_DIVISION_SHORT_NM"],

        "model": df["CARLINE_NAME"],

        "engine_size_l": df["ENG_DISPL"],

        "horsepower": df["ENG_RATED_HP"],

        "cylinders": df["NUM_CYLINDRS_ROTORS"],

        "transmission": df["TRANS_TYPE_DESC"],

        "drive_system": df["DRIVE_SYSTEM_DESC"],

        "fuel_type": df["FUEL_USAGE_DESC"],

        "vehicle_class": df["EPA_VEH_CLS_DESC"],

        "combined_mpg": df[TARGET_COLUMN],

        "region": "USA",

        "source": "EPA_2024"

    })

    # --------------------------------------------------------
    # 4. DATA TYPE CONVERSION
    # --------------------------------------------------------

    numeric_columns = [
        "model_year",
        "engine_size_l",
        "horsepower",
        "cylinders",
        "combined_mpg"
    ]

    for column in numeric_columns:
        selected[column] = pd.to_numeric(
            selected[column],
            errors="coerce"
        )

    categorical_columns = [
        "make",
        "model",
        "transmission",
        "drive_system",
        "fuel_type",
        "vehicle_class",
        "region",
        "source"
    ]

    for column in categorical_columns:
        selected[column] = (
            selected[column]
            .astype("string")
            .str.strip()
        )

    # --------------------------------------------------------
    # 5. REMOVE INVALID TARGET RECORDS
    # --------------------------------------------------------

    selected = selected.dropna(
        subset=["combined_mpg"]
    )

    selected = selected[
        selected["combined_mpg"] > 0
    ].copy()

    # --------------------------------------------------------
    # 6. VALIDATE DATA
    # --------------------------------------------------------

    print("\nMissing values:")
    print(selected.isnull().sum().to_string())

    print("\nDuplicate records:")
    print(selected.duplicated().sum())

    print("\nTarget summary:")
    print(
        selected["combined_mpg"]
        .describe()
        .round(2)
        .to_string()
    )

    # --------------------------------------------------------
    # 7. SAVE PROCESSED DATASET
    # --------------------------------------------------------

    selected = selected[STANDARD_COLUMNS]

    selected.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\n" + "=" * 70)
    print("USA PREPROCESSING COMPLETED")
    print("=" * 70)

    print(f"\nFinal records: {len(selected)}")
    print(f"Final columns: {len(selected.columns)}")
    print(f"\nSaved to:\n{OUTPUT_PATH}")

    print("\nFinal dataset preview:")
    print(selected.head().to_string(index=False))


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":
    preprocess_usa()
    