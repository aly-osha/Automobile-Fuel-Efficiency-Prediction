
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
    "outputs/global/dataset_audit/category_harmonisation",
    "harmonised_regional_datasets.csv"
)

OUTPUT_DIR = os.path.join(
    ROOT,
    "dataset/global/processed"
)

AUDIT_DIR = os.path.join(
    ROOT,
    "outputs/global/dataset_audit/final_build"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(AUDIT_DIR, exist_ok=True)


# ============================================================
# EXPECTED SCHEMA
# ============================================================

EXPECTED_COLUMNS = [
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


# ============================================================
# VALIDATION
# ============================================================

def validate_dataset(df):

    print("\nVALIDATING DATASET")

    missing_columns = [
        column
        for column in EXPECTED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing expected columns: {missing_columns}"
        )

    df = df[EXPECTED_COLUMNS].copy()

    if df.isnull().any().any():
        raise ValueError(
            "Missing values detected. "
            "Resolve them before building the final dataset."
        )

    if (df["engine_size_l"] <= 0).any():
        raise ValueError("Invalid engine sizes detected.")

    if (df["combined_mpg"] <= 0).any():
        raise ValueError("Invalid MPG values detected.")

    if not set(df["region"].unique()).issubset(
        {"India", "Canada", "USA"}
    ):
        raise ValueError("Unexpected region found.")

    return df


# ============================================================
# DUPLICATE ANALYSIS
# ============================================================

def analyse_duplicates(df):

    print("\nANALYSING DUPLICATES")

    duplicate_mask = df.duplicated(
        subset=EXPECTED_COLUMNS,
        keep=False
    )

    duplicate_rows = df[duplicate_mask].copy()

    duplicate_count = df.duplicated(
        subset=EXPECTED_COLUMNS
    ).sum()

    duplicate_rows["duplicate_group_size"] = (
        duplicate_rows
        .groupby(EXPECTED_COLUMNS, dropna=False)[
            "combined_mpg"
        ]
        .transform("size")
    )

    print(f"Duplicate rows involved: {len(duplicate_rows)}")
    print(f"Additional duplicate occurrences: {duplicate_count}")

    report_path = os.path.join(
        AUDIT_DIR,
        "duplicate_report.csv"
    )

    duplicate_rows.to_csv(
        report_path,
        index=False
    )

    return duplicate_count, report_path


# ============================================================
# REGIONAL SUMMARY
# ============================================================

def create_regional_summary(df):

    summary = (
        df.groupby("region")
        .agg(
            records=("model_year", "count"),
            minimum_year=("model_year", "min"),
            maximum_year=("model_year", "max"),
            mean_engine_size=("engine_size_l", "mean"),
            mean_mpg=("combined_mpg", "mean"),
            median_mpg=("combined_mpg", "median"),
            minimum_mpg=("combined_mpg", "min"),
            maximum_mpg=("combined_mpg", "max")
        )
        .round(2)
    )

    summary_path = os.path.join(
        AUDIT_DIR,
        "regional_summary.csv"
    )

    summary.to_csv(summary_path)

    return summary, summary_path


# ============================================================
# SAVE BUILD SUMMARY
# ============================================================

def save_build_summary(
    master,
    model_ready,
    duplicate_count,
    duplicate_path,
    summary,
    summary_path
):

    summary_path_txt = os.path.join(
        AUDIT_DIR,
        "build_summary.txt"
    )

    with open(
        summary_path_txt,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("GLOBAL DATASET BUILD SUMMARY\n")
        file.write("=" * 60 + "\n\n")

        file.write(
            f"Master records: {len(master)}\n"
        )

        file.write(
            f"Model-ready records: {len(model_ready)}\n"
        )

        file.write(
            f"Additional duplicate occurrences: {duplicate_count}\n\n"
        )

        file.write("REGIONAL SUMMARY\n")
        file.write(summary.to_string())

        file.write("\n\nDUPLICATE REPORT\n")
        file.write(duplicate_path)

        file.write("\n\nREGIONAL REPORT\n")
        file.write(summary_path)

    return summary_path_txt


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("GLOBAL DATASET CONSTRUCTION")
    print("=" * 75)

    # --------------------------------------------------------
    # 1. LOAD HARMONISED DATA
    # --------------------------------------------------------

    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(INPUT_PATH)

    df = pd.read_csv(INPUT_PATH)

    print(f"\nLoaded records: {len(df)}")

    # --------------------------------------------------------
    # 2. VALIDATE
    # --------------------------------------------------------

    df = validate_dataset(df)

    # --------------------------------------------------------
    # 3. SAVE MASTER DATASET
    # --------------------------------------------------------

    master_path = os.path.join(
        OUTPUT_DIR,
        "global_master.csv"
    )

    df.to_csv(
        master_path,
        index=False
    )

    print(f"\nMaster dataset saved:\n{master_path}")

    # --------------------------------------------------------
    # 4. DUPLICATE ANALYSIS
    # --------------------------------------------------------

    duplicate_count, duplicate_path = analyse_duplicates(df)

    # --------------------------------------------------------
    # 5. CREATE MODEL-READY DATASET
    # --------------------------------------------------------

    model_ready = df.drop_duplicates(
        subset=EXPECTED_COLUMNS,
        keep="first"
    ).copy()

    model_ready_path = os.path.join(
        OUTPUT_DIR,
        "global_model_ready.csv"
    )

    model_ready.to_csv(
        model_ready_path,
        index=False
    )

    print(
        f"\nModel-ready records: {len(model_ready)}"
    )

    print(
        f"Model-ready dataset saved:\n{model_ready_path}"
    )

    # --------------------------------------------------------
    # 6. REGIONAL SUMMARY
    # --------------------------------------------------------

    summary, summary_path = create_regional_summary(df)

    print("\nREGIONAL SUMMARY")
    print(summary.to_string())

    # --------------------------------------------------------
    # 7. SAVE BUILD REPORT
    # --------------------------------------------------------

    report_path = save_build_summary(
        df,
        model_ready,
        duplicate_count,
        duplicate_path,
        summary,
        summary_path
    )

    # --------------------------------------------------------
    # 8. FINAL OUTPUT
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("GLOBAL DATASET BUILD COMPLETED")
    print("=" * 75)

    print(f"\nMaster records: {len(df)}")
    print(f"Model-ready records: {len(model_ready)}")

    print(f"\nMaster dataset:\n{master_path}")
    print(f"\nModel-ready dataset:\n{model_ready_path}")
    print(f"\nDuplicate report:\n{duplicate_path}")
    print(f"\nRegional summary:\n{summary_path}")
    print(f"\nBuild summary:\n{report_path}")


if __name__ == "__main__":
    main()
