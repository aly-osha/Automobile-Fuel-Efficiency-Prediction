
import os
import pandas as pd

# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

OUTPUT_DIR = os.path.join(
    ROOT,
    "outputs",
    "global",
    "dataset_audit"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# DATASET PATHS
# ============================================================

DATASETS = {
    "India Final": "dataset/india/processed/indian_conventional_final.csv",
    "Canada Final": "dataset/global/processed/canada_conventional_cleaned.csv",
    "EPA 2024": "dataset/global/epa_2024.csv",
    "UCI Auto MPG": "dataset/auto-mpg.data",
}


# ============================================================
# UCI AUTO MPG COLUMN NAMES
# ============================================================

UCI_COLUMNS = [
    "mpg",
    "cylinders",
    "displacement",
    "horsepower",
    "weight",
    "acceleration",
    "model_year",
    "origin",
    "car_name",
]


# ============================================================
# DATASET LOADER
# ============================================================

def load_dataset(name, relative_path):

    path = os.path.join(ROOT, relative_path)

    if not os.path.exists(path):
        print(f"\n[NOT FOUND] {name}: {relative_path}")
        return None

    print("\n" + "=" * 90)
    print(f"DATASET: {name}")
    print("=" * 90)

    try:

        # ----------------------------------------------------
        # UCI AUTO MPG
        # ----------------------------------------------------

        if name == "UCI Auto MPG":

            df = pd.read_csv(
                path,
                sep=r'\s+(?=(?:[^"]*"[^"]*")*[^"]*$)',
                header=None,
                names=UCI_COLUMNS,
                na_values="?",
                quotechar='"',
                engine="python"
            )

            # Clean car names
            df["car_name"] = (
                df["car_name"]
                .astype("string")
                .str.strip()
                .str.strip('"')
            )

            # Validate UCI dataset structure
            if len(df.columns) != len(UCI_COLUMNS):
                raise ValueError(
                    "Unexpected number of columns in UCI dataset."
                )

            if len(df) != 398:
                print(
                    f"\n[WARNING] Expected 398 UCI records, "
                    f"but found {len(df)}."
                )

            # Convert numerical columns
            numeric_columns = [
                "mpg",
                "cylinders",
                "displacement",
                "horsepower",
                "weight",
                "acceleration",
                "model_year",
                "origin"
            ]

            for column in numeric_columns:
                df[column] = pd.to_numeric(
                    df[column],
                    errors="coerce"
                )

        # ----------------------------------------------------
        # OTHER CSV DATASETS
        # ----------------------------------------------------

        else:

            df = pd.read_csv(
                path,
                low_memory=False
            )

        # ----------------------------------------------------
        # BASIC INFORMATION
        # ----------------------------------------------------

        print(f"\nShape: {df.shape}")
        print(f"Rows: {len(df)}")
        print(f"Columns: {len(df.columns)}")

        print("\nColumn names:")

        for column in df.columns:
            print(f" - {column}")

        # ----------------------------------------------------
        # DATA TYPES
        # ----------------------------------------------------

        print("\nData types:")
        print(df.dtypes.to_string())

        # ----------------------------------------------------
        # MISSING VALUES
        # ----------------------------------------------------

        missing_values = (
            df.isnull()
            .sum()
            .sort_values(ascending=False)
        )

        print("\nMissing values:")
        print(missing_values.to_string())

        # Save individual missing-value report

        safe_name = (
            name.lower()
            .replace(" ", "_")
        )

        missing_path = os.path.join(
            OUTPUT_DIR,
            f"{safe_name}_missing_values.csv"
        )

        missing_report = pd.DataFrame({
            "Column": missing_values.index,
            "Missing_Count": missing_values.values,
            "Missing_Percentage": (
                missing_values.values / len(df) * 100
            ).round(2)
        })

        missing_report.to_csv(
            missing_path,
            index=False
        )

        # ----------------------------------------------------
        # DUPLICATE ROWS
        # ----------------------------------------------------

        duplicate_count = int(
            df.duplicated().sum()
        )

        print(f"\nExact duplicate rows: {duplicate_count}")

        # ----------------------------------------------------
        # FIRST THREE RECORDS
        # ----------------------------------------------------

        print("\nFirst 3 records:")

        print(
            df.head(3)
            .to_string(index=False)
        )

        # ----------------------------------------------------
        # NUMERICAL AND CATEGORICAL SUMMARY
        # ----------------------------------------------------

        print("\nNumerical and categorical summary:")

        print(
            df.describe(
                include="all"
            ).transpose().to_string()
        )

        # ----------------------------------------------------
        # UCI SPECIFIC VALIDATION
        # ----------------------------------------------------

        if name == "UCI Auto MPG":

            print("\nUCI DATASET VALIDATION")

            print(
                f"Expected columns: {len(UCI_COLUMNS)}"
            )

            print(
                f"Actual columns: {len(df.columns)}"
            )

            print(
                f"Expected records: 398"
            )

            print(
                f"Actual records: {len(df)}"
            )

            print(
                f"Missing horsepower values: "
                f"{df['horsepower'].isnull().sum()}"
            )

            print(
                f"Unique car names: "
                f"{df['car_name'].nunique()}"
            )

        # ----------------------------------------------------
        # DATASET SUMMARY
        # ----------------------------------------------------

        return {
            "Dataset": name,
            "Rows": len(df),
            "Columns": len(df.columns),
            "Duplicate_Rows": duplicate_count,
            "Missing_Cells": int(
                df.isnull().sum().sum()
            ),
            "Missing_Percentage": round(
                df.isnull().sum().sum()
                / (df.shape[0] * df.shape[1])
                * 100,
                2
            ),
            "Column_Names": ", ".join(
                map(str, df.columns)
            )
        }

    except Exception as error:

        print(
            f"\n[ERROR] Loading {name}: {error}"
        )

        return None


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    summaries = []

    for name, path in DATASETS.items():

        result = load_dataset(
            name,
            path
        )

        if result is not None:
            summaries.append(result)

    # --------------------------------------------------------
    # COMBINED AUDIT SUMMARY
    # --------------------------------------------------------

    if summaries:

        summary_df = pd.DataFrame(
            summaries
        )

        output_path = os.path.join(
            OUTPUT_DIR,
            "dataset_audit_summary.csv"
        )

        summary_df.to_csv(
            output_path,
            index=False
        )

        print("\n" + "=" * 90)
        print("DATASET AUDIT SUMMARY")
        print("=" * 90)

        print(
            summary_df.to_string(index=False)
        )

        print("\nAudit files saved in:")
        print(OUTPUT_DIR)

        print("\nSummary file:")
        print(output_path)

    else:

        print("\nNo datasets were successfully loaded.")


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":
    main()
