
from pathlib import Path
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "outputs/global/dataset_audit"
    / "canada_exclusion_investigation"
    / "canada_hybrid_name_exclusions.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "outputs/global/dataset_audit"
    / "canada_exclusion_investigation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    df = pd.read_csv(INPUT_FILE)

    print("=" * 70)
    print("CANADIAN HYBRID-NAME CANDIDATE ANALYSIS")
    print("=" * 70)

    print(f"\nTotal candidates: {len(df):,}")

    # Fuel distribution
    print("\n1. FUEL CODE DISTRIBUTION")

    print(
        df["Fuel type"]
        .value_counts()
        .to_string()
    )

    # Year distribution
    print("\n2. MODEL YEAR DISTRIBUTION")

    print(
        df["Model year"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    # Make distribution
    print("\n3. MANUFACTURER DISTRIBUTION")

    print(
        df["Make"]
        .value_counts()
        .head(20)
        .to_string()
    )

    # Identify matched keywords
    pattern = r"hybrid|plug.?in|phev"

    df["matched_keyword"] = df["Model"].str.extract(
        f"({pattern})",
        flags=2
    )

    print("\n4. MATCHED KEYWORD DISTRIBUTION")

    print(
        df["matched_keyword"]
        .str.lower()
        .value_counts()
        .to_string()
    )

    # Model names
    print("\n5. ALL CANDIDATE MODEL NAMES")

    print(
        df[
            ["Model year", "Make", "Model", "Fuel type"]
        ]
        .to_string(index=False)
    )

    # Summary by fuel and year
    summary = pd.crosstab(
        df["Model year"],
        df["Fuel type"]
    )

    summary.to_csv(
        OUTPUT_DIR / "hybrid_candidates_year_fuel.csv"
    )

    df.to_csv(
        OUTPUT_DIR / "hybrid_candidates_analyzed.csv",
        index=False
    )

    print("\nReports saved successfully.")


if __name__ == "__main__":
    main()
