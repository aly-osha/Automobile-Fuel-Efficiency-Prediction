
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
    / "dataset/global/processed"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("=" * 70)
    print("CANADIAN HYBRID CANDIDATE DATASET")
    print("=" * 70)

    df = pd.read_csv(INPUT_FILE)

    initial_count = len(df)

    # Preserve the original fuel code
    df["original_fuel_code"] = df["Fuel type"]

    # Convert fuel codes into readable labels
    fuel_mapping = {
        "X": "Regular Gasoline",
        "Z": "Premium Gasoline"
    }

    df["Fuel type"] = df["Fuel type"].map(fuel_mapping)

    # Add vehicle category
    df["vehicle_category"] = "Hybrid"

    # Convert fuel consumption into US MPG
    df["combined_mpg_us"] = (
        235.215 / df["Combined (L/100 km)"]
    )

    # Select final columns
    selected_columns = [
        "Model year",
        "Make",
        "Model",
        "Vehicle class",
        "Engine size (L)",
        "Cylinders",
        "Transmission",
        "Fuel type",
        "original_fuel_code",
        "City (L/100 km)",
        "Highway (L/100 km)",
        "Combined (L/100 km)",
        "combined_mpg_us",
        "vehicle_category"
    ]

    df = df[selected_columns].copy()

    output_path = (
        OUTPUT_DIR
        / "canada_hybrid_candidates.csv"
    )

    df.to_csv(output_path, index=False)

    print(f"\nInitial candidates: {initial_count:,}")
    print(f"Final records: {len(df):,}")

    print("\nFuel distribution:")
    print(df["Fuel type"].value_counts().to_string())

    print("\nYear range:")
    print(
        f"{df['Model year'].min()} - "
        f"{df['Model year'].max()}"
    )

    print("\nMissing values:")
    print(df.isna().sum().to_string())

    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
