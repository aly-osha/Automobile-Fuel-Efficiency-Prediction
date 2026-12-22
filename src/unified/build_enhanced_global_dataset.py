"""Build and validate the enhanced India, Canada, and USA dataset.

This script reads the canonical processed regional files and writes a new
dataset/global/processed/global_enhanced.csv. It does not modify the baseline
global datasets or remove duplicate source records.
"""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = ROOT / "dataset/global/processed/global_enhanced.csv"

SOURCES = {
    "India": ROOT / "dataset/india/processed/indian_conventional_final.csv",
    "Canada": ROOT / "dataset/global/processed/canada_conventional_cleaned.csv",
    "USA": ROOT / "dataset/usa/processed/usa_conventional_cleaned.csv",
}

OUTPUT_COLUMNS = [
    "model_year", "make", "model", "engine_size_l", "horsepower",
    "cylinders", "vehicle_class", "transmission", "fuel_type", "seats",
    "combined_mpg", "region", "source",
]
REQUIRED_COLUMNS = [
    "model_year", "make", "model", "engine_size_l", "transmission",
    "fuel_type", "combined_mpg", "region", "source",
]
NUMERIC_COLUMNS = [
    "model_year", "engine_size_l", "horsepower", "cylinders", "seats",
    "combined_mpg",
]


def require_columns(df: pd.DataFrame, path: Path, columns: list[str]) -> None:
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise ValueError(f"{path} is missing required source columns: {missing}")


def read_india() -> pd.DataFrame:
    path = SOURCES["India"]
    df = pd.read_csv(path)
    require_columns(
        df, path,
        ["Model year", "Make", "Model", "Engine size (CC)", "Max power (BHP)",
         "Transmission", "Fuel type", "Seats", "Mileage (km/L)"],
    )
    return pd.DataFrame({
        "model_year": df["Model year"],
        "make": df["Make"],
        "model": df["Model"],
        "engine_size_l": pd.to_numeric(df["Engine size (CC)"], errors="coerce") / 1000,
        "horsepower": pd.to_numeric(df["Max power (BHP)"], errors="coerce"),
        "cylinders": np.nan,
        "vehicle_class": pd.NA,
        "transmission": df["Transmission"],
        "fuel_type": df["Fuel type"],
        "seats": pd.to_numeric(df["Seats"], errors="coerce"),
        "combined_mpg": pd.to_numeric(df["Mileage (km/L)"], errors="coerce") * 2.35215,
        "region": "India",
        "source": "India processed conventional dataset",
    })


def read_canada() -> pd.DataFrame:
    path = SOURCES["Canada"]
    df = pd.read_csv(path)
    require_columns(
        df, path,
        ["Model year", "Make", "Model", "Vehicle class", "Engine size (L)",
         "Cylinders", "Transmission", "Fuel type", "combined_mpg_us"],
    )
    return pd.DataFrame({
        "model_year": df["Model year"],
        "make": df["Make"],
        "model": df["Model"],
        "engine_size_l": pd.to_numeric(df["Engine size (L)"], errors="coerce"),
        "horsepower": np.nan,
        "cylinders": pd.to_numeric(df["Cylinders"], errors="coerce"),
        "vehicle_class": df["Vehicle class"],
        "transmission": df["Transmission"],
        "fuel_type": df["Fuel type"],
        "seats": np.nan,
        "combined_mpg": pd.to_numeric(df["combined_mpg_us"], errors="coerce"),
        "region": "Canada",
        "source": "Canada processed conventional dataset",
    })


def read_usa() -> pd.DataFrame:
    path = SOURCES["USA"]
    df = pd.read_csv(path)
    require_columns(
        df, path,
        ["model_year", "make", "model", "engine_size_l", "horsepower",
         "cylinders", "vehicle_class", "transmission", "fuel_type",
         "combined_mpg", "source"],
    )
    return pd.DataFrame({
        "model_year": df["model_year"],
        "make": df["make"],
        "model": df["model"],
        "engine_size_l": pd.to_numeric(df["engine_size_l"], errors="coerce"),
        "horsepower": pd.to_numeric(df["horsepower"], errors="coerce"),
        "cylinders": pd.to_numeric(df["cylinders"], errors="coerce"),
        "vehicle_class": df["vehicle_class"],
        "transmission": df["transmission"],
        "fuel_type": df["fuel_type"],
        "seats": np.nan,
        "combined_mpg": pd.to_numeric(df["combined_mpg"], errors="coerce"),
        "region": "USA",
        "source": df["source"],
    })


def validate(df: pd.DataFrame, expected_rows: int) -> None:
    if list(df.columns) != OUTPUT_COLUMNS:
        raise ValueError(f"Unexpected output schema: {df.columns.tolist()}")
    if len(df) != expected_rows:
        raise ValueError(f"Row count changed during build: expected {expected_rows}, got {len(df)}")
    missing_required = df[REQUIRED_COLUMNS].isna().sum()
    if missing_required.any():
        raise ValueError(f"Missing required values:\n{missing_required[missing_required > 0]}")
    for column in NUMERIC_COLUMNS:
        numeric = pd.to_numeric(df[column], errors="coerce")
        present = df[column].notna()
        if not np.isfinite(numeric[present].to_numpy(dtype=float)).all():
            raise ValueError(f"Non-finite values found in {column}")
        df[column] = numeric
    if (df["engine_size_l"] <= 0).any():
        raise ValueError("Non-positive engine sizes found")
    if (df["combined_mpg"] <= 0).any():
        raise ValueError("Non-positive target values found")
    if set(df["region"].unique()) != set(SOURCES):
        raise ValueError(f"Unexpected region set: {sorted(df['region'].unique())}")
    if df["model_year"].mod(1).ne(0).any():
        raise ValueError("Non-integer model years found")


def main() -> None:
    for region, path in SOURCES.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {region} source dataset: {path}")

    frames = [read_india(), read_canada(), read_usa()]
    expected_rows = sum(len(frame) for frame in frames)
    result = pd.concat(frames, ignore_index=True)[OUTPUT_COLUMNS]
    validate(result, expected_rows)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_PATH, index=False)

    print("ENHANCED GLOBAL DATASET BUILD COMPLETED")
    print(f"Output: {OUTPUT_PATH}")
    print(f"Rows: {len(result):,}; columns: {len(result.columns)}")
    print("\nRows by region:")
    print(result["region"].value_counts().reindex(SOURCES).to_string())
    print("\nMissing values by column:")
    print(result.isna().sum().to_string())
    print("\nData types:")
    print(result.dtypes.to_string())
    print(f"\nInvalid/non-positive targets: {(result['combined_mpg'] <= 0).sum()}")
    print(f"Exact duplicate rows: {result.duplicated().sum()}")
    print("\nOptional feature availability by region:")
    optional = ["horsepower", "cylinders", "vehicle_class", "seats"]
    availability = result.groupby("region")[optional].apply(lambda group: group.notna().sum())
    print(availability.to_string())
    print("\nSource processed conventional records were retained without deduplication.")


if __name__ == "__main__":
    main()
