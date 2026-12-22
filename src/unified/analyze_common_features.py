
import os
import pandas as pd


# ============================================================
# PATH CONFIGURATION
# ============================================================

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

DATASETS = {
    "India": os.path.join(
        ROOT,
        "dataset/india/processed/indian_conventional_final.csv"
    ),

    "Canada": os.path.join(
        ROOT,
        "dataset/global/processed/canada_conventional_cleaned.csv"
    ),

    "USA": os.path.join(
        ROOT,
        "dataset/usa/processed/usa_conventional_cleaned.csv"
    )
}

OUTPUT_DIR = os.path.join(
    ROOT,
    "outputs/global/dataset_audit/common_features"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# STANDARDISED FEATURE MAPPING
# ============================================================

FEATURE_MAPPING = {
    "model_year": {
        "India": "Model year",
        "Canada": "Model year",
        "USA": "model_year"
    },

    "make": {
        "India": "Make",
        "Canada": "Make",
        "USA": "make"
    },

    "model": {
        "India": "Model",
        "Canada": "Model",
        "USA": "model"
    },

    "engine_size": {
        "India": "Engine size (CC)",
        "Canada": "Engine size (L)",
        "USA": "engine_size_l"
    },

    "horsepower": {
        "India": "Max power (BHP)",
        "Canada": None,
        "USA": "horsepower"
    },

    "cylinders": {
        "India": None,
        "Canada": "Cylinders",
        "USA": "cylinders"
    },

    "transmission": {
        "India": "Transmission",
        "Canada": "Transmission",
        "USA": "transmission"
    },

    "fuel_type": {
        "India": "Fuel type",
        "Canada": "Fuel type",
        "USA": "fuel_type"
    },

    "vehicle_class": {
        "India": None,
        "Canada": "Vehicle class",
        "USA": "vehicle_class"
    },

    "target": {
        "India": "Mileage (km/L)",
        "Canada": "combined_mpg_us",
        "USA": "combined_mpg"
    }
}


# ============================================================
# LOAD DATASETS
# ============================================================

def load_datasets():

    datasets = {}

    for name, path in DATASETS.items():

        print(f"\nLoading {name} dataset...")

        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Dataset not found: {path}"
            )

        datasets[name] = pd.read_csv(path)

        print(
            f"{name}: {len(datasets[name])} records, "
            f"{len(datasets[name].columns)} columns"
        )

    return datasets


# ============================================================
# FEATURE AVAILABILITY ANALYSIS
# ============================================================

def analyze_feature_availability(datasets):

    rows = []

    for feature, mapping in FEATURE_MAPPING.items():

        for region, source_column in mapping.items():

            df = datasets[region]

            if source_column is None:

                rows.append({
                    "standard_feature": feature,
                    "region": region,
                    "source_column": "Not Available",
                    "available": False,
                    "missing_count": None,
                    "missing_percentage": None,
                    "unique_values": None,
                    "data_type": None
                })

                continue

            if source_column not in df.columns:

                rows.append({
                    "standard_feature": feature,
                    "region": region,
                    "source_column": source_column,
                    "available": False,
                    "missing_count": None,
                    "missing_percentage": None,
                    "unique_values": None,
                    "data_type": None
                })

                continue

            series = df[source_column]

            rows.append({
                "standard_feature": feature,
                "region": region,
                "source_column": source_column,
                "available": True,
                "missing_count": series.isna().sum(),
                "missing_percentage": round(
                    series.isna().mean() * 100, 2
                ),
                "unique_values": series.nunique(),
                "data_type": str(series.dtype)
            })

    return pd.DataFrame(rows)


# ============================================================
# TARGET UNIT ANALYSIS
# ============================================================

def analyze_target_units():

    return pd.DataFrame([
        {
            "region": "India",
            "original_target": "Mileage (km/L)",
            "original_unit": "km/L",
            "conversion": "km/L × 2.35215",
            "standard_unit": "US MPG"
        },
        {
            "region": "Canada",
            "original_target": "combined_mpg_us",
            "original_unit": "US MPG",
            "conversion": "Already converted from L/100 km",
            "standard_unit": "US MPG"
        },
        {
            "region": "USA",
            "original_target": "combined_mpg",
            "original_unit": "US MPG",
            "conversion": "No conversion required",
            "standard_unit": "US MPG"
        }
    ])


# ============================================================
# SUMMARY
# ============================================================

def print_summary(availability):

    print("\n" + "=" * 75)
    print("COMMON FEATURE SUMMARY")
    print("=" * 75)

    for feature in FEATURE_MAPPING:

        feature_data = availability[
            availability["standard_feature"] == feature
        ]

        available_regions = feature_data[
            feature_data["available"]
        ]["region"].tolist()

        print(f"\n{feature}")
        print(f"Available in: {', '.join(available_regions)}")

        if len(available_regions) == 3:
            print("Status: Available across all three regions")

        elif len(available_regions) == 0:
            print("Status: Unavailable")

        else:
            print("Status: Partially available")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("GLOBAL COMMON FEATURE ANALYSIS")
    print("=" * 75)

    datasets = load_datasets()

    availability = analyze_feature_availability(
        datasets
    )

    print("\nFEATURE AVAILABILITY TABLE:")
    print(availability.to_string(index=False))

    target_units = analyze_target_units()

    print("\nTARGET UNIT ANALYSIS:")
    print(target_units.to_string(index=False))

    print_summary(availability)

    # Save reports

    availability_path = os.path.join(
        OUTPUT_DIR,
        "common_feature_availability.csv"
    )

    target_path = os.path.join(
        OUTPUT_DIR,
        "target_unit_analysis.csv"
    )

    availability.to_csv(
        availability_path,
        index=False
    )

    target_units.to_csv(
        target_path,
        index=False
    )

    print("\n" + "=" * 75)
    print("COMMON FEATURE ANALYSIS COMPLETED")
    print("=" * 75)

    print(f"\nFeature report:\n{availability_path}")
    print(f"\nTarget report:\n{target_path}")


if __name__ == "__main__":
    main()
