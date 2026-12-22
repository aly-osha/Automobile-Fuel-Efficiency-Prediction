
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "dataset/global/processed/global_model_ready.csv"

ERROR_PATH = (
    ROOT / "outputs/global/random_forest/outlier_investigation/"
    "high_error_records.csv"
)

OUTPUT_DIR = (
    ROOT / "outputs/global/random_forest/outlier_investigation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

KEYS = ["make", "model", "model_year", "region"]

SOURCE_COLUMNS = [
    "source",
    "original_fuel_type",
    "original_transmission",
    "fuel_type",
    "transmission",
    "engine_size_l",
    "combined_mpg",
]


def main():

    print("=" * 65)
    print("HIGH-ERROR SOURCE DATA AUDIT")
    print("=" * 65)

    data = pd.read_csv(DATA_PATH)
    errors = pd.read_csv(ERROR_PATH)

    # Preserve each prediction as a separate audit record.
    errors = errors.copy()
    errors["error_record_id"] = range(1, len(errors) + 1)

    # Keep only available source columns.
    available = [
        col for col in SOURCE_COLUMNS
        if col in data.columns
    ]

    lookup = data[KEYS + available].copy()

    # Count source matches for each vehicle configuration.
    match_counts = (
        lookup.groupby(KEYS, dropna=False)
        .size()
        .reset_index(name="source_match_count")
    )

    audited = errors.merge(
        match_counts,
        on=KEYS,
        how="left"
    )

    audited["source_match_count"] = (
        audited["source_match_count"].fillna(0).astype(int)
    )

    # Attach source-level details.
    details = errors.merge(
        lookup,
        on=KEYS,
        how="left",
        suffixes=("_prediction", "_source")
    )

    audited.to_csv(
        OUTPUT_DIR / "high_error_source_match_summary.csv",
        index=False
    )

    details.to_csv(
        OUTPUT_DIR / "high_error_source_details.csv",
        index=False
    )

    print("\nHIGH-ERROR SOURCE MATCH SUMMARY")

    print(
        audited[
            [
                "error_record_id",
                "region",
                "make",
                "model",
                "model_year",
                "absolute_error",
                "source_match_count"
            ]
        ].to_string(index=False)
    )

    print("\nSOURCE DISTRIBUTION")

    if "source" in details.columns:
        print(details["source"].value_counts(dropna=False))

    print("\nORIGINAL FUEL TYPE DISTRIBUTION")

    if "original_fuel_type" in details.columns:
        print(
            details["original_fuel_type"]
            .value_counts(dropna=False)
        )

    print("\nORIGINAL TRANSMISSION DISTRIBUTION")

    if "original_transmission" in details.columns:
        print(
            details["original_transmission"]
            .value_counts(dropna=False)
        )

    print("\nSOURCE MATCH COUNTS")

    print(audited["source_match_count"].value_counts().sort_index())

    print("\nAudit files saved in:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
