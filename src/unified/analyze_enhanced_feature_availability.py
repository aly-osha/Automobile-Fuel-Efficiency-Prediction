"""Summarise regional feature availability and controlled experiment results."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "dataset/global/processed/global_enhanced.csv"
METRICS_PATH = ROOT / "outputs/global/enhanced_experiment/overall_metrics.csv"
REGIONAL_PATH = ROOT / "outputs/global/enhanced_experiment/regional_metrics.csv"
OUTPUT_DIR = ROOT / "outputs/global/enhanced_experiment/feature_availability"
OPTIONAL = ["horsepower", "cylinders", "vehicle_class", "seats"]


def main() -> None:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(DATA_PATH)
    df = pd.read_csv(DATA_PATH)
    rows = []
    for region, group in df.groupby("region"):
        for feature in OPTIONAL:
            rows.append({
                "region": region,
                "feature": feature,
                "available_records": int(group[feature].notna().sum()),
                "region_records": len(group),
                "availability_percent": 100 * group[feature].notna().mean(),
            })
    availability = pd.DataFrame(rows)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    availability.to_csv(OUTPUT_DIR / "regional_feature_availability.csv", index=False)
    if METRICS_PATH.is_file():
        pd.read_csv(METRICS_PATH).to_csv(OUTPUT_DIR / "controlled_overall_comparison.csv", index=False)
    if REGIONAL_PATH.is_file():
        pd.read_csv(REGIONAL_PATH).to_csv(OUTPUT_DIR / "controlled_regional_comparison.csv", index=False)
    (OUTPUT_DIR / "interpretation.txt").write_text(
        "All feature sets use the same enhanced dataset rows, GroupShuffleSplit seed, and held-out records. "
        "The optional features are not uniformly available by region. Their missing-value patterns therefore "
        "encode regional provenance, directly for categorical vehicle_class via the Unavailable category and "
        "through numeric imputation indicators for numeric optional features. Pooled score gains cannot by "
        "themselves establish real-world generalisation or causal feature value. Regional results, availability, "
        "the different national measurement systems, and limited USA sample size should be considered together.\n",
        encoding="utf-8",
    )
    print("Regional feature availability:")
    print(availability.to_string(index=False))
    print(f"\nReports saved: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
