
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset" / "global" / "canada"

FILES = [
    "canada_1995_2014.csv",
    "canada_2015_2024.csv",
    "canada_2025.csv",
    "canada_2026.csv",
]


def load_csv(path):
    for encoding in ["utf-8-sig", "cp1252", "latin1"]:
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Cannot decode {path.name}")


def main():
    frames = []

    for filename in FILES:
        df = load_csv(DATASET_DIR / filename)
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)

    # Find hybrid-related vehicle names
    hybrid_mask = combined["Model"].str.contains(
        r"hybrid|plug.?in|phev",
        case=False,
        na=False,
        regex=True
    )

    hybrids = combined[hybrid_mask]

    print("=" * 65)
    print("CANADIAN HYBRID VEHICLE AUDIT")
    print("=" * 65)

    print("\nTotal records:", len(combined))
    print("Hybrid-labelled records:", len(hybrids))

    print("\nHybrid fuel type distribution:")
    print(hybrids["Fuel type"].value_counts().to_string())

    print("\nHybrid records by year:")
    print(
        hybrids["Model year"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nHybrid vehicle samples:")
    print(
        hybrids[
            [
                "Model year",
                "Make",
                "Model",
                "Fuel type",
                "Engine size (L)",
                "Combined (L/100 km)",
                "Combined (mpg)"
            ]
        ].head(30).to_string(index=False)
    )

    print("\nPotential non-hybrid gasoline/diesel records:")
    conventional = combined[
        combined["Fuel type"].isin(["X", "Z", "D"])
        & ~hybrid_mask
    ]

    print("Records:", len(conventional))


if __name__ == "__main__":
    main()
