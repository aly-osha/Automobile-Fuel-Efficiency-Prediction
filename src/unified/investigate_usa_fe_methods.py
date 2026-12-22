
import os
import pandas as pd

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

INPUT_PATH = os.path.join(
    ROOT,
    "dataset/global/epa_2024.csv"
)

OUTPUT_DIR = os.path.join(
    ROOT,
    "outputs/global/dataset_audit/usa/feature_analysis"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


def main():

    df = pd.read_csv(INPUT_PATH, low_memory=False)

    df = df[
        (df["HYBRID_YN"] == "N") &
        (df["DRIVE_SOURCE_DESC"] == "Combustion Engine") &
        (df["FE_UNIT"] == "MPG")
    ].copy()

    target = "RND_5C_ADJ_MT_COMB_FE"

    df[target] = pd.to_numeric(
        df[target],
        errors="coerce"
    )

    print("=" * 70)
    print("USA FUEL ECONOMY CALCULATION METHOD ANALYSIS")
    print("=" * 70)

    print("\nMethod distribution:")

    print(
        df["FE_LABEL_CALC_APPROACH"]
        .value_counts(dropna=False)
    )

    print("\nTarget statistics by calculation method:")

    summary = (
        df.groupby(
            ["FE_LABEL_CALC_APPROACH",
             "FE_LABEL_CALC_APPROACH_DESC"],
            dropna=False
        )[target]
        .agg(["count", "mean", "std", "min", "median", "max"])
        .round(2)
    )

    print(summary.to_string())

    print("\nStop-start distribution by calculation method:")

    print(
        pd.crosstab(
            df["FE_LABEL_CALC_APPROACH"],
            df["EMSys (Stop/Start Sys) Desc"],
            margins=True
        ).to_string()
    )

    output_path = os.path.join(
        OUTPUT_DIR,
        "usa_fe_method_analysis.csv"
    )

    summary.to_csv(output_path)

    print(f"\nSaved report:\n{output_path}")


if __name__ == "__main__":
    main()
