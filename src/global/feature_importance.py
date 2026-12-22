
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "global"
    / "random_forest_global.pkl"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "global" / "feature_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD TRAINED MODEL
# --------------------------------------------------

def load_model():

    print("Loading trained Random Forest model...")

    model = joblib.load(MODEL_PATH)

    return model


# --------------------------------------------------
# 3. EXTRACT FEATURE IMPORTANCE
# --------------------------------------------------

def calculate_importance(model):

    preprocessor = model.named_steps["preprocessor"]

    regressor = model.named_steps["regressor"]

    feature_names = preprocessor.get_feature_names_out()

    importances = regressor.feature_importances_

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    return importance_df


# --------------------------------------------------
# 4. GROUP IMPORTANCE BY ORIGINAL FEATURE
# --------------------------------------------------

def group_importance(importance_df):

    original_features = [
        "Model year",
        "Engine size (L)",
        "Cylinders",
        "Make",
        "Vehicle class",
        "Transmission",
        "Fuel type"
    ]

    grouped = []

    for feature in original_features:

        if feature in [
            "Model year",
            "Engine size (L)",
            "Cylinders"
        ]:

            prefix = f"numerical__{feature}"

        else:

            prefix = f"categorical__{feature}_"

        matching = importance_df[
            importance_df["Feature"].str.startswith(prefix)
        ]

        grouped.append({
            "Feature": feature,
            "Importance": matching["Importance"].sum()
        })

    grouped_df = pd.DataFrame(grouped)

    grouped_df = grouped_df.sort_values(
        by="Importance",
        ascending=False
    )

    return grouped_df


# --------------------------------------------------
# 5. VISUALIZE IMPORTANCE
# --------------------------------------------------

def plot_importance(df, filename, title):

    plt.figure(figsize=(11, 7))

    sns.barplot(
        data=df,
        x="Importance",
        y="Feature"
    )

    plt.title(title)
    plt.xlabel("Feature Importance")
    plt.ylabel("Feature")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=300
    )

    plt.close()


# --------------------------------------------------
# 6. MAIN
# --------------------------------------------------

def main():

    print("=" * 60)
    print("RANDOM FOREST FEATURE IMPORTANCE ANALYSIS")
    print("=" * 60)

    model = load_model()

    importance_df = calculate_importance(model)

    grouped_df = group_importance(importance_df)

    print("\nFEATURE IMPORTANCE BY ORIGINAL FEATURE")
    print("-" * 60)

    print(
        grouped_df.to_string(
            index=False,
            formatters={
                "Importance": "{:.6f}".format
            }
        )
    )

    print("\nTOP 15 ENCODED FEATURES")
    print("-" * 60)

    print(
        importance_df.head(15).to_string(
            index=False,
            formatters={
                "Importance": "{:.6f}".format
            }
        )
    )

    grouped_df.to_csv(
        OUTPUT_DIR / "grouped_feature_importance.csv",
        index=False
    )

    importance_df.to_csv(
        OUTPUT_DIR / "encoded_feature_importance.csv",
        index=False
    )

    plot_importance(
        grouped_df,
        "grouped_feature_importance.png",
        "Random Forest: Feature Importance"
    )

    plot_importance(
        importance_df.head(15),
        "top_15_encoded_features.png",
        "Top 15 Encoded Features"
    )

    print("\nFeature importance analysis completed!")

    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
