import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

DATA_PATH = os.path.join(
    ROOT,
    "dataset/global/processed/global_model_ready.csv"
)

OUTPUT_DIR = os.path.join(
    ROOT,
    "outputs/global/feature_importance"
)

FIGURE_DIR = os.path.join(
    OUTPUT_DIR,
    "figures"
)

REPORT_DIR = os.path.join(
    OUTPUT_DIR,
    "reports"
)

os.makedirs(FIGURE_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

TARGET = "combined_mpg"

NUMERICAL_FEATURES = [
    "model_year",
    "engine_size_l"
]

CATEGORICAL_FEATURES = [
    "make",
    "model",
    "transmission",
    "fuel_type",
    "region"
]

FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

GROUP_COLUMNS = [
    "make",
    "model",
    "model_year",
    "engine_size_l",
    "transmission",
    "fuel_type",
    "region"
]


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("\nLOADING DATASET")

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(DATA_PATH)

    df = pd.read_csv(DATA_PATH)

    print(f"Dataset shape: {df.shape}")

    return df


# ============================================================
# CREATE GROUPS
# ============================================================

def create_groups(df):

    print("\nCREATING VEHICLE CONFIGURATION GROUPS")

    groups = df.groupby(
        GROUP_COLUMNS,
        dropna=False,
        sort=False
    ).ngroup()

    print(f"Total records: {len(df)}")
    print(f"Unique configurations: {groups.nunique()}")

    return groups


# ============================================================
# CREATE MODEL
# ============================================================

def create_model():

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                NUMERICAL_FEATURES
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES
            )
        ]
    )

    model = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor
            ),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=200,
                    random_state=42,
                    n_jobs=1
                )
            )
        ]
    )

    return model


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

def analyze_importance(model):

    print("\nEXTRACTING RANDOM FOREST FEATURE IMPORTANCE")

    preprocessor = model.named_steps["preprocessor"]

    regressor = model.named_steps["regressor"]

    transformed_names = (
        preprocessor.get_feature_names_out()
    )

    importance = regressor.feature_importances_

    feature_importance = pd.DataFrame({
        "transformed_feature": transformed_names,
        "importance": importance
    })

    # --------------------------------------------------------
    # MAP TRANSFORMED FEATURES TO ORIGINAL FEATURES
    # --------------------------------------------------------

    original_features = []

    for transformed_name in transformed_names:

        clean_name = transformed_name.split(
            "__",
            1
        )[-1]

        matched_feature = None

        # Numerical features retain their original names.
        for column in NUMERICAL_FEATURES:

            if clean_name == column:

                matched_feature = column
                break

        # Categorical features are One-Hot Encoded.
        # Their transformed names start with the
        # original column name followed by an underscore.
        if matched_feature is None:

            for column in CATEGORICAL_FEATURES:

                if clean_name.startswith(column + "_"):

                    matched_feature = column
                    break

        if matched_feature is None:

            raise ValueError(
                "Could not identify original feature "
                f"for transformed feature: {transformed_name}"
            )

        original_features.append(matched_feature)

    feature_importance["original_feature"] = (
        original_features
    )

    # --------------------------------------------------------
    # AGGREGATE IMPORTANCE BY ORIGINAL FEATURE
    # --------------------------------------------------------

    grouped = (
        feature_importance
        .groupby("original_feature")["importance"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )

    grouped.columns = [
        "feature",
        "total_importance"
    ]

    grouped["importance_percentage"] = (
        grouped["total_importance"] * 100
    )

    grouped.to_csv(
        os.path.join(
            REPORT_DIR,
            "aggregated_feature_importance.csv"
        ),
        index=False
    )

    # --------------------------------------------------------
    # SAVE INDIVIDUAL ENCODED FEATURE IMPORTANCE
    # --------------------------------------------------------

    feature_importance.sort_values(
        "importance",
        ascending=False
    ).to_csv(
        os.path.join(
            REPORT_DIR,
            "individual_encoded_feature_importance.csv"
        ),
        index=False
    )

    print("\nCORRECTED AGGREGATED FEATURE IMPORTANCE")

    print(
        grouped.to_string(index=False)
    )

    print(
        f"\nTotal importance: "
        f"{grouped['total_importance'].sum():.6f}"
    )

    return grouped


# ============================================================
# FEATURE IMPORTANCE VISUALIZATION
# ============================================================

def plot_importance(grouped):

    print("\nGENERATING FEATURE IMPORTANCE GRAPH")

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=grouped,
        x="importance_percentage",
        y="feature"
    )

    plt.title(
        "Global Random Forest Feature Importance"
    )

    plt.xlabel("Importance (%)")
    plt.ylabel("Original Feature")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            FIGURE_DIR,
            "aggregated_feature_importance.png"
        ),
        dpi=300
    )

    plt.close()


# ============================================================
# PERMUTATION IMPORTANCE
# ============================================================

def analyze_permutation_importance(
    model,
    X_test,
    y_test
):

    print("\nCALCULATING PERMUTATION IMPORTANCE")

    result = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=5,
        random_state=42,
        scoring="r2",
        n_jobs=1
    )

    permutation_df = pd.DataFrame({
        "feature": FEATURES,
        "mean_importance": result.importances_mean,
        "std_importance": result.importances_std
    })

    permutation_df = permutation_df.sort_values(
        "mean_importance",
        ascending=False
    )

    permutation_df.to_csv(
        os.path.join(
            REPORT_DIR,
            "permutation_importance.csv"
        ),
        index=False
    )

    print("\nPERMUTATION IMPORTANCE")

    print(
        permutation_df.to_string(index=False)
    )

    # --------------------------------------------------------
    # PERMUTATION IMPORTANCE GRAPH
    # --------------------------------------------------------

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=permutation_df,
        x="mean_importance",
        y="feature"
    )

    plt.title(
        "Permutation Feature Importance"
    )

    plt.xlabel("Mean Reduction in R²")
    plt.ylabel("Feature")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            FIGURE_DIR,
            "permutation_importance.png"
        ),
        dpi=300
    )

    plt.close()

    return permutation_df


# ============================================================
# SAVE ANALYSIS SUMMARY
# ============================================================

def save_analysis_summary(
    grouped,
    permutation_df
):

    summary_path = os.path.join(
        REPORT_DIR,
        "feature_importance_summary.txt"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "GLOBAL FEATURE IMPORTANCE ANALYSIS\n"
        )

        file.write("=" * 60 + "\n\n")

        file.write(
            "RANDOM FOREST FEATURE IMPORTANCE\n\n"
        )

        file.write(
            grouped.to_string(index=False)
        )

        file.write(
            "\n\nPERMUTATION FEATURE IMPORTANCE\n\n"
        )

        file.write(
            permutation_df.to_string(index=False)
        )

        file.write(
            "\n\nNOTE:\n"
        )

        file.write(
            "Random Forest importance is aggregated across "
            "one-hot encoded categories.\n"
        )

        file.write(
            "Permutation importance measures the change "
            "in model performance when a feature is shuffled.\n"
        )

        file.write(
            "Importance values describe predictive contribution, "
            "not causal relationships.\n"
        )

    print(f"\nSummary saved: {summary_path}")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)

    print(
        "GLOBAL FEATURE IMPORTANCE ANALYSIS"
    )

    print("=" * 75)

    # --------------------------------------------------------
    # 1. LOAD DATA
    # --------------------------------------------------------

    df = load_data()

    # --------------------------------------------------------
    # 2. CREATE GROUPS
    # --------------------------------------------------------

    groups = create_groups(df)

    # --------------------------------------------------------
    # 3. GROUP-AWARE SPLIT
    # --------------------------------------------------------

    print("\nCREATING GROUP-AWARE TRAIN / TEST SPLIT")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(
            df[FEATURES],
            df[TARGET],
            groups=groups
        )
    )

    X_train = df.iloc[train_idx][FEATURES]

    X_test = df.iloc[test_idx][FEATURES]

    y_train = df.iloc[train_idx][TARGET]

    y_test = df.iloc[test_idx][TARGET]

    train_groups = set(
        groups.iloc[train_idx]
    )

    test_groups = set(
        groups.iloc[test_idx]
    )

    overlap = train_groups.intersection(
        test_groups
    )

    print(f"Training records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")
    print(f"Overlapping configurations: {len(overlap)}")

    if overlap:

        raise RuntimeError(
            "Group overlap detected!"
        )

    # --------------------------------------------------------
    # 4. TRAIN MODEL
    # --------------------------------------------------------

    model = create_model()

    print("\nTRAINING RANDOM FOREST")

    model.fit(
        X_train,
        y_train
    )

    print("Training completed.")

    # --------------------------------------------------------
    # 5. RANDOM FOREST IMPORTANCE
    # --------------------------------------------------------

    grouped = analyze_importance(model)

    plot_importance(grouped)

    # --------------------------------------------------------
    # 6. PERMUTATION IMPORTANCE
    # --------------------------------------------------------

    permutation_df = analyze_permutation_importance(
        model,
        X_test,
        y_test
    )

    # --------------------------------------------------------
    # 7. SAVE SUMMARY
    # --------------------------------------------------------

    save_analysis_summary(
        grouped,
        permutation_df
    )

    # --------------------------------------------------------
    # 8. COMPLETION
    # --------------------------------------------------------

    print("\n" + "=" * 75)

    print(
        "FEATURE IMPORTANCE ANALYSIS COMPLETED"
    )

    print("=" * 75)

    print(
        f"\nFigures saved in:\n{FIGURE_DIR}"
    )

    print(
        f"\nReports saved in:\n{REPORT_DIR}"
    )


if __name__ == "__main__":

    main()
