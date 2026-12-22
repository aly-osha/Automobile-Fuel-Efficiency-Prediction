
import os
import warnings

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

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
    "outputs/global/feature_ablation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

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

GROUP_COLUMNS = [
    "make",
    "model",
    "model_year",
    "engine_size_l",
    "transmission",
    "fuel_type",
    "region"
]

RANDOM_STATE = 42


# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

EXPERIMENTS = {
    "A_Full_Model": [],

    "B_Without_Region": [
        "region"
    ],

    "C_Without_Make": [
        "make"
    ],

    "D_Without_Model": [
        "model"
    ],

    "E_Without_Transmission": [
        "transmission"
    ],

    "F_Without_Make_Model": [
        "make",
        "model"
    ],

    "G_Without_Region_Make_Model": [
        "region",
        "make",
        "model"
    ]
}


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("\nLOADING DATASET")

    df = pd.read_csv(DATA_PATH)

    print(f"Dataset shape: {df.shape}")

    return df


# ============================================================
# CREATE GROUPS
# ============================================================

def create_groups(df):

    return df.groupby(
        GROUP_COLUMNS,
        dropna=False,
        sort=False
    ).ngroup()


# ============================================================
# CREATE PREPROCESSOR
# ============================================================

def create_preprocessor(
    numerical_features,
    categorical_features
):

    transformers = []

    if numerical_features:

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

        transformers.append(
            (
                "numerical",
                numerical_pipeline,
                numerical_features
            )
        )

    if categorical_features:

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

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_features
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )


# ============================================================
# CREATE MODEL
# ============================================================

def create_model(
    numerical_features,
    categorical_features
):

    preprocessor = create_preprocessor(
        numerical_features,
        categorical_features
    )

    return Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor
            ),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=200,
                    random_state=RANDOM_STATE,
                    n_jobs=1
                )
            )
        ]
    )


# ============================================================
# EVALUATE EXPERIMENT
# ============================================================

def evaluate_experiment(
    name,
    removed_features,
    train_df,
    test_df
):

    print("\n" + "-" * 65)

    print(f"EXPERIMENT: {name}")

    print("-" * 65)

    numerical_features = [
        feature
        for feature in NUMERICAL_FEATURES
        if feature not in removed_features
    ]

    categorical_features = [
        feature
        for feature in CATEGORICAL_FEATURES
        if feature not in removed_features
    ]

    selected_features = (
        numerical_features
        + categorical_features
    )

    print(f"Selected features: {selected_features}")

    model = create_model(
        numerical_features,
        categorical_features
    )

    X_train = train_df[selected_features]
    X_test = test_df[selected_features]

    y_train = train_df[TARGET]
    y_test = test_df[TARGET]

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(X_test)

    mse = mean_squared_error(
        y_test,
        predictions
    )

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(mse)

    r2 = r2_score(
        y_test,
        predictions
    )

    result = {
        "experiment": name,
        "removed_features": (
            ", ".join(removed_features)
            if removed_features
            else "None"
        ),
        "feature_count": len(selected_features),
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    }

    print(f"MAE:  {mae:.6f}")
    print(f"MSE:  {mse:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"R2:   {r2:.6f}")

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)

    print("GLOBAL MODEL FEATURE ABLATION STUDY")

    print("=" * 75)

    df = load_data()

    groups = create_groups(df)

    # --------------------------------------------------------
    # SAME GROUP SPLIT FOR EVERY EXPERIMENT
    # --------------------------------------------------------

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=RANDOM_STATE
    )

    train_idx, test_idx = next(
        splitter.split(
            df,
            df[TARGET],
            groups=groups
        )
    )

    train_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()

    train_groups = set(
        groups.iloc[train_idx]
    )

    test_groups = set(
        groups.iloc[test_idx]
    )

    overlap = train_groups.intersection(
        test_groups
    )

    print(f"\nTraining records: {len(train_df)}")
    print(f"Testing records: {len(test_df)}")
    print(f"Group overlap: {len(overlap)}")

    if overlap:

        raise RuntimeError(
            "Configuration overlap detected."
        )

    # --------------------------------------------------------
    # RUN ALL EXPERIMENTS
    # --------------------------------------------------------

    results = []

    for name, removed_features in EXPERIMENTS.items():

        result = evaluate_experiment(
            name,
            removed_features,
            train_df,
            test_df
        )

        results.append(result)

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "RMSE"
    )

    results_path = os.path.join(
        OUTPUT_DIR,
        "feature_ablation_results.csv"
    )

    results_df.to_csv(
        results_path,
        index=False
    )

    print("\nFINAL FEATURE ABLATION RESULTS")

    print(
        results_df.to_string(index=False)
    )

    print("\n" + "=" * 75)

    print("FEATURE ABLATION STUDY COMPLETED")

    print("=" * 75)

    print(f"\nResults saved:\n{results_path}")


if __name__ == "__main__":

    main()
