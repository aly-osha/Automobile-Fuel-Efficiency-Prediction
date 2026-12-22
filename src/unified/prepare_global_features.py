
import os
import warnings

import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

warnings.filterwarnings("ignore")


# ============================================================
# PATH CONFIGURATION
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
    "dataset/global/processed"
)

REPORT_DIR = os.path.join(
    ROOT,
    "outputs/global/feature_engineering"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# ============================================================
# FEATURE CONFIGURATION
# ============================================================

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

METADATA_COLUMNS = [
    "source",
    "original_transmission",
    "original_fuel_type"
]


# ============================================================
# LOAD DATASET
# ============================================================

def load_data():

    print("\nLOADING GLOBAL DATASET")

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(DATA_PATH)

    df = pd.read_csv(DATA_PATH)

    print(f"Dataset shape: {df.shape}")

    return df


# ============================================================
# VALIDATE FEATURES
# ============================================================

def validate_features(df):

    print("\nVALIDATING FEATURES")

    required_columns = FEATURES + [TARGET]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if df[required_columns].isnull().any().any():
        raise ValueError(
            "Missing values detected in modelling columns."
        )

    if not np.isfinite(
        df[NUMERICAL_FEATURES + [TARGET]].to_numpy()
    ).all():
        raise ValueError(
            "Non-finite numerical values detected."
        )

    if (df[TARGET] <= 0).any():
        raise ValueError("Invalid target values detected.")

    print("Feature validation successful.")


# ============================================================
# FEATURE CARDINALITY ANALYSIS
# ============================================================

def cardinality_analysis(df):

    print("\nCATEGORICAL FEATURE CARDINALITY")

    rows = []

    for column in CATEGORICAL_FEATURES:

        rows.append({
            "feature": column,
            "unique_values": df[column].nunique(),
            "missing_values": df[column].isnull().sum()
        })

    report = pd.DataFrame(rows)

    report.to_csv(
        os.path.join(
            REPORT_DIR,
            "categorical_cardinality.csv"
        ),
        index=False
    )

    print(report.to_string(index=False))

    return report


# ============================================================
# CREATE PREPROCESSING PIPELINE
# ============================================================

def create_preprocessor():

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
        ],
        remainder="drop"
    )

    return preprocessor


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

def split_data(df):

    print("\nCREATING TRAIN / TEST SPLIT")

    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    print(f"Training records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")

    split_summary = pd.DataFrame({
        "dataset": ["Training", "Testing"],
        "records": [len(X_train), len(X_test)]
    })

    split_summary.to_csv(
        os.path.join(
            REPORT_DIR,
            "train_test_split_summary.csv"
        ),
        index=False
    )

    return X_train, X_test, y_train, y_test


# ============================================================
# FIT AND TRANSFORM FEATURES
# ============================================================

def transform_features(
    preprocessor,
    X_train,
    X_test
):

    print("\nFITTING PREPROCESSING PIPELINE")

    X_train_processed = preprocessor.fit_transform(
        X_train
    )

    X_test_processed = preprocessor.transform(
        X_test
    )

    feature_names = preprocessor.get_feature_names_out()

    print(
        f"Original feature count: {len(FEATURES)}"
    )

    print(
        f"Transformed feature count: {len(feature_names)}"
    )

    print(
        f"Training matrix shape: {X_train_processed.shape}"
    )

    print(
        f"Testing matrix shape: {X_test_processed.shape}"
    )

    return (
        X_train_processed,
        X_test_processed,
        feature_names
    )


# ============================================================
# SAVE FEATURE INFORMATION
# ============================================================

def save_feature_information(
    feature_names,
    preprocessor
):

    feature_report = pd.DataFrame({
        "transformed_feature": feature_names
    })

    feature_report.to_csv(
        os.path.join(
            REPORT_DIR,
            "transformed_feature_names.csv"
        ),
        index=False
    )

    # Save the fitted preprocessor for reuse.
    import joblib

    model_path = os.path.join(
        OUTPUT_DIR,
        "global_preprocessor.pkl"
    )

    joblib.dump(
        preprocessor,
        model_path
    )

    print(f"\nPreprocessor saved: {model_path}")


# ============================================================
# BASELINE RANDOM FOREST
# ============================================================

def baseline_model(
    X_train_processed,
    X_test_processed,
    y_train,
    y_test
):

    print("\nTRAINING BASELINE RANDOM FOREST")

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=1
    )

    model.fit(
        X_train_processed,
        y_train
    )

    predictions = model.predict(
        X_test_processed
    )

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    mse = mean_squared_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(mse)

    r2 = r2_score(
        y_test,
        predictions
    )

    results = pd.DataFrame({
        "metric": [
            "MAE",
            "MSE",
            "RMSE",
            "R2"
        ],
        "value": [
            mae,
            mse,
            rmse,
            r2
        ]
    })

    results.to_csv(
        os.path.join(
            REPORT_DIR,
            "baseline_random_forest_metrics.csv"
        ),
        index=False
    )

    print("\nBASELINE MODEL RESULTS")
    print(results.to_string(index=False))

    return model


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("GLOBAL FEATURE ENGINEERING")
    print("=" * 75)

    df = load_data()

    validate_features(df)

    cardinality_analysis(df)

    X_train, X_test, y_train, y_test = split_data(df)

    preprocessor = create_preprocessor()

    (
        X_train_processed,
        X_test_processed,
        feature_names
    ) = transform_features(
        preprocessor,
        X_train,
        X_test
    )

    save_feature_information(
        feature_names,
        preprocessor
    )

    baseline_model(
        X_train_processed,
        X_test_processed,
        y_train,
        y_test
    )

    print("\n" + "=" * 75)
    print("GLOBAL FEATURE ENGINEERING COMPLETED")
    print("=" * 75)

    print(f"\nReports saved in:\n{REPORT_DIR}")


if __name__ == "__main__":
    main()
