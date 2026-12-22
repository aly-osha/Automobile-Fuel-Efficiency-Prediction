"""Streamlit app for the selected, saved common-feature model."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from src.unified.prediction_utils import predict_mpg


MODEL_PATH = ROOT / "models/final/automobile_fuel_efficiency_model.pkl"
BASELINE_DATA = ROOT / "dataset/global/processed/global_model_ready.csv"
ENHANCED_DATA = ROOT / "dataset/global/processed/global_enhanced.csv"
OUTPUTS = ROOT / "outputs/global"
MPG_PER_KM_L = 2.35215

st.set_page_config(page_title="Automobile Fuel Efficiency", page_icon="🚗", layout="wide")


@st.cache_resource
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError("Final model is missing. Run python src/unified/build_final_model.py first.")
    bundle = joblib.load(MODEL_PATH)
    if not isinstance(bundle, dict) or "pipeline" not in bundle:
        raise ValueError("Saved model bundle has an unexpected format")
    return bundle


@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required project data is missing: {path}")
    return pd.read_csv(path)


def show_home() -> None:
    st.title("Automobile Fuel Efficiency Prediction")
    st.write(
        "Estimate combined fuel efficiency in US miles per gallon (MPG) using vehicle "
        "specifications from India, Canada, and the USA."
    )
    col1, col2, col3 = st.columns(3)
    col1.metric("Supported regions", "3")
    col2.metric("Training records", f"{bundle['metadata']['training_rows']:,}")
    col3.metric("Target", "US MPG")
    st.subheader("How to read predictions")
    st.write("The model uses model year, engine size, make, model, transmission, fuel type, and region.")
    st.info(
        "The source measurements are not methodologically identical. Indian claimed mileage, "
        "Canadian NRCan ratings, and USA EPA ratings are converted to a shared MPG unit, but "
        "the conversion does not make the underlying tests equivalent."
    )


def show_prediction() -> None:
    st.title("Predict fuel efficiency")
    df = load_data(BASELINE_DATA)
    regions = sorted(df.region.dropna().unique())
    region = st.selectbox("Region", regions)
    regional = df[df.region == region]
    makes = sorted(regional.make.dropna().unique())
    make = st.selectbox("Make", makes)
    make_rows = regional[regional.make == make]
    models = sorted(make_rows.model.dropna().unique())
    model_name = st.selectbox("Model", models)
    vehicle_rows = make_rows[make_rows.model == model_name]

    years = pd.to_numeric(regional.model_year, errors="coerce").dropna()
    year = st.number_input(
        "Model year", min_value=int(years.min()), max_value=int(years.max()),
        value=int(pd.to_numeric(vehicle_rows.model_year).median()), step=1,
    )
    engines = pd.to_numeric(vehicle_rows.engine_size_l, errors="coerce").dropna()
    if engines.empty:
        engines = pd.to_numeric(regional.engine_size_l, errors="coerce").dropna()
    engine_size = st.number_input(
        "Engine size (L)", min_value=float(max(0.1, engines.min())),
        max_value=float(engines.max()), value=float(engines.median()), step=0.1,
    )

    transmissions = sorted(vehicle_rows.transmission.dropna().unique())
    fuel_types = sorted(vehicle_rows.fuel_type.dropna().unique())
    transmission = st.selectbox("Transmission", transmissions)
    fuel_type = st.selectbox("Fuel type", fuel_types)

    if st.button("Predict fuel efficiency", type="primary"):
        try:
            row = pd.DataFrame([{
                "model_year": int(year),
                "engine_size_l": float(engine_size),
                "make": make,
                "model": model_name,
                "transmission": transmission,
                "fuel_type": fuel_type,
                "region": region,
            }])
            prediction = predict_mpg(bundle["pipeline"], row.iloc[0].to_dict(), bundle["metadata"]["features"])
            c1, c2, c3 = st.columns(3)
            c1.metric("Predicted efficiency", f"{prediction:.2f} US MPG")
            c2.metric("Equivalent", f"{prediction / MPG_PER_KM_L:.2f} km/L")
            c3.metric("Equivalent", f"{235.215 / prediction:.2f} L/100 km")
            st.caption("The model is trained on records in the dataset; prediction quality may be lower for rare or out-of-range configurations.")
        except (ValueError, TypeError, KeyError) as exc:
            st.error(f"Could not create prediction: {exc}")


def show_evaluation() -> None:
    st.title("Model evaluation")
    overall_path = OUTPUTS / "model_comparison/overall_model_comparison.csv"
    regional_path = OUTPUTS / "model_comparison/regional_model_comparison.csv"
    if overall_path.is_file():
        st.subheader("Baseline model comparison")
        st.dataframe(pd.read_csv(overall_path), width="stretch", hide_index=True)
    if regional_path.is_file():
        st.subheader("Regional baseline results")
        st.dataframe(pd.read_csv(regional_path), width="stretch", hide_index=True)
    prediction_path = OUTPUTS / "random_forest/test_predictions.csv"
    if prediction_path.is_file():
        pred = pd.read_csv(prediction_path)
        fig, ax = plt.subplots(figsize=(7, 5))
        for region, group in pred.groupby("region"):
            ax.scatter(group.combined_mpg, group.predicted_mpg, s=10, alpha=0.4, label=region)
        low = min(pred.combined_mpg.min(), pred.predicted_mpg.min())
        high = max(pred.combined_mpg.max(), pred.predicted_mpg.max())
        ax.plot([low, high], [low, high], "k--")
        ax.set(xlabel="Actual US MPG", ylabel="Predicted US MPG", title="Selected baseline Random Forest holdout")
        ax.legend(title="Region")
        st.pyplot(fig)
        plt.close(fig)
    st.subheader("Enhanced experiment diagnostics")
    st.caption("The enhanced model is exploratory because optional-feature availability is region-linked.")
    error_dir = OUTPUTS / "enhanced_experiment/error_analysis"
    for name in ["actual_vs_predicted.png", "residual_diagnostics.png", "regional_mae.png", "mae_by_model_year.png"]:
        image_path = error_dir / name
        if image_path.is_file():
            st.image(str(image_path), caption=name.replace("_", " ").removesuffix(".png"), width="stretch")
    importance_path = OUTPUTS / "enhanced_experiment/permutation_importance.csv"
    if importance_path.is_file():
        st.subheader("Enhanced experiment permutation importance")
        st.dataframe(pd.read_csv(importance_path), width="stretch", hide_index=True)


def show_insights() -> None:
    st.title("Dataset insights")
    df = load_data(ENHANCED_DATA)
    left, right = st.columns(2)
    left.metric("Rows", f"{len(df):,}")
    right.metric("Regions", f"{df.region.nunique()}")
    st.subheader("Records by region")
    st.bar_chart(df.region.value_counts().sort_index())
    st.subheader("Fuel types by region")
    fuel_counts = pd.crosstab(df.region, df.fuel_type)
    st.bar_chart(fuel_counts)
    st.subheader("Model-year coverage")
    yearly = df.groupby(["model_year", "region"]).size().unstack(fill_value=0)
    st.line_chart(yearly)
    st.subheader("Fuel efficiency distribution")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for region, group in df.groupby("region"):
        ax.hist(group.combined_mpg, bins=35, alpha=0.45, label=region)
    ax.set(xlabel="Combined fuel efficiency (US MPG)", ylabel="Records", title="Fuel efficiency distribution by region")
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Some vehicle specifications are missing by design where source datasets do not provide them.")


try:
    bundle = load_model()
    st.sidebar.title("Navigation")
    page_options = ["Home", "Predict", "Model evaluation", "Dataset insights"]
    requested_page = st.query_params.get("page", "Home")
    if requested_page not in page_options:
        requested_page = "Home"
    page = st.sidebar.radio(
        "Choose a page", page_options, index=page_options.index(requested_page)
    )
    if page == "Home":
        show_home()
    elif page == "Predict":
        show_prediction()
    elif page == "Model evaluation":
        show_evaluation()
    else:
        show_insights()
except (FileNotFoundError, ValueError, OSError) as exc:
    st.error(str(exc))
