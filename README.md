# Automobile Fuel Efficiency Prediction

Predict combined vehicle fuel efficiency in US miles per gallon (MPG) for vehicles from India, Canada, and the USA. The repository includes the processed datasets, model training scripts, a saved model, and a Streamlit application.

## Run the application

Use Python 3.10 or newer. From the project root in PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit. The processed datasets and compressed model bundle are included, so you can launch without retraining.

## Retrain the model

To rerun the baseline evaluation and rebuild the final model:

```powershell
python src/unified/train_random_forest.py
python src/unified/build_final_model.py
streamlit run app.py
```

To rebuild the datasets first, run:

```powershell
python src/unified/harmonize_categories.py
python src/unified/build_global_dataset.py
python src/unified/build_enhanced_global_dataset.py
```

The app predicts MPG from model year, engine size, make, model, transmission, fuel type, and region. It also shows equivalent km/L and L/100 km values. Navigation includes model evaluation and dataset insights.

## Data and model

The baseline model-ready data contains 32,027 records: Canada (27,613), India (3,651), and USA (763). India claimed km/L is converted using 1 km/L = 2.35215 US MPG. Canada combined L/100 km is converted using MPG = 235.215 / (L/100 km). USA combined MPG is retained.

The selected estimator is a Random Forest pipeline with imputation and one-hot encoding. Its grouped holdout metrics are MAE 0.6615 MPG, RMSE 1.2847 MPG, and R² 0.9817. These pooled metrics require care: the regional sources use different fuel-economy measurement methods and coverage varies substantially by region.

To rerun the enhanced feature experiment and its diagnostics:

```powershell
python src/unified/build_enhanced_global_dataset.py
python src/unified/evaluate_enhanced_global_model.py
python src/unified/analyze_enhanced_random_forest.py
```

## Project layout

```text
app.py                     Root Streamlit launcher
app/                       Streamlit application code
dataset/                   Regional raw and processed source data
models/final/              Saved final model and metadata
outputs/global/            Evaluation results used by the app
src/unified/               Data preparation, training, and analysis scripts
archive/                   Historical scripts and experiment artifacts
```

Install dependencies with `python -m pip install -r requirements.txt`. Core packages are pandas, NumPy, scikit-learn, joblib, Matplotlib, Seaborn, and Streamlit.
