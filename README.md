# Automobile Fuel Efficiency

Streamlit app and machine learning scripts for estimating combined vehicle fuel efficiency in US miles per gallon (MPG) across India, Canada, and the USA.

## Run the app

From the project root, create an environment, install dependencies, and start Streamlit:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

The saved model and processed datasets are included. The app does not retrain the model at startup.

## Retrain the final model

```powershell
python src/unified/train_random_forest.py
python src/unified/build_final_model.py
```

To rebuild the processed global datasets first:

```powershell
python src/unified/harmonize_categories.py
python src/unified/build_global_dataset.py
python src/unified/build_enhanced_global_dataset.py
```

To run the enhanced feature experiment and create its diagnostics:

```powershell
python src/unified/evaluate_enhanced_global_model.py
python src/unified/analyze_enhanced_random_forest.py
```

## Project layout

```text
app.py                    Streamlit launch entrypoint
app/                      App pages and prediction logic
dataset/                  Regional source and processed datasets
models/final/             Saved model and metadata
outputs/global/           Results used by the app
src/unified/              Dataset and model scripts
```

The app accepts model year, engine size, make, model, transmission, fuel type, and region. It displays MPG with km/L and L/100 km equivalents. The saved grouped-holdout Random Forest metrics are MAE 0.6615 MPG, RMSE 1.2847 MPG, and R² 0.9817.

## Data limitation

The three regional datasets use different fuel-economy measurement methods. Converting them to US MPG aligns units but does not make the underlying measurements equivalent. Regional coverage is also uneven, so interpret pooled metrics with care.
