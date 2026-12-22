# Automobile Fuel Efficiency Prediction

A Machine Learning project that predicts automobile fuel efficiency (Miles Per Gallon) using vehicle specifications and Multiple Linear Regression.

## Project Overview

Fuel efficiency is an important factor when evaluating an automobile. This project uses historical automobile data to build a regression model that predicts a vehicle's fuel efficiency based on its technical characteristics.

The project implements **Multiple Linear Regression**, a supervised machine learning algorithm.

## Objectives

- Explore and understand the automobile dataset.
- Clean and preprocess the data.
- Handle missing values.
- Train a Multiple Linear Regression model.
- Evaluate prediction performance using regression metrics.
- Visualize actual and predicted fuel efficiency.
- Save the trained model for future predictions.

## Machine Learning Details

| Item | Description |
|---|---|
| Project | Automobile Fuel Efficiency Prediction |
| Category | Regression |
| Learning type | Supervised Learning |
| Algorithm | Multiple Linear Regression |
| Dataset | UCI Auto MPG |
| Target variable | MPG |
| Evaluation | MAE, MSE, RMSE, R² |

## Dataset

**Source:** [UCI Machine Learning Repository - Auto MPG](https://archive.ics.uci.edu/dataset/9/auto+mpg)

The dataset contains 398 automobile records, covering model years 1970 to 1982.

### Features

| Feature | Description |
|---|---|
| cylinders | Number of engine cylinders |
| displacement | Engine displacement |
| horsepower | Engine horsepower |
| weight | Vehicle weight |
| acceleration | Vehicle acceleration |
| model_year | Vehicle model year |
| origin | Country/region of vehicle origin |
| car_name | Automobile name |

**Target:** `mpg` (Miles Per Gallon)

The `car_name` field is excluded from model training. The `origin` field is one-hot encoded.

The original dataset contains six missing values in the horsepower column.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Project Structure

```text
Automobile_Fuel_Efficiency/
│
├── dataset/
│   ├── auto-mpg.data
│   └── auto-mpg.names
│
├── models/
│
├── outputs/
│   └── visualizations/
│
├── src/
│   ├── data_exploration.py
│   ├── preprocessing.py
│   ├── model_training.py
│   └── model_visualization.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd Automobile_Fuel_Efficiency
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the virtual environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

## Running the Project

Run the scripts from the project root directory.

### Step 1: Data Exploration

```bash
python src/data_exploration.py
```

### Step 2: Data Preprocessing

```bash
python src/preprocessing.py
```

### Step 3: Model Training

```bash
python src/model_training.py
```

### Step 4: Model Visualization

```bash
python src/model_visualization.py
```

The visualization script will be added in a later development stage.

## Model Evaluation

The initial model was trained using 318 records and evaluated using 80 testing records.

| Evaluation Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 2.2882 |
| Mean Squared Error (MSE) | 8.3387 |
| Root Mean Squared Error (RMSE) | 2.8877 |
| R² Score | 0.8449 |

The model achieved an R² score of 0.8449 on the test dataset, explaining approximately 84.49% of the variation in the observed MPG values.

These are initial results and may change if the preprocessing or modelling approach is improved.

## Development Progress

- [x] Project setup and dataset collection
- [x] Data exploration
- [x] Data preprocessing
- [x] Linear Regression model training
- [x] Initial model evaluation
- [ ] Model visualization
- [ ] Prediction testing
- [ ] Final documentation

## Author

Developed as a Machine Learning academic project.

## License and Dataset Attribution

The automobile dataset is provided by the UCI Machine Learning Repository. Refer to the original dataset page for its documentation and usage terms.

Dataset: https://archive.ics.uci.edu/dataset/9/auto+mpg