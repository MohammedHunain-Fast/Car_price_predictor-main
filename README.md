# Car Price Predictor

An end-to-end machine learning project that estimates used and market vehicle prices from specifications such as engine power, fuel type, transmission, vehicle category, and model year.

The project implements Ordinary Least Squares (OLS) linear regression from scratch with NumPy, compares it with Ridge and Lasso baselines, generates exploratory and model-performance plots, and provides a Streamlit web interface.

## Features

- Custom OLS linear regression implemented with the normal equation
- Automatic fallback to the pseudoinverse if the normal equation is singular
- Data cleaning and 99th-percentile MSRP outlier removal
- Log transformation of the target MSRP value
- One-hot encoding and derived market-category features
- 80/20 train-test split and 5-fold cross-validation
- MAE, RMSE, R², adjusted R², and MAPE evaluation
- Comparison between OLS, Ridge, and Lasso regression
- Interactive Streamlit interface for price predictions
- Saved plots for EDA and model performance

## Project Structure

```text
Car_price_predictor-main/
├── app.py                 # Streamlit web application
├── main.py                # End-to-end training and evaluation pipeline
├── data_preprocessing.py  # Loading, cleaning, and feature engineering
├── linear_regression.py   # Custom NumPy OLS implementation
├── model.py               # Training, evaluation, saving, and prediction
├── evaluation.py          # Metrics and k-fold cross-validation
├── visualizations.py      # EDA and performance plot generation
├── data.csv               # Vehicle listings dataset
├── model_weights.npz      # Saved trained model weights
├── requirements.txt       # Python dependencies
└── plots/                 # Generated visualization images
```

## Dataset

The project uses the Kaggle **Car Features and MSRP** dataset, stored locally as `data.csv`.

It contains 16 columns, including:

- Make and model
- Model year
- Engine horsepower and cylinder count
- Fuel type
- Transmission and drive type
- Number of doors
- Market category
- Vehicle size and style
- Highway and city MPG
- Popularity
- MSRP

The original MSRP dataset is 11,914 rows. The pipeline removes duplicate and incomplete rows, filters out invalid prices, and caps values above the 99th percentile.

> **Mileage note:** The dataset does not include an odometer or mileage column. Mileage can be entered in the Streamlit interface, but it is stored for display and is not used as a trained model feature.

## Setup

### 1. Create a virtual environment

Windows:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train the Model

Run the complete pipeline from the project directory:

```bash
python main.py
```

This will:

1. Load and clean `data.csv`
2. Engineer features and log-transform MSRP
3. Split the data into training and test sets
4. Train custom OLS, Ridge, and Lasso models
5. Run 5-fold cross-validation
6. Save the OLS weights to `model_weights.npz`
7. Save generated charts to `plots/`

## Run the Streamlit App

After training the model, start the web interface:

```bash
streamlit run app.py
```

Open the local URL shown by Streamlit, normally `http://localhost:8501`.

Use the sidebar to select a brand, model, year, engine, fuel type, and transmission, then select **Predict Price**. The app also includes model insights and project information.

## Model Approach

The custom OLS model solves:

```text
beta = (X^T X)^(-1) X^T y
```

Where:

- `X` is the standardized feature matrix
- `y` is `log(MSRP + 1)`
- `beta` is the fitted coefficient vector

Numeric features are standardized before training. Ridge and Lasso are included as scikit-learn baselines for comparison. Final predictions are converted from the log scale back to US dollars with `expm1`.

## Requirements

- Python 3
- NumPy
- pandas
- scikit-learn
- Matplotlib
- Seaborn
- Streamlit

## Team

Developed as a Programming for AI course project at FAST-NUCES Karachi, Section BAI-3B.

- Mohammed Hunain - 25K-0068
- Hassan Ali Khan - 25K-0061
- Vinod Kumar - 25K-0114
