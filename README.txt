# Demand & Sales Price Forecasting System 📊

A machine learning-based system for forecasting avocado sales demand and pricing across different product sizes (32, 48, 60) using time series analysis and predictive modeling.

---

## 📋 Table of Contents

* [Project Overview](#project-overview)
* [Project Structure](#project-structure)
* [Data Pipeline](#data-pipeline)
* [Workflow](#workflow)
* [Technologies & Dependencies](#technologies--dependencies)
* [Setup Instructions](#setup-instructions)
* [Usage Guide](#usage-guide)
* [Model Details](#model-details)
* [API Endpoints](#api-endpoints)
* [Dashboard Features](#dashboard-features)
* [Output Files](#output-files)
* [Key Scripts Overview](#key-scripts-overview)
* [Notes & Troubleshooting](#notes--troubleshooting)
* [Author & License](#author--license)

---

## 🎯 Project Overview

This project predicts **average price per case** for avocados across three size categories (32, 48, 60 count) using:

* **Historical time series data** with lag features and rolling averages
* **Machine Learning Models**: XGBoost (sizes 32 & 60) and Random Forest (size 48)
* **Interactive Dashboard** for data exploration and visualization
* **REST API** for programmatic predictions
* **4-week recursive forecasts** with dynamic feature engineering

---

## 📁 Project Structure

```
demand-sales/
├── data/
│   ├── demand_sales_data.csv
│   ├── cleaned_data.csv
│   ├── weekly_data_size_32.csv
│   ├── weekly_data_size_48.csv
│   ├── weekly_data_size_60.csv
├── models/
│   ├── model_size_32.joblib
│   ├── model_size_48.joblib
│   ├── model_size_60.joblib
├── notebooks/
│   ├── data_preprocessing.ipynb
│   ├── devide.ipynb
├── src/
│   ├── main.py
│   ├── train.py
│   ├── predict.py
│   ├── eda_plotly.py
│   ├── feature-selection.py
├── fenv/
├── final_4_week_price_forecast.csv
└── README.md
```

---

## 🔄 Data Pipeline

### 1. Raw Data → [`data/demand_sales_data.csv`](data/demand_sales_data.csv)

* Columns: date, order_id, company, company_region, product_id, product, customer_id, quantity, price_per_case

### 2. Data Preprocessing → [`notebooks/data_preprocessing.ipynb`](notebooks/data_preprocessing.ipynb)

* Column normalization
* Data cleaning & validation
* Output: [`data/cleaned_data.csv`](data/cleaned_data.csv)

### 3. Feature Engineering → [`notebooks/devide.ipynb`](notebooks/devide.ipynb)

* Aggregation: weekly & product size
* Lag Features: 1, 2, 4-week lags
* Rolling averages: 4-week
* Temporal features: year, month, week_of_year
* Encoding: region & product category
* Output: `weekly_data_size_{32,48,60}.csv`

### 4. Feature Selection → [`src/feature-selection.py`](src/feature-selection.py)

* XGBoost importance & SelectKBest
* Generates feature importance plots

---

## 🚀 Workflow

```
Raw Data
   ↓
Data Preprocessing (data_preprocessing.ipynb)
   ↓
Feature Engineering (devide.ipynb)
   ↓
Feature Selection (feature-selection.py)
   ↓
Model Training (train.py)
   ↓
Trained Models → models/
   ↓
├─→ Batch Prediction (predict.py) → final_4_week_price_forecast.csv
├─→ API Predictions (main.py)
└─→ Dashboard Visualization (eda_plotly.py)
```

---

## 🛠️ Technologies & Dependencies

* Python 3.8+
* pandas, numpy
* scikit-learn, xgboost
* plotly, dash
* fastapi, uvicorn
* joblib, openpyxl

```bash
pip install pandas numpy scikit-learn xgboost plotly dash fastapi uvicorn joblib openpyxl
```

---

## ⚙️ Setup Instructions

1. Clone & navigate

```bash
cd d:\snake\demand-sales
```

2. Create virtual environment

```bash
python -m venv fenv
fenv\Scripts\activate
```

3. Install dependencies

```bash
pip install -r requirements.txt
```

4. Prepare data

* Ensure raw CSV exists
* Run preprocessing & feature engineering notebooks

---

## 📖 Usage Guide

### Train Models

```bash
python src/train.py
```

### Batch 4-week Forecast

```bash
python src/predict.py
```

### Run Dashboard

```bash
python src/eda_plotly.py
# opens at http://localhost:8050
```

### Run REST API

```bash
python src/main.py
# or uvicorn main:app --reload
```

---

## 🤖 Model Details

* **Target**: `price_per_case`
* **Size 32**: XGBoost
* **Size 48**: Random Forest
* **Size 60**: XGBoost

Top features include lag_price, rolling_avg_price_3w, rolling_avg_quantity_4w, week_of_year, month, year, and region encoding.

---

## 🌐 API Endpoints

* **GET /**: Welcome message
* **GET /predict/{size}**: 4-week forecast by size

---

## 📊 Dashboard Features

* Filters: date range, region, product type, size
* Plots: dual-axis trends, violin, treemap, bubble, heatmaps
* KPIs: total sales, total quantity, average price per case

---

## 📤 Output Files

| File                            | Description                |
| ------------------------------- | -------------------------- |
| final_4_week_price_forecast.csv | 4-week predictions         |
| models/model_size_32.joblib     | XGBoost model              |
| models/model_size_48.joblib     | Random Forest model        |
| models/model_size_60.joblib     | XGBoost model              |
| data/weekly_data_size_32.csv    | Weekly aggregation size 32 |
| data/weekly_data_size_48.csv    | Weekly aggregation size 48 |
| data/weekly_data_size_60.csv    | Weekly aggregation size 60 |

---

## 🔍 Key Scripts

* `train.py`: trains & saves models
* `predict.py`: batch forecast
* `main.py`: API server
* `eda_plotly.py`: interactive dashboard
* `feature-selection.py`: feature importance analysis

---

## 📝 Notes & Troubleshooting

* Recursive forecasting uses predicted values for lagged features
* Missing values handled via 0 imputation
* Dashboard filters: multi-select
* Common Issues:

  * `ModuleNotFoundError: openpyxl` → `pip install openpyxl`
  * Dashboard not loading → check port 8050
  * API not starting → ensure models exist

---

## 👤 Author & License

Forecasting avocado prices using ML (XGBoost & Random Forest).
Project created by Mousa Alazzeh.
