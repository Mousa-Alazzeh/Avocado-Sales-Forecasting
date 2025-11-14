import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
import joblib
import os
import warnings

warnings.simplefilter(action="ignore", category=FutureWarning)

# --- Define Paths ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# --- Configurations ---
TARGET = "avg_price_per_case"
FEATURE_LISTS = {
    "32": [
        "lag_total_quantity_1w",
        "rolling_avg_price_4w",
        "lag_avg_price_per_case_2w",
        "lag_avg_price_per_case_1w",
        "lag_avg_price_per_case_4w",
        "rolling_avg_quantity_4w",
        "week_of_year",
        "month",
        "year",
    ],
    "48": [
        "lag_total_quantity_1w",
        "rolling_avg_price_4w",
        "rolling_avg_quantity_4w",
        "lag_avg_price_per_case_2w",
        "lag_avg_price_per_case_1w",
        "lag_avg_price_per_case_4w",
        "month",
        "week_of_year",
        "year",
        "company_region_encoded",
    ],
    "60": [
        "lag_total_quantity_1w",
        "lag_avg_price_per_case_4w",
        "week_of_year",
        "rolling_avg_price_4w",
        "lag_avg_price_per_case_1w",
        "rolling_avg_quantity_4w",
        "lag_avg_price_per_case_2w",
        "year",
        "month",
        "company_region_encoded",
    ],
}
BEST_PARAMS = {
    "32": {
        "subsample": 0.8,
        "n_estimators": 100,
        "max_depth": 7,
        "learning_rate": 0.01,
        "colsample_bytree": 0.8,
    },
    "48": {
        "n_estimators": 100,
        "min_samples_split": 10,
        "min_samples_leaf": 4,
        "max_features": "sqrt",
        "max_depth": 5,
    },
    "60": {
        "subsample": 0.9,
        "n_estimators": 100,
        "max_depth": 5,
        "learning_rate": 0.01,
        "colsample_bytree": 0.9,
    },
}

# --- Training and Saving Loop ---
for size in ["32", "48", "60"]:
    data_filename = f"weekly_data_size_{size}.csv"
    data_path = os.path.join(DATA_DIR, data_filename)

    if not os.path.exists(data_path):
        print(f"File not found: {data_path}. Skipping size {size}.")
        continue

    df = pd.read_csv(data_path)
    print(f"\nProcessing model for: Size {size}")

    features = FEATURE_LISTS[size]
    params = BEST_PARAMS[size]

    if size == "48":
        model = RandomForestRegressor(random_state=42, n_jobs=-1, **params)
    else:
        model = xgb.XGBRegressor(random_state=42, **params)

    X_full = df[features]
    y_full = df[TARGET]

    # *** Step 1: Train the model ***
    model.fit(X_full, y_full)

    # *** Step 2: Save the model ***
    model_filename = f"model_size_{size}.joblib"
    model_save_path = os.path.join(MODELS_DIR, model_filename)
    joblib.dump(model, model_save_path)
    print(f"Model saved: {model_save_path}")

print("\n--- All models trained and saved. ---")
