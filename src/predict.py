import pandas as pd
import numpy as np
import joblib
import os
import warnings


warnings.simplefilter(action="ignore", category=FutureWarning)

print("--- Starting Standalone 4-Week Forecast ---")

# --- Define Paths ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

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

all_forecasts = []

# --- Start Forecasting Loop ---
for size in ["32", "48", "60"]:
    print(f"\nForecasting for: Size {size}")

    # --- A. Load PRE-TRAINED Model (Assuming file exists) ---
    model_filename = f"model_size_{size}.joblib"
    model_load_path = os.path.join(MODELS_DIR, model_filename)
    model = joblib.load(model_load_path)  # Removed try-except

    # --- B. Load Historical Data (Assuming file exists) ---
    data_filename = f"weekly_data_size_{size}.csv"
    data_path = os.path.join(DATA_DIR, data_filename)
    df = pd.read_csv(data_path)  # Removed os.path.exists check
    df["date"] = pd.to_datetime(df["date"])

    # --- C. Prepare for Recursive Forecast ---
    features = FEATURE_LISTS[size]  # Assuming size key exists

    last_known_data_row = df.tail(1)
    price_history = list(df[TARGET])
    quantity_history = list(df["total_quantity"])
    current_last_date = last_known_data_row["date"].iloc[0]

    static_features = {}
    static_cols = ["company_region_encoded", "product_category03"]
    for col in static_cols:
        if col in features:
            if col in last_known_data_row.columns:
                static_features[col] = last_known_data_row[col].iloc[0]
            # Removed warning print for missing static col

    forecast_results = []

    # --- D. Recursive Loop ---
    for i in range(4):
        next_date = current_last_date + pd.Timedelta(weeks=1)
        new_row = {}
        # Date features
        new_row["year"] = next_date.year
        new_row["month"] = next_date.month
        new_row["week_of_year"] = next_date.isocalendar().week
        # Lag features
        new_row["lag_avg_price_per_case_1w"] = (
            price_history[-1] if len(price_history) >= 1 else np.nan
        )
        new_row["lag_avg_price_per_case_2w"] = (
            price_history[-2] if len(price_history) >= 2 else np.nan
        )
        new_row["lag_avg_price_per_case_4w"] = (
            price_history[-4] if len(price_history) >= 4 else np.nan
        )
        new_row["lag_total_quantity_kg_1w"] = (
            quantity_history[-1] if len(quantity_history) >= 1 else np.nan
        )
        # Rolling features
        new_row["rolling_avg_price_4w"] = (
            np.mean(price_history[-4:]) if len(price_history) >= 1 else np.nan
        )
        new_row["rolling_avg_quantity_4w"] = (
            np.mean(quantity_history[-4:]) if len(quantity_history) >= 1 else np.nan
        )
        # Static features
        new_row.update(static_features)

        # Make prediction
        X_future = pd.DataFrame([new_row])
        X_future = X_future.reindex(columns=features, fill_value=0)

        # Kept warning for NaNs as it might affect prediction quality
        if X_future.isnull().values.any():
            print(f"Warning: NaNs detected in features for Week +{i+1}, Size {size}.")

        predicted_price = model.predict(X_future)[0]
        predicted_price_float = float(predicted_price)

        # Store result
        forecast_results.append(
            {
                "Size": size,
                "Forecast_Week": f"Week +{i+1}",
                "Date": next_date.strftime("%Y-%m-%d"),
                "Predicted_Price": predicted_price_float,
            }
        )

        # Update history
        price_history.append(predicted_price)
        quantity_history.append(
            new_row["rolling_avg_quantity_4w"]
            if not np.isnan(new_row["rolling_avg_quantity_4w"])
            else quantity_history[-1]
        )
        current_last_date = next_date

    all_forecasts.extend(forecast_results)

# --- 3. Display Final Results ---
print("\n--- Final 4-Week Forecast ---")
final_forecast_df = pd.DataFrame(all_forecasts)

if final_forecast_df.empty:
    print("No forecasts were generated. Check for errors above.")
else:
    final_pivot = final_forecast_df.pivot_table(
        index="Size", columns="Date", values="Predicted_Price"
    )
    if not final_pivot.empty:
        final_pivot = final_pivot.reindex(sorted(final_pivot.columns), axis=1)

    print(final_pivot)

    # Save forecast
    forecast_csv_path = os.path.join(BASE_DIR, "final_4_week_price_forecast.csv")
    final_pivot.to_csv(forecast_csv_path)
    print(f"\nForecast saved to: {forecast_csv_path}")
