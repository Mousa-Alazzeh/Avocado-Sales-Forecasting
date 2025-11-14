import os 
import warnings 
import traceback 
import numpy as np 
import pandas as pd 
import joblib 
from fastapi import FastAPI, HTTPException 
import uvicorn 
warnings.filterwarnings("ignore", category=FutureWarning) 
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) 
DATA_DIR = os.path.join(BASE_DIR, "data") 
MODELS_DIR = os.path.join(BASE_DIR, "models")

app = FastAPI(title="Avocado Price Forecasting API")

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

models = {}


@app.on_event("startup")
def load_models():
    print("🔄 Loading models...")
    for size in FEATURE_LISTS.keys():
        model_path = os.path.join(MODELS_DIR, f"model_size_{size}.joblib")
        if not os.path.exists(model_path):
            print(f"⚠️ Missing model: {model_path}")
            continue
        models[size] = joblib.load(model_path)
        print(f"✅ Loaded model for size {size}")
    print("🚀 All models ready.")


def forecast_next_4_weeks(size: str, model, features: list):
    data_path = os.path.join(DATA_DIR, f"weekly_data_size_{size}.csv")
    if not os.path.exists(data_path):
        raise HTTPException(status_code=500, detail=f"Missing data file: {data_path}")

    df = pd.read_csv(data_path)
    df["date"] = pd.to_datetime(df["date"])

    last_row = df.iloc[-1]
    price_hist = df[TARGET].tolist()
    qty_hist = df["total_quantity"].tolist()
    current_date = last_row["date"]

    static_features = {
        c: last_row[c]
        for c in ["company_region_encoded", "product_category03"]
        if c in df.columns and c in features
    }

    forecasts = []
    for i in range(4):
        next_date = current_date + pd.Timedelta(weeks=1)
        new_row = {
            "year": next_date.year,
            "month": next_date.month,
            "week_of_year": next_date.isocalendar().week,
            "lag_avg_price_per_case_1w": (
                price_hist[-1] if len(price_hist) >= 1 else np.nan
            ),
            "lag_avg_price_per_case_2w": (
                price_hist[-2] if len(price_hist) >= 2 else np.nan
            ),
            "lag_avg_price_per_case_4w": (
                price_hist[-4] if len(price_hist) >= 4 else np.nan
            ),
            "lag_total_quantity_1w": qty_hist[-1] if len(qty_hist) >= 1 else np.nan,
            "rolling_avg_price_4w": np.mean(price_hist[-4:]),
            "rolling_avg_quantity_4w": np.mean(qty_hist[-4:]),
            **static_features,
        }

        X = pd.DataFrame([new_row])
        for col in features:
            if col not in X.columns:
                X[col] = 0
        X = X[features].fillna(0)

        predicted = float(model.predict(X)[0])

        forecasts.append(
            {
                "size": size,
                "forecast_week": f"Week +{i+1}",
                "date": next_date.strftime("%Y-%m-%d"),
                "predicted_price": predicted,
            }
        )

        price_hist.append(predicted)
        qty_hist.append(new_row["rolling_avg_quantity_4w"] or qty_hist[-1])
        current_date = next_date

    return forecasts


@app.get("/")
def root():
    return {"message": "Avocado Forecast API is running. Visit /docs for usage."}


@app.get("/predict/{size}")
async def predict(size: str):
    if size not in models:
        raise HTTPException(
            status_code=404, detail=f"Invalid size: {size}. Valid: 32, 48, 60."
        )
    try:
        result = forecast_next_4_weeks(size, models[size], FEATURE_LISTS[size])
        return {"forecast": result}
    except Exception as e:
        print("❌ Forecast error:", e)
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Forecast error: {str(e)}")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
