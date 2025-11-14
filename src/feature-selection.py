import pandas as pd
import xgboost as xgb
import plotly.express as px
import plotly.io as pio
import os

# Setup
pio.renderers.default = "vscode+browser"  # Or "notebook", "browser", etc.

# --- Define Paths ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

# --- Configuration ---
TARGET = "avg_price_per_case"
COLUMNS_TO_DROP = ["date", TARGET, "product_category01", "total_quantity"]

print("--- Starting Feature Selection Process ---")  # Kept: Start indicator
final_feature_lists = {}

# --- Loop Through Sizes ---
for size in ["32", "48", "60"]:
    file_path = os.path.join(DATA_DIR, f"weekly_data_size_{size}.csv")

    print(f"Processing Size: {size}")  # Kept: Clear indicator of current step


    # Load data (assuming file exists)
    df = pd.read_csv(file_path)

    # --- Define Features (X) and Target (y) ---
    y = df[TARGET]
    X = df.drop(columns=COLUMNS_TO_DROP, errors="ignore")  # errors='ignore' is safe

    if X.empty:
        # Kept: Important warning if features are missing
        print(
            f"Warning: No features found (X is empty) in {file_path}. Skipping size {size}."
        )
        continue

    # --- Time Series Split ---
    test_percentage = 0.20
    split_point = int(len(df) * (1 - test_percentage))
    X_train, y_train = X.iloc[:split_point], y.iloc[:split_point]
    X_test, y_test = X.iloc[split_point:], y.iloc[split_point:]

    # --- Train XGBoost Model ---
    model_fs = xgb.XGBRegressor(
        n_estimators=100, random_state=42, early_stopping_rounds=10
    )
    # print("Training initial model to find feature importance...") # Removed
    model_fs.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    # --- Extract and Display Importance ---
    importances = model_fs.feature_importances_
    importance_df = pd.DataFrame({"Feature": X.columns, "Importance": importances})
    importance_df = importance_df.sort_values(by="Importance", ascending=False)

    # Select features with importance > 0
    top_features = importance_df[importance_df["Importance"] > 0]["Feature"].tolist()
    final_feature_lists[size] = top_features

    # --- Plot Importance ---
    fig = px.bar(
        importance_df[
            importance_df["Importance"] > 0
        ],  # Only plot features with >0 importance
        x="Importance",
        y="Feature",
        orientation="h",
        title=f"Feature Importance - Avocado Size {size}",
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    fig.show()  

# --- Final Summary ---
print("--- Feature selection process completed. ---")  # Kept: End indicator
print("\nSummary of Selected Features (Importance > 0):")  # Kept: Final result
for size, features in final_feature_lists.items():
    print(f"\n--- Size {size} ({len(features)} features): ---")  # Kept: Final result
    print(features)  # Kept: Final result
