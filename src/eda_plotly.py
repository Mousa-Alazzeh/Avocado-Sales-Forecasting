import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dash
from dash import dcc, html, Input, Output
import warnings
import os

# --- 0. Setup ---
warnings.simplefilter(action="ignore", category=FutureWarning)
pd.options.mode.chained_assignment = None

# --- Define Paths ---
# Assumes 'src' folder is inside the main project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
CLEANED_DATA_PATH = os.path.join(DATA_DIR, "cleaned_data.csv")

# --- 1. Load Data Globally (Simplified - Assumes file exists) ---
print("Dashboard starting... Loading data...")
df = pd.read_csv(CLEANED_DATA_PATH)
df["date"] = pd.to_datetime(df["date"])
# Convert columns used in filters/plots to string/category early
for col in ["product_category01", "company_region", "product_category02"]:
    # Use .astype(str) as category might cause issues with JSON serialization if not handled carefully
    df[col] = df[col].astype(str)
print("Data loaded successfully.")


# --- 2. Initialize Dash App ---
app = dash.Dash(__name__, suppress_callback_exceptions=True)
app.title = "Advanced Avocado Dashboard"

# --- 3. App Layout (Remains the same as previous version) ---
app.layout = html.Div(
    style={"backgroundColor": "#f0f0f0", "padding": "20px", "fontFamily": "Arial"},
    children=[
        html.H1(
            "Advanced Interactive Avocado Dashboard 🥑",
            style={"textAlign": "center", "color": "#333"},
        ),
        html.Hr(),
        # --- Filter Controls ---
        html.Div(
            className="filters-row",
            style={
                "display": "flex",
                "gap": "20px",
                "padding": "10px",
                "backgroundColor": "white",
                "borderRadius": "5px",
                "alignItems": "flex-end",
            },
            children=[
                html.Div(
                    [
                        html.Label("Date Range:"),
                        dcc.DatePickerRange(
                            id="filter-date-range",
                            min_date_allowed=df["date"].min(),
                            max_date_allowed=df["date"].max(),
                            start_date=df["date"].min(),
                            end_date=df["date"].max(),
                            display_format="YYYY-MM-DD",
                        ),
                    ],
                    style={"width": "30%"},
                ),
                html.Div(
                    [
                        html.Label("Region:"),
                        dcc.Dropdown(
                            id="filter-region",
                            options=[
                                {"label": r, "value": r}
                                for r in sorted(df["company_region"].unique())
                            ],
                            value=list(df["company_region"].unique()),
                            multi=True,
                        ),
                    ],
                    style={"flex": 1},
                ),
                html.Div(
                    [
                        html.Label("Type (ORG/CNV):"),
                        dcc.Dropdown(
                            id="filter-type",
                            options=[
                                {"label": t, "value": t}
                                for t in sorted(df["product_category02"].unique())
                            ],
                            value=list(df["product_category02"].unique()),
                            multi=True,
                        ),
                    ],
                    style={"flex": 1},
                ),
                html.Div(
                    [
                        html.Label("Size:"),
                        dcc.Dropdown(
                            id="filter-size",
                            options=[
                                {"label": f"Size {s}", "value": s}
                                for s in sorted(df["product_category01"].unique())
                            ],
                            value=list(df["product_category01"].unique()),
                            multi=True,
                        ),
                    ],
                    style={"flex": 1},
                ),
                html.Button(
                    "Reset Filters",
                    id="reset-button",
                    n_clicks=0,
                    style={"height": "36px"},
                ),
            ],
        ),
        html.Hr(),
        # --- KPIs ---
        dcc.Loading(
            id="loading-kpis",
            type="circle",
            children=html.Div(
                className="kpi-row",
                style={
                    "display": "flex",
                    "justifyContent": "space-around",
                    "gap": "10px",
                },
                children=[
                    html.Div(
                        id="kpi-total-sales",
                        style={
                            "backgroundColor": "white",
                            "padding": "20px",
                            "borderRadius": "5px",
                            "width": "30%",
                            "textAlign": "center",
                        },
                    ),
                    html.Div(
                        id="kpi-total-quantity",
                        style={
                            "backgroundColor": "white",
                            "padding": "20px",
                            "borderRadius": "5px",
                            "width": "30%",
                            "textAlign": "center",
                        },
                    ),
                    html.Div(
                        id="kpi-avg-price",
                        style={
                            "backgroundColor": "white",
                            "padding": "20px",
                            "borderRadius": "5px",
                            "width": "30%",
                            "textAlign": "center",
                        },
                    ),
                ],
            ),
        ),
        html.Hr(),
        # --- Charts ---
        html.Div(
            className="row",
            style={"display": "flex"},
            children=[
                dcc.Loading(dcc.Graph(id="plot1-trends"), style={"width": "60%"}),
                dcc.Loading(dcc.Graph(id="plot2-violin"), style={"width": "40%"}),
            ],
        ),
        html.Hr(),
        html.Div(
            className="row",
            style={"display": "flex"},
            children=[
                dcc.Loading(dcc.Graph(id="plot3-treemap"), style={"width": "50%"}),
                dcc.Loading(dcc.Graph(id="plot4-elasticity"), style={"width": "50%"}),
            ],
        ),
        html.Hr(),
        html.Div(
            className="row",
            style={"display": "flex"},
            children=[
                dcc.Loading(dcc.Graph(id="plot5-heatmap"), style={"width": "50%"}),
                html.Div(
                    style={"width": "50%"},
                    children=[
                        dcc.Loading(dcc.Graph(id="plot6-top-customers")),
                        html.Div(
                            id="customer-drilldown-info",
                            style={
                                "padding": "15px",
                                "backgroundColor": "white",
                                "borderRadius": "5px",
                                "marginTop": "10px",
                            },
                        ),
                    ],
                ),
            ],
        ),
        html.Hr(),
        html.Div(
            className="row", children=[dcc.Loading(dcc.Graph(id="plot7-mom-growth"))]
        ),
        # --- Data Store ---
        dcc.Store(id="filtered-data-store"),
    ],
)

# --- 4. Callbacks (Remain the same as previous version) ---


# Callback 1: Filter and Store Data
@app.callback(
    Output("filtered-data-store", "data"),
    [
        Input("filter-date-range", "start_date"),
        Input("filter-date-range", "end_date"),
        Input("filter-region", "value"),
        Input("filter-type", "value"),
        Input("filter-size", "value"),
    ],
)
def filter_data(start_date, end_date, selected_regions, selected_types, selected_sizes):
    # Ensure selected values are lists even if empty
    selected_regions = selected_regions if selected_regions else []
    selected_types = selected_types if selected_types else []
    selected_sizes = selected_sizes if selected_sizes else []

    dff = df[
        (df["date"] >= start_date)
        & (df["date"] <= end_date)
        & (df["company_region"].isin(selected_regions))
        & (df["product_category02"].isin(selected_types))
        & (df["product_category01"].isin(selected_sizes))
    ]
    # Calculate daily sales before storing
    dff["daily_sales"] = dff["quantity"] * dff["price_per_case"] / 11.3
    return dff.to_json(date_format="iso", orient="split")


# Callback 2: Update Visuals from Stored Data
@app.callback(
    [
        Output("kpi-total-sales", "children"),
        Output("kpi-total-quantity", "children"),
        Output("kpi-avg-price", "children"),
        Output("plot1-trends", "figure"),
        Output("plot2-violin", "figure"),
        Output("plot3-treemap", "figure"),
        Output("plot4-elasticity", "figure"),
        Output("plot5-heatmap", "figure"),
        Output("plot6-top-customers", "figure"),
        Output("plot7-mom-growth", "figure"),
    ],
    Input("filtered-data-store", "data"),
)
def update_visuals(json_data):
    empty_fig = go.Figure().update_layout(
        title="No data for selected filters", xaxis_visible=False, yaxis_visible=False
    )
    kpi_na = [
        html.H4("N/A", style={"margin": "0"}),
        html.H3("N/A", style={"margin": "5px 0 0 0"}),
    ]  # Added styling

    if not json_data:
        return (
            kpi_na,
            kpi_na,
            kpi_na,
            empty_fig,
            empty_fig,
            empty_fig,
            empty_fig,
            empty_fig,
            empty_fig,
            empty_fig,
        )

    dff_daily = pd.read_json(json_data, orient="split")
    # Ensure 'date' is datetime after reading from JSON
    if "date" in dff_daily.columns:
        dff_daily["date"] = pd.to_datetime(dff_daily["date"])
    else:
        # Handle case where date column might be missing after JSON conversion if empty
        return (
            kpi_na,
            kpi_na,
            kpi_na,
            empty_fig,
            empty_fig,
            empty_fig,
            empty_fig,
            empty_fig,
            empty_fig,
            empty_fig,
        )

    if dff_daily.empty:  # Check if DataFrame is empty after loading
        return (
            kpi_na,
            kpi_na,
            kpi_na,
            empty_fig,
            empty_fig,
            empty_fig,
            empty_fig,
            empty_fig,
            empty_fig,
            empty_fig,
        )

    # --- Calculate KPIs ---
    # Use pre-calculated daily_sales if available, otherwise calculate
    total_sales_value = (
        dff_daily["daily_sales"].sum()
        if "daily_sales" in dff_daily.columns
        else (dff_daily["quantity"] * dff_daily["price_per_case"] / 11.3).sum()
    )
    total_quantity_value = dff_daily["quantity"].sum()
    avg_price_value = dff_daily["price_per_case"].mean() if not dff_daily.empty else 0

    kpi_sales_div = [
        html.H4("💰 Total Sales", style={"margin": "0"}),
        html.H3(f"${total_sales_value:,.0f}", style={"margin": "5px 0 0 0"}),
    ]
    kpi_qty_div = [
        html.H4("📦 Total Quantity", style={"margin": "0"}),
        html.H3(f"{total_quantity_value:,.0f} kg", style={"margin": "5px 0 0 0"}),
    ]
    kpi_price_div = [
        html.H4("🏷️ Average Price", style={"margin": "0"}),
        html.H3(f"${avg_price_value:,.2f}", style={"margin": "5px 0 0 0"}),
    ]

    # --- Generate Plots ---
    # Aggregate weekly data within the callback if needed
    dff_weekly = pd.DataFrame()
    dff_weekly_total = pd.DataFrame()
    if not dff_daily.empty:
        # Aggregate weekly - handle potential empty groups
        try:
            dff_weekly = (
                dff_daily.set_index("date")
                .groupby("product_category01")
                .resample("W")
                .agg(
                    avg_price_per_case=("price_per_case", "mean"),
                    total_quantity=("quantity", "sum"),
                )
                .reset_index()
            )
        except KeyError:  # If grouping column doesn't exist after filtering
            dff_weekly = pd.DataFrame(
                columns=[
                    "date",
                    "product_category01",
                    "avg_price_per_case",
                    "total_quantity",
                ]
            )

        try:
            dff_weekly_total = (
                dff_daily.set_index("date")
                .resample("W")
                .agg(
                    avg_price_per_case=("price_per_case", "mean"),
                    total_quantity=("quantity", "sum"),
                )
                .reset_index()
            )
        except Exception:  # Catch broader exception for resampling issues
            dff_weekly_total = pd.DataFrame(
                columns=["date", "avg_price_per_case", "total_quantity"]
            )

    # Plot 1
    fig1 = make_subplots(specs=[[{"secondary_y": True}]])
    if not dff_weekly_total.empty:
        fig1.add_trace(
            go.Scatter(
                x=dff_weekly_total["date"],
                y=dff_weekly_total["total_quantity"],
                name="Quantity",
            ),
            secondary_y=False,
        )
        fig1.add_trace(
            go.Scatter(
                x=dff_weekly_total["date"],
                y=dff_weekly_total["avg_price_per_case"],
                name="Price",
            ),
            secondary_y=True,
        )
    fig1.update_layout(
        title_text="<b>Plot 1: Overall Sales Trend</b>",
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
    )
    fig1.update_yaxes(title_text="Total Quantity (kg)", secondary_y=False)
    fig1.update_yaxes(title_text="Average Price ($/case)", secondary_y=True)

    # Plot 2
    fig2 = px.violin(
        dff_daily,
        x="product_category02",
        y="price_per_case",
        color="product_category02",
        box=True,
        title="<b>Plot 2: Price Distribution</b>",
        points=False,
    )
    fig2.update_layout(margin=dict(l=20, r=20, t=40, b=20), xaxis_title="Product Type")

    # Plot 3
    if not dff_daily.empty:
        # Ensure values are numeric for treemap
        dff_daily["quantity"] = pd.to_numeric(
            dff_daily["quantity"], errors="coerce"
        )
        # Drop rows where quantity became NaN after coercion
        dff_treemap = dff_daily.dropna(subset=["quantity"])
        if not dff_treemap.empty:
            fig3 = px.treemap(
                dff_treemap,
                path=[px.Constant("All"), "company_region", "product_category01"],
                values="quantity",
                color="company_region",
                title="<b>Plot 3: Sales Volume by Region & Size</b>",
            )
        else:
            fig3 = empty_fig  # Handle case where all quantities were non-numeric
    else:
        fig3 = empty_fig
    fig3.update_layout(margin=dict(l=20, r=20, t=40, b=20))

    # Plot 4
    fig4 = px.scatter(
        dff_weekly,
        x="avg_price_per_case",
        y="total_quantity",
        color="product_category01",
        trendline="ols",
        title="<b>Plot 4: Price Elasticity</b>",
        labels={
            "avg_price_per_case": "Avg Weekly Price",
            "total_quantity": "Total Weekly Qty",
        },
    )
    fig4.update_layout(margin=dict(l=20, r=20, t=40, b=20))

    # Plot 5
    fig5 = empty_fig
    if not dff_daily.empty and all(
        col in dff_daily.columns for col in ["date", "quantity"]
    ):
        dff_daily["month_name"] = dff_daily["date"].dt.month_name()
        dff_daily["year_str"] = dff_daily["date"].dt.year.astype(str)
        try:
            # Ensure quantity is numeric before pivoting
            dff_daily["quantity"] = pd.to_numeric(
                dff_daily["quantity"], errors="coerce"
            )
            pivot_df = dff_daily.dropna(
                subset=["quantity"]
            )  # Drop if conversion failed

            if not pivot_df.empty:
                pivot = pd.pivot_table(
                    pivot_df,
                    values="quantity",
                    index="month_name",
                    columns="year_str",
                    aggfunc="sum",
                )
                months = [
                    "January",
                    "February",
                    "March",
                    "April",
                    "May",
                    "June",
                    "July",
                    "August",
                    "September",
                    "October",
                    "November",
                    "December",
                ]
                pivot = pivot.reindex(months).fillna(0)
                if not pivot.empty:
                    fig5 = px.imshow(
                        pivot,
                        text_auto=".2s",
                        aspect="auto",
                        color_continuous_scale="RdYlGn",
                        title="<b>Plot 5: Sales Seasonality Heatmap</b>",
                    )

        except Exception as e:
            print(f"Error creating heatmap pivot: {e}")
    fig5.update_layout(
        margin=dict(l=20, r=20, t=40, b=20), xaxis_title="Year", yaxis_title="Month"
    )

    # Plot 6
    fig6 = empty_fig
    if not dff_daily.empty and "customer_id" in dff_daily.columns:
        top_10 = (
            dff_daily.groupby("customer_id")["quantity"]
            .sum()
            .nlargest(10)
            .reset_index()
        )
        if not top_10.empty:
            # Ensure quantity is numeric for sorting/plotting
            top_10["quantity"] = pd.to_numeric(
                top_10["quantity"], errors="coerce"
            )
            top_10 = top_10.dropna(subset=["quantity"])
            if not top_10.empty:
                fig6 = px.bar(
                    top_10.sort_values("quantity"),
                    x="quantity",
                    y="customer_id",
                    orientation="h",
                    title="<b>Plot 6: Top 10 Customers (Click a bar!)</b>",
                )
    fig6.update_layout(
        margin=dict(l=20, r=20, t=40, b=20),
        yaxis_title="Customer ID",
        xaxis_title="Total Quantity (kg)",
    )

    # Plot 7
    fig7 = empty_fig
    if (
        not dff_daily.empty and "daily_sales" in dff_daily.columns
    ):  # Use pre-calculated daily sales
        try:
            # Aggregate pre-calculated daily sales to monthly sales
            df_monthly = (
                dff_daily.set_index("date")
                .resample("M")[["daily_sales"]]
                .sum()
                .reset_index()
            )
            # Rename for clarity
            df_monthly.rename(columns={"daily_sales": "total_sales"}, inplace=True)

            if len(df_monthly) > 1:
                df_monthly["mom_growth"] = df_monthly["total_sales"].pct_change() * 100
            else:
                df_monthly["mom_growth"] = 0

            if not df_monthly.empty:
                fig7 = make_subplots(specs=[[{"secondary_y": True}]])
                fig7.add_trace(
                    go.Bar(
                        x=df_monthly["date"],
                        y=df_monthly["total_sales"],
                        name="Monthly Sales",
                    ),
                    secondary_y=False,
                )
                fig7.add_trace(
                    go.Scatter(
                        x=df_monthly["date"],
                        y=df_monthly["mom_growth"],
                        name="MoM Growth %",
                        mode="lines+markers",
                    ),
                    secondary_y=True,
                )
        except Exception as e:
            print(f"Error creating MoM plot: {e}")

    fig7.update_layout(
        title_text="<b>Plot 7: Month-over-Month Performance</b>",
        margin=dict(l=20, r=20, t=40, b=20),
    )
    fig7.update_yaxes(title_text="Total Sales ($)", secondary_y=False)
    fig7.update_yaxes(title_text="Growth (%)", secondary_y=True)

    return (
        kpi_sales_div,
        kpi_qty_div,
        kpi_price_div,
        fig1,
        fig2,
        fig3,
        fig4,
        fig5,
        fig6,
        fig7,
    )


# Callback 3: Customer Drilldown
@app.callback(
    Output("customer-drilldown-info", "children"),
    Input("plot6-top-customers", "clickData"),
    Input("filtered-data-store", "data"),
)
def display_customer_details(clickData, json_data):
    ctx = dash.callback_context
    # Use ctx.triggered_id to check if the trigger was the plot click
    if (
        not ctx.triggered_id == "plot6-top-customers.clickData"
        or not clickData
        or not json_data
    ):
        return html.P("Click a customer bar in 'Top 10 Customers' to see details.")

    dff = pd.read_json(json_data, orient="split")
    if "date" in dff.columns:
        dff["date"] = pd.to_datetime(dff["date"])

    # Safely get customer_id
    try:
        customer_id = clickData["points"][0]["y"]
    except (KeyError, IndexError):
        return html.P("Could not identify clicked customer.")

    customer_df = dff[dff["customer_id"] == customer_id]
    if customer_df.empty:
        return html.P(
            f"No details found for customer {customer_id} in the filtered data."
        )

    # Use pre-calculated daily_sales if available
    total_spent = (
        customer_df["daily_sales"].sum()
        if "daily_sales" in customer_df.columns
        else (customer_df["quantity"] * customer_df["price_per_case"] / 11.3).sum()
    )
    avg_price = customer_df["price_per_case"].mean()
    total_qty = customer_df["quantity"].sum()
    first_order_date = (
        customer_df["date"].min().strftime("%Y-%m-%d")
        if "date" in customer_df.columns and not customer_df.empty
        else "N/A"
    )
    last_order_date = (
        customer_df["date"].max().strftime("%Y-%m-%d")
        if "date" in customer_df.columns and not customer_df.empty
        else "N/A"
    )

    return html.Div(
        [
            html.H4(f"🔍 Details for Customer: {customer_id}"),
            html.P(f"Total Quantity Bought: {total_qty:,.0f} kg"),
            html.P(f"Total Spent: ${total_spent:,.0f}"),
            html.P(f"Average Price Paid: ${avg_price:,.2f} per case"),
            html.P(f"First Order (filtered): {first_order_date}"),
            html.P(f"Last Order (filtered): {last_order_date}"),
        ]
    )


# Callback 4: Reset Filters
@app.callback(
    [
        Output("filter-date-range", "start_date"),
        Output("filter-date-range", "end_date"),
        Output("filter-region", "value"),
        Output("filter-type", "value"),
        Output("filter-size", "value"),
    ],
    Input("reset-button", "n_clicks"),
    prevent_initial_call=True,  # Prevent reset on initial load
)
def reset_filters(n_clicks):
    # Reset filters to original full range
    return (
        df["date"].min(),
        df["date"].max(),
        list(df["company_region"].unique()),
        list(df["product_category02"].unique()),
        list(df["product_category01"].unique()),
    )


# --- 5. Run Server ---
if __name__ == "__main__":
    print("Dash app running. Open http://127.0.0.1:8050/ in your browser.")
    app.run(debug=True, port=8050)
