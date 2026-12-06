import streamlit as st
import pandas as pd
import numpy as np
import requests
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error

from utils import setup_sidebar, API_URL, PROCESSED_DATA_DIR

# --- PAGE CONFIG ---
st.set_page_config(page_title="Validation | Favorita", layout="wide", page_icon="📉")

# --- SHARED SIDEBAR ---
ctx = setup_sidebar()
store_info = ctx["store_info"]
selected_store = ctx["selected_store"]
selected_family = ctx["selected_family"]

# --- DATA LOADING ---
@st.cache_data
def load_validation_data():
    """Load the validation features and targets from pickle files."""
    try:
        X_val = pd.read_pickle(PROCESSED_DATA_DIR / "X_val.pkl")
        y_val = pd.read_pickle(PROCESSED_DATA_DIR / "y_val.pkl")
        return X_val, y_val
    except FileNotFoundError:
        st.error(
            f"Validation data not found in '{PROCESSED_DATA_DIR}'. These files are not "
            "committed to the repo. To regenerate them, run "
            "notebooks/01_data_preprocessing.ipynb (it writes X_val.pkl and y_val.pkl "
            "to the S3 'processed' folder), then copy both files into app/processed_data/ "
            "or set PROCESSED_DATA_DIR."
        )
        return None, None

X_val, y_val = load_validation_data()

# --- MAIN AREA ---
st.title("📉 Model Validation: Predicted vs Actual")
st.markdown(
    f"Comparing historical model performance for **Store #{selected_store}** "
    f"({store_info['city']}) — **{selected_family}**"
)
st.divider()

if X_val is not None and y_val is not None:
    # Filter data for the selected store and family
    mask = (X_val["store_nbr"] == selected_store) & (X_val["family"] == selected_family)
    X_filtered = X_val[mask].copy()
    y_filtered = y_val[mask].copy()

    if X_filtered.empty:
        st.warning(f"No validation data found for Store #{selected_store} and Family '{selected_family}'.")
    else:
        # Date range selection for validation
        min_date = X_filtered["date"].min().date()
        max_date = X_filtered["date"].max().date()

        st.sidebar.markdown("---")
        st.sidebar.subheader("📅 Validation Period")
        val_date_tuple = st.sidebar.date_input(
            "Select Comparison Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
            help="Choose the range of historical data to validate against."
        )

        # Apply date filter
        if isinstance(val_date_tuple, tuple) and len(val_date_tuple) == 2:
            start_v, end_v = val_date_tuple
            date_mask = (X_filtered["date"].dt.date >= start_v) & (X_filtered["date"].dt.date <= end_v)
            X_filtered = X_filtered[date_mask]
            y_filtered = y_filtered.loc[X_filtered.index]

        # Sort by date for proper time-series plotting
        X_filtered = X_filtered.sort_values("date")
        y_filtered = y_filtered.loc[X_filtered.index]

        st.info(f"Showing comparison for **{len(X_filtered)} days** ({X_filtered['date'].min().date()} to {X_filtered['date'].max().date()}).")

        if st.button("🔄 Run Comparison", type="primary"):
            with st.spinner("Generating historical predictions via API..."):
                # Define columns expected by the API
                expected_cols = [
                    "store_nbr", "family", "month", "day", "day_of_week", "quarter",
                    "store_city", "store_state", "store_type", "store_cluster",
                    "h_type_nat", "holiday_type_rev", "holiday_locale_rev",
                    "holiday_type", "holiday_locale", "is_weekend",
                    "is_public_payday", "is_national_holiday", "is_regional_holiday",
                    "is_local_holiday", "onpromotion", "year", "month_sin",
                    "month_cos", "day_sin", "day_cos", "dow_sin", "dow_cos",
                    "quarter_sin", "quarter_cos", "daily_oil_price"
                ]

                # Prepare payload
                df_payload = X_filtered[expected_cols].copy()
                
                # --- FIX: HANDLE NaN VALUES (JSON COMPLIANCE) ---
                # Categorical and numerical columns need different NaN handling to avoid TypeErrors
                num_cols = df_payload.select_dtypes(include=[np.number]).columns
                cat_cols = df_payload.select_dtypes(include=['category']).columns

                # Fill numerical NaNs with 0
                df_payload[num_cols] = df_payload[num_cols].fillna(0)

                # Convert categoricals to string and handle 'nan' strings
                for col in cat_cols:
                    df_payload[col] = df_payload[col].astype(str).replace('nan', 'Unknown')
                
                payload = {
                    "dataframe_split": {
                        "columns": list(df_payload.columns),
                        "data": df_payload.values.tolist(),
                    }
                }

                try:
                    response = requests.post(
                        API_URL, json=payload, headers={"Content-Type": "application/json"}
                    )

                    if response.status_code == 200:
                        preds_log = response.json()["predictions"]
                        preds = np.expm1(preds_log)
                        
                        # Actuals (reverse the log1p transformation from y_val)
                        actuals = np.expm1(y_filtered["log_sales"].values)
                        
                        dates = X_filtered["date"].values

                        # Create results dataframe
                        comparison_df = pd.DataFrame({
                            "Date": dates,
                            "Actual Sales": actuals,
                            "Predicted Sales": preds
                        }).set_index("Date")

                        # --- METRICS ---
                        col1, col2, col3 = st.columns(3)
                        
                        mae = mean_absolute_error(actuals, preds)
                        rmse = np.sqrt(mean_squared_error(actuals, preds))
                        # RMSLE (Root Mean Squared Logarithmic Error)
                        rmsle = np.sqrt(mean_squared_error(np.log1p(actuals), np.log1p(preds)))

                        col1.metric("Mean Absolute Error (MAE)", f"{mae:.2f}")
                        col2.metric("RMSE", f"{rmse:.2f}")
                        col3.metric("RMSLE", f"{rmsle:.4f}")

                        st.divider()

                        # --- PLOT ---
                        st.subheader(f"📈 Prediction vs Actual Trend")
                        st.line_chart(comparison_df)
                        
                        # --- SCATTER PLOT ---
                        st.subheader("🎯 Prediction Accuracy (Scatter)")
                        fig, ax = plt.subplots(figsize=(10, 5))
                        ax.scatter(actuals, preds, alpha=0.5, color="#0072B2")
                        # Perfect prediction line
                        max_val = max(actuals.max(), preds.max())
                        ax.plot([0, max_val], [0, max_val], 'r--', label="Perfect Prediction")
                        ax.set_xlabel("Actual Sales")
                        ax.set_ylabel("Predicted Sales")
                        ax.set_title(f"Actual vs Predicted Sales - {selected_family}")
                        ax.legend()
                        st.pyplot(fig)

                    else:
                        st.error(f"API Error: {response.status_code} - {response.text}")
                
                except Exception as e:
                    st.error(f"Comparison failed: {e}")

else:
    st.warning("Please run the preprocessing notebook to generate the pickle files first!")
