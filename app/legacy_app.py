import streamlit as st
import pandas as pd
import requests
import numpy as np
from datetime import date, timedelta
import calendar
import os

# --- CONFIGURATION ---
# MLflow model-serving endpoint (was hosted on AWS EC2 during the project).
API_URL = os.getenv("MODEL_API_URL", "http://localhost:8080/invocations")

st.set_page_config(page_title="Favorita Sales Forecast", layout="wide", page_icon="📈")

@st.cache_data
def load_stores():
    try:
        return pd.read_csv("stores.csv")
    except FileNotFoundError:
        st.error("Please place 'stores.csv' in the same folder as this app!")
        return pd.DataFrame()

stores_df = load_stores()

# --- HEADER ---
st.title("📈 Favorita Executive Business Dashboard")
st.markdown("Forecast unit sales, analyze trends over time, and measure the ROI of your promotion strategies.")
st.divider()

# --- SIDEBAR UI ---
st.sidebar.header("🎯 Forecast Parameters")

# Date range input
date_tuple = st.sidebar.date_input(
    "Select Date Range", 
    value=(date(2017, 8, 16), date(2017, 8, 22)),
    help="Select a single date or a range of dates to forecast."
)

st.sidebar.markdown("---")
selected_store = st.sidebar.selectbox("🏪 Select Store Number", options=sorted(stores_df["store_nbr"].unique()))

family_list = ["GROCERY I", "BEVERAGES", "PRODUCE", "CLEANING", "DAIRY", "BREAD/BAKERY", "POULTRY", "MEATS", "PERSONAL CARE", "DELI", "AUTOMOTIVE", "BABY CARE", "BEAUTY", "BOOKS"]
selected_family = st.sidebar.selectbox("📦 Product Family", options=family_list)

st.sidebar.markdown("---")
st.sidebar.subheader("🔮 Macro What-If Scenarios")
on_promotion = st.sidebar.number_input(
    "🏷️ Items on Promotion (Planned)", 
    min_value=0, max_value=500, value=15, step=5,
    help="How many items from this family will be on promotion? We will compare this against a baseline of 0."
)

simulated_oil = st.sidebar.slider(
    "🛢️ Simulated Daily Oil Price ($)",
    min_value=20.0, max_value=120.0, value=46.8, step=1.0,
    help="Ecuador is oil-dependent. Simulate economic shocks by raising or lowering the price of oil."
)

simulated_holiday = st.sidebar.selectbox(
    "🎉 Simulate Event/Holiday",
    options=["None", "National Holiday", "Local Holiday (Store City)"],
    help="Observe how different holiday types impact predictions."
)

generate_btn = st.sidebar.button("🚀 Generate Forecast", type="primary", use_container_width=True)

# Helper function to generate features for a specific date and promo level
def generate_features(target_date, store_info, family, promo_val, oil_val, hol_val):
    year = target_date.year
    month = target_date.month
    day = target_date.day
    day_of_week = target_date.weekday() # Monday=0, Sunday=6
    quarter = (month - 1) // 3 + 1
    
    is_weekend = True if day_of_week >= 5 else False
    days_in_month = calendar.monthrange(year, month)[1]
    is_public_payday = (day == 15) or (day == days_in_month)
    
    # Map simulated holiday
    h_type_nat = "Holiday" if hol_val == "National Holiday" else "Unknown"
    is_nat = (hol_val == "National Holiday")
    is_loc = (hol_val == "Local Holiday (Store City)")
    
    hol_type = "Holiday" if hol_val != "None" else "Unknown"
    hol_locale = "National" if is_nat else ("Local" if is_loc else "Unknown")
    
    return {
        # Categoricals
        "store_nbr": int(store_info["store_nbr"]),
        "family": family,
        "month": int(month),
        "day": int(day),
        "day_of_week": int(day_of_week),
        "quarter": int(quarter),
        "store_city": store_info["city"],
        "store_state": store_info["state"],
        "store_type": store_info["type"],
        "store_cluster": int(store_info["cluster"]),
        "h_type_nat": h_type_nat,
        "holiday_type_rev": "Unknown",
        "holiday_locale_rev": "Unknown",
        "holiday_type": hol_type,
        "holiday_locale": hol_locale,
        
        # Booleans
        "is_weekend": is_weekend,
        "is_public_payday": is_public_payday,
        "is_national_holiday": is_nat,
        "is_regional_holiday": False,
        "is_local_holiday": is_loc,
        
        # Numericals
        "onpromotion": float(promo_val),
        "year": float(year),
        "month_sin": float(np.sin(2 * np.pi * month / 12)),
        "month_cos": float(np.cos(2 * np.pi * month / 12)),
        "day_sin": float(np.sin(2 * np.pi * day / 31)),
        "day_cos": float(np.cos(2 * np.pi * day / 31)),
        "dow_sin": float(np.sin(2 * np.pi * day_of_week / 7)),
        "dow_cos": float(np.cos(2 * np.pi * day_of_week / 7)),
        "quarter_sin": float(np.sin(2 * np.pi * quarter / 4)),
        "quarter_cos": float(np.cos(2 * np.pi * quarter / 4)),
        "daily_oil_price": float(oil_val)
    }

if generate_btn:
    # Handle single date vs range
    if isinstance(date_tuple, tuple):
        if len(date_tuple) == 2:
            start_date, end_date = date_tuple
        elif len(date_tuple) == 1:
            start_date = end_date = date_tuple[0]
        else:
            st.warning("Please select a date or date range.")
            st.stop()
    else:
        start_date = end_date = date_tuple

    # Generate dates list
    delta = end_date - start_date
    dates_to_forecast = [start_date + timedelta(days=i) for i in range(delta.days + 1)]
    
    if len(dates_to_forecast) > 31:
        st.warning("Please limit your forecast to a maximum of 31 days to ensure fast API response times.")
        st.stop()
        
    store_info = stores_df[stores_df['store_nbr'] == selected_store].iloc[0]
    
    with st.spinner(f"Running macro scenario analysis for {len(dates_to_forecast)} day(s)..."):
        # Build 2-part payload: Promo Scenario, then Baseline Scenario (0 promo)
        promo_features = [generate_features(d, store_info, selected_family, on_promotion, simulated_oil, simulated_holiday) for d in dates_to_forecast]
        baseline_features = [generate_features(d, store_info, selected_family, 0, simulated_oil, simulated_holiday) for d in dates_to_forecast]
        
        # Combine into one DataFrame for a single API call
        all_features = promo_features + baseline_features
        df_payload = pd.DataFrame(all_features)
        
        payload = {
            "dataframe_split": {
                "columns": list(df_payload.columns),
                "data": df_payload.values.tolist()
            }
        }
        
        try:
            # Send to API
            response = requests.post(API_URL, json=payload, headers={"Content-Type": "application/json"})
            
            if response.status_code == 200:
                predictions_log = response.json()["predictions"]
                
                # Split predictions back into Promo vs Baseline
                half = len(dates_to_forecast)
                promo_preds_log = predictions_log[:half]
                base_preds_log = predictions_log[half:]
                
                # Convert back from log_sales (expm1)
                promo_preds = np.expm1(promo_preds_log)
                base_preds = np.expm1(base_preds_log)
                
                # Setup Results DataFrame for charting
                results_df = pd.DataFrame({
                    "Date": dates_to_forecast,
                    f"With Promotion ({on_promotion} items)": promo_preds,
                    "Baseline (0 items)": base_preds
                }).set_index("Date")
                
                # Calculate aggregate metrics
                total_promo_sales = np.sum(promo_preds)
                total_base_sales = np.sum(base_preds)
                uplift = total_promo_sales - total_base_sales
                uplift_pct = (uplift / total_base_sales * 100) if total_base_sales > 0 else 0
                
                # --- DISPLAY METRICS ---
                st.subheader("💡 Promotion ROI & Scenario Analysis")
                m1, m2, m3 = st.columns(3)
                m1.metric("Predicted Sales (With Promo)", f"{total_promo_sales:,.0f} Units")
                m2.metric("Baseline Sales (No Promo)", f"{total_base_sales:,.0f} Units")
                m3.metric("Promotion Uplift", f"+{uplift:,.0f} Units", f"{uplift_pct:+.1f}%")
                
                st.divider()
                
                # --- DISPLAY CHART ---
                st.subheader(f"📈 Sales Forecast Trend ({selected_family})")
                
                if len(dates_to_forecast) == 1:
                    st.bar_chart(results_df)
                else:
                    st.line_chart(results_df)
                
                # Display Store Context
                st.caption(f"**Context:** Forecast generated for Store #{selected_store} ({store_info['city']}, {store_info['state']} - Cluster {store_info['cluster']} - Type {store_info['type']})")
                
            else:
                st.error(f"AWS API Error Code {response.status_code}: {response.text}")
                
        except Exception as e:
            st.error(f"Failed to connect to EC2 Endpoint: {e}")