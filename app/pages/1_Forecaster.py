import streamlit as st
import pandas as pd
import requests
import numpy as np
from datetime import date, timedelta

from utils import setup_sidebar, generate_features, API_URL

# --- PAGE CONFIG ---
st.set_page_config(page_title="Forecaster | Favorita", layout="wide", page_icon="🔮")

# --- SHARED SIDEBAR ---
ctx = setup_sidebar()
store_info = ctx["store_info"]
selected_store = ctx["selected_store"]
selected_family = ctx["selected_family"]

# --- FORECASTER-SPECIFIC SIDEBAR ---
st.sidebar.markdown("---")
st.sidebar.subheader("🔮 Macro What-If Scenarios")

date_tuple = st.sidebar.date_input(
    "Select Date Range",
    value=(date(2017, 8, 16), date(2017, 8, 22)),
    help="Select a single date or a range of dates to forecast.",
)

on_promotion = st.sidebar.number_input(
    "🏷️ Items on Promotion (Planned)",
    min_value=0, max_value=500, value=15, step=5,
    help="How many items from this family will be on promotion? We will compare this against a baseline of 0.",
)

simulated_oil = st.sidebar.slider(
    "🛢️ Simulated Daily Oil Price ($)",
    min_value=20.0, max_value=120.0, value=46.8, step=1.0,
    help="Ecuador is oil-dependent. Simulate economic shocks by raising or lowering the price of oil.",
)

simulated_holiday = st.sidebar.selectbox(
    "🎉 Simulate Event/Holiday",
    options=["None", "National Holiday", "Local Holiday (Store City)"],
    help="Observe how different holiday types impact predictions.",
)

generate_btn = st.sidebar.button("🚀 Generate Forecast", type="primary", use_container_width=True)

# --- MAIN AREA ---
st.title("🔮 What-If Forecaster")
st.markdown(
    f"Simulating scenarios for **Store #{selected_store}** "
    f"({store_info['city']}) — **{selected_family}**"
)
st.divider()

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

    with st.spinner(f"Running macro scenario analysis for {len(dates_to_forecast)} day(s)..."):
        # Build 2-part payload: Promo Scenario, then Baseline Scenario (0 promo)
        promo_features = [
            generate_features(d, store_info, selected_family, on_promotion, simulated_oil, simulated_holiday)
            for d in dates_to_forecast
        ]
        baseline_features = [
            generate_features(d, store_info, selected_family, 0, simulated_oil, simulated_holiday)
            for d in dates_to_forecast
        ]

        # Combine into one DataFrame for a single API call
        all_features = promo_features + baseline_features
        df_payload = pd.DataFrame(all_features)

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
                    "Baseline (0 items)": base_preds,
                }).set_index("Date")

                # Aggregate metrics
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
                st.caption(
                    f"**Context:** Forecast generated for Store #{selected_store} "
                    f"({store_info['city']}, {store_info['state']} — "
                    f"Cluster {store_info['cluster']} — Type {store_info['type']})"
                )

            else:
                st.error(f"AWS API Error Code {response.status_code}: {response.text}")

        except Exception as e:
            st.error(f"Failed to connect to EC2 Endpoint: {e}")

else:
    # Placeholder when no forecast has been generated yet
    st.info(
        "👈 Configure your **what-if** scenario in the sidebar and click "
        "**Generate Forecast** to see the results here."
    )
