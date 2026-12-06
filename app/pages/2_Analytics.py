import streamlit as st
import numpy as np

from utils import setup_sidebar

# --- PAGE CONFIG ---
st.set_page_config(page_title="Analytics | Favorita", layout="wide", page_icon="📊")

# --- SHARED SIDEBAR ---
ctx = setup_sidebar()
store_info = ctx["store_info"]
selected_store = ctx["selected_store"]
selected_family = ctx["selected_family"]

# --- ANALYTICS-SPECIFIC SIDEBAR ---
st.sidebar.markdown("---")
st.sidebar.subheader("📊 Analytics Controls")

oil_price = st.sidebar.slider(
    "🛢️ Oil Price ($)",
    min_value=20.0, max_value=120.0, value=46.8, step=1.0,
    key="analytics_oil",
    help="See how changing oil price affects the model's input features.",
)

holiday_sim = st.sidebar.selectbox(
    "🎉 Holiday Scenario",
    options=["None", "National Holiday", "Local Holiday (Store City)"],
    key="analytics_holiday",
    help="See how different holiday types change the feature encoding.",
)

# --- MAIN AREA ---
st.title("📊 Analytics — Feature Impact Explorer")
st.markdown(
    f"Exploring the **31 model features** for **Store #{selected_store}** "
    f"({store_info['city']}) — **{selected_family}**"
)
st.divider()

# --- OIL PRICE IMPACT ---
st.subheader("🛢️ Oil Price Impact")

oil_col1, oil_col2, oil_col3 = st.columns(3)

baseline_oil = 46.8  # average oil price
oil_delta = oil_price - baseline_oil
oil_delta_pct = (oil_delta / baseline_oil) * 100

with oil_col1:
    st.metric("Current Simulated Price", f"${oil_price:.1f}")
with oil_col2:
    st.metric("Historical Average", f"${baseline_oil:.1f}")
with oil_col3:
    st.metric("Deviation from Average", f"${oil_delta:+.1f}", f"{oil_delta_pct:+.1f}%")

st.markdown(
    """
    Ecuador's economy is heavily oil-dependent. The `daily_oil_price` feature is fed
    directly into the model. When oil prices rise, consumer purchasing power tends to
    increase, potentially boosting retail sales — though the relationship varies by
    product family and store location.
    """
)

st.divider()

# --- HOLIDAY FEATURE ENCODING ---
st.subheader("🎉 Holiday Feature Encoding")

is_nat = holiday_sim == "National Holiday"
is_loc = holiday_sim == "Local Holiday (Store City)"

hol_col1, hol_col2, hol_col3, hol_col4 = st.columns(4)

with hol_col1:
    st.metric("holiday_type", "Holiday" if holiday_sim != "None" else "Unknown")
with hol_col2:
    st.metric("holiday_locale", "National" if is_nat else ("Local" if is_loc else "Unknown"))
with hol_col3:
    st.metric("is_national_holiday", str(is_nat))
with hol_col4:
    st.metric("is_local_holiday", str(is_loc))

st.markdown(
    """
    The model uses **5 holiday-related features** to capture the effect of public
    events on consumer behaviour. National holidays tend to create demand spikes
    across all stores, while local holidays only affect stores in the relevant city.
    """
)

st.divider()

# --- STORE FEATURE BREAKDOWN ---
st.subheader("🏪 Store Feature Profile")

profile_data = {
    "Feature": [
        "store_nbr", "store_city", "store_state",
        "store_type", "store_cluster",
    ],
    "Value": [
        str(store_info["store_nbr"]),
        store_info["city"],
        store_info["state"],
        store_info["type"],
        str(store_info["cluster"]),
    ],
    "Description": [
        "Unique store identifier (categorical)",
        "City where the store is located",
        "State / province of the store",
        "Store class (A = largest, E = smallest)",
        "Cluster grouping similar stores by behaviour",
    ],
}

st.table(profile_data)

st.divider()

# --- CYCLICAL ENCODING PREVIEW ---
st.subheader("🔄 Cyclical Time Encodings (Sample)")
st.markdown(
    "The model converts temporal features (month, day, day-of-week, quarter) "
    "into **sin/cos pairs** so the model understands that December (12) is close "
    "to January (1)."
)

months = np.arange(1, 13)
sin_vals = np.sin(2 * np.pi * months / 12)
cos_vals = np.cos(2 * np.pi * months / 12)

chart_df = {
    "Month": months,
    "month_sin": sin_vals,
    "month_cos": cos_vals,
}

import pandas as pd

df_chart = pd.DataFrame(chart_df).set_index("Month")
st.line_chart(df_chart)

st.caption(
    "This chart shows how the 12 calendar months are encoded into continuous "
    "sin/cos values, preserving cyclical proximity."
)
