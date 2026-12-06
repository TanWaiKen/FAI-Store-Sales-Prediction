import os
import calendar
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np

# --- CONFIGURATION ---
APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent

# MLflow model-serving endpoint (`mlflow models serve`). During the project it
# ran on an AWS EC2 instance; set MODEL_API_URL to point at your own server.
API_URL = os.getenv("MODEL_API_URL", "http://localhost:8080/invocations")

# stores.csv comes from the Kaggle competition data (see data/README.md).
STORES_CSV = Path(os.getenv("STORES_CSV", REPO_ROOT / "data" / "raw" / "stores.csv"))

# Validation features/targets written by notebooks/01_data_preprocessing.ipynb.
PROCESSED_DATA_DIR = Path(os.getenv("PROCESSED_DATA_DIR", APP_DIR / "processed_data"))

FAMILY_LIST = [
    "GROCERY I", "BEVERAGES", "PRODUCE", "CLEANING", "DAIRY",
    "BREAD/BAKERY", "POULTRY", "MEATS", "PERSONAL CARE", "DELI",
    "AUTOMOTIVE", "BABY CARE", "BEAUTY", "BOOKS"
]

@st.cache_data
def load_stores():
    """Load stores.csv and cache it across all pages."""
    try:
        return pd.read_csv(STORES_CSV)
    except FileNotFoundError:
        st.error(
            f"'{STORES_CSV}' not found. Download the Kaggle competition data "
            "into data/raw/ (see data/README.md) or set STORES_CSV."
        )
        return pd.DataFrame()


def setup_sidebar():
    """
    Render the shared sidebar widgets used by every page.
    Returns a dict with all sidebar selections.
    """
    stores_df = load_stores()
    if stores_df.empty:
        st.stop()

    st.sidebar.header("🎯 Dashboard Controls")

    selected_store = st.sidebar.selectbox(
        "🏪 Select Store Number",
        options=sorted(stores_df["store_nbr"].unique()),
        key="global_store"
    )
    selected_family = st.sidebar.selectbox(
        "📦 Product Family",
        options=FAMILY_LIST,
        key="global_family"
    )

    store_info = stores_df[stores_df["store_nbr"] == selected_store].iloc[0]

    return {
        "stores_df": stores_df,
        "selected_store": selected_store,
        "selected_family": selected_family,
        "store_info": store_info,
    }


def generate_features(target_date, store_info, family, promo_val, oil_val, hol_val):
    """Build the 31-feature dict expected by the MLflow model endpoint."""
    year = target_date.year
    month = target_date.month
    day = target_date.day
    day_of_week = target_date.weekday()  # Monday=0, Sunday=6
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
        "daily_oil_price": float(oil_val),
    }
