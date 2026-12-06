import streamlit as st
from utils import setup_sidebar

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Favorita Sales Dashboard",
    layout="wide",
    page_icon="📈",
)

# --- SHARED SIDEBAR ---
ctx = setup_sidebar()
store_info = ctx["store_info"]
selected_store = ctx["selected_store"]

# --- MAIN PAGE: STORE IDENTITY ---
st.title("📈 Store Sales Business Dashboard")
st.markdown(
    "Select a store in the sidebar to view its profile, then navigate to "
    "**Forecaster** or **Analytics** using the sidebar pages."
)
st.divider()

# Store Passport
st.header(f"🏪 Store #{selected_store} Profile: {store_info['city']}")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Location", store_info["city"])
with col2:
    st.metric("Region", store_info["state"])
with col3:
    st.metric("Store Type", f"Class {store_info['type']}")
with col4:
    st.metric("Cluster", store_info["cluster"])

st.divider()

# Regional Context
c1, c2 = st.columns([2, 1])

with c1:
    st.subheader("📍 Regional Context")
    st.write(
        f"This store is located in **{store_info['city']}**, which follows "
        f"**{store_info['state']}** regional holiday calendars. "
        f"As a **Type {store_info['type']}** store in "
        f"**Cluster {store_info['cluster']}**, it typically follows sales "
        "patterns associated with high-density urban shopping centers."
    )

with c2:
    st.info(
        "💡 **Pro-Tip:** Use the **Forecaster** page in the sidebar to run "
        "what-if scenarios for this specific store."
    )

# Quick overview cards
st.divider()
st.subheader("🗺️ Quick Navigation")

nav1, nav2, nav3 = st.columns(3)

with nav1:
    st.markdown(
        """
        ### 🔮 Forecaster
        Run **what-if** promotion scenarios.  
        Adjust oil prices and holidays to see predicted sales uplift.
        """
    )

with nav2:
    st.markdown(
        """
        ### 📊 Analytics
        Explore how **oil prices** and **holidays** affect  
        the 31 features that drive the model's predictions.
        """
    )

with nav3:
    st.markdown(
        """
        ### 📉 Validation
        Compare **Predicted vs Actual** sales.  
        See how the model performed on historical validation data.
        """
    )
