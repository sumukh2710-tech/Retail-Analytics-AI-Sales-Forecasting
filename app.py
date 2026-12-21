"""Main entry point for Retail Analytics Intelligence (SaaS navigation router)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from src.ui_components import inject_custom_css, render_sidebar_brand

st.set_page_config(
    page_title="Retail Analytics Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()
render_sidebar_brand()

pages = {
    "Overview": [
        st.Page("pages/1_Executive_Overview.py", title="Executive Overview", icon=":material/dashboard:", default=True),
    ],
    "Analytics": [
        st.Page("pages/2_Sales_Analytics.py", title="Sales Analytics", icon=":material/trending_up:"),
        st.Page("pages/3_Product_Analytics.py", title="Product Analytics", icon=":material/inventory_2:"),
        st.Page("pages/4_Store_Performance.py", title="Store Performance", icon=":material/storefront:"),
        st.Page("pages/5_Customer_Insights.py", title="Customer Insights", icon=":material/groups:"),
    ],
    "AI & Machine Learning": [
        st.Page("pages/6_AI_Forecasting.py", title="AI Sales Forecasting", icon=":material/auto_graph:"),
        st.Page("pages/7_Store_Segmentation.py", title="Store Segmentation", icon=":material/hub:"),
        st.Page("pages/8_AI_Insights.py", title="AI Business Insights", icon=":material/lightbulb:"),
    ],
    "Workspace": [
        st.Page("pages/9_Data_Explorer.py", title="Data Explorer", icon=":material/table_chart:"),
    ],
}

nav = st.navigation(pages, position="sidebar")
nav.run()
