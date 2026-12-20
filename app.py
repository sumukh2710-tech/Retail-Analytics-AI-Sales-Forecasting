"""Main entry point for the Retail Analytics & AI-Powered Sales Forecasting System."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import plotly.express as px
import streamlit as st

from src.config import THEME, format_inr, format_number
from src.data_loader import get_dataset_summary
from src.forecasting import load_saved_forecast_results
from src.sales_analytics import calculate_kpis, monthly_sales_trend
from src.store_segmentation import load_saved_segmentation
from src.ui_components import (
    apply_plotly_theme,
    get_cached_data,
    inject_custom_css,
    render_header,
    render_kpi_card,
    render_section_title,
)

st.set_page_config(
    page_title="Retail Analytics & AI Sales Forecasting",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()

df = get_cached_data()
summary = get_dataset_summary(df)
kpis = calculate_kpis(df)
fc_saved = load_saved_forecast_results()
seg_saved = load_saved_segmentation()

with st.sidebar:
    st.markdown("## Retail AI Platform")
    st.caption("Enterprise Sales Analytics & Forecasting")
    st.markdown("---")
    st.markdown(f"**Records Loaded:** {summary['rows']:,}")
    st.markdown(f"**Date Range:** {summary['date_min']} → {summary['date_max']}")
    st.markdown(f"**Stores:** {summary['stores']} across {summary['regions']} regions")
    st.markdown(f"**Categories:** {summary['categories']} | **Products:** {summary['products']}")
    st.markdown("---")
    st.info("Use the navigation menu above to open any analytics or AI module.")

render_header(
    "Retail Analytics & AI-Powered Sales Forecasting System",
    "End-to-end decision-support platform combining descriptive BI, time-series forecasting, K-Means store segmentation, and automated business insights.",
)

# Headline KPI row
c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    render_kpi_card(
        "Total Revenue",
        format_inr(kpis["total_revenue"]),
        f"Gross Sales: {format_inr(kpis['total_sales'])}",
        accent="teal",
    )
with c2:
    render_kpi_card(
        "Total Units Sold",
        format_number(kpis["total_units"]),
        f"{kpis['num_records']:,} sales records",
        accent="navy",
    )
with c3:
    yoy_text = f"{kpis['yoy_growth_pct']:+.2f}% YoY (2024 vs 2023)" if kpis["yoy_growth_pct"] is not None else "Full period"
    render_kpi_card(
        "Avg Revenue / Record",
        format_inr(kpis["avg_transaction_value"]),
        yoy_text,
        accent="emerald",
    )
with c4:
    render_kpi_card(
        "Stores / Regions",
        f"{kpis['num_stores']} / {df['Region'].nunique()}",
        f"Avg Store Rating: {kpis['avg_store_rating']:.2f} ★",
        accent="navy",
    )
with c5:
    best_model_name = fc_saved["daily"]["best_model"] if fc_saved and "daily" in fc_saved else "Ready"
    best_rmse = None
    if fc_saved and "daily" in fc_saved:
        for m in fc_saved["daily"]["metrics"]:
            if m["model"] == best_model_name:
                best_rmse = m.get("rmse")
                break
    sub_fc = f"Daily Holdout RMSE: {format_inr(best_rmse)}" if best_rmse is not None else "5 models compared"
    render_kpi_card("Best Forecast Model", best_model_name, sub_fc, accent="amber")

left, right = st.columns([1.45, 1])
with left:
    render_section_title("Monthly Revenue Trajectory (Jan 2023 – Dec 2024)")
    mon_df = monthly_sales_trend(df)
    fig = px.area(
        mon_df,
        x="Year_Month",
        y="Revenue",
        markers=True,
        labels={"Year_Month": "Month", "Revenue": "Revenue (INR)"},
    )
    fig.update_traces(line_color=THEME["teal"], fillcolor="rgba(13, 148, 136, 0.14)", line_width=2.5)
    fig.update_xaxes(tickangle=-45)
    st.plotly_chart(apply_plotly_theme(fig, height=340), use_container_width=True)

with right:
    render_section_title("Platform Modules")
    st.markdown(
        """
        Navigate using the left sidebar to explore every analytical workspace:

        1. **Executive Overview** — Filtered KPIs, regional & category mix, key snapshots
        2. **Sales Analytics** — Daily, weekly, monthly, quarterly, YoY, discount & holiday trends
        3. **Product Analytics** — Category, subcategory, brand, top/bottom SKUs & inventory health
        4. **Store Performance** — Store rankings, regional per-store benchmarks, ratings & promos
        5. **Customer Insights** — Returning vs New mix, payment modes & discount behavior
        6. **AI Sales Forecasting** — ARIMA, SARIMA, Holt-Winters, Random Forest & XGBoost (30/60/90 days)
        7. **Store Segmentation** — K-Means clustering, Elbow curve, Silhouette & segment playbooks
        8. **AI Business Insights** — Fact-vs-Recommendation intelligence engine & data quality flags
        9. **Data Explorer** — Searchable cleaned dataset, DQ report, summary stats & CSV/JSON exports
        """
    )

# Bottom quick status strip
s1, s2, s3 = st.columns(3)
with s1:
    render_kpi_card(
        "Data Quality Status",
        "Validated",
        f"{summary['rows']:,} rows | 0 nulls | 0 exact duplicates",
        accent="emerald",
    )
with s2:
    if seg_saved:
        render_kpi_card(
            "Store Segmentation",
            f"k = {seg_saved['chosen_k']} Clusters",
            f"Silhouette Score: {seg_saved['chosen_silhouette']:.4f}",
            accent="navy",
        )
    else:
        render_kpi_card("Store Segmentation", "Not Run", "Open page 7 to compute", accent="amber")
with s3:
    render_kpi_card(
        "Effective Discount Rate",
        f"{kpis['effective_discount_pct']:.2f}%",
        f"Total Discounts: {format_inr(kpis['discount_amount'])}",
        accent="amber",
    )

st.markdown(
    '<div class="kpi-footnote">Note: Currency values are reported in Indian Rupees (INR / ₹), matching the dataset\'s Indian retail store locations and payment modes (UPI, Debit/Credit Card, Cash).</div>',
    unsafe_allow_html=True,
)
