"""Page 1: Executive Overview dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import plotly.express as px
import streamlit as st

from src.config import CHART_PALETTE, THEME, format_inr, format_number
from src.sales_analytics import (
    calculate_kpis,
    category_performance,
    monthly_sales_trend,
    region_performance,
    store_performance,
)
from src.ui_components import (
    apply_plotly_theme,
    render_kpi_card,
    render_section_title,
    setup_page,
)

_, df, _ = setup_page(
    "Executive Overview",
    "High-level KPI scorecard, revenue momentum, and core performance drivers across stores, regions, and categories.",
    icon="📊",
    filter_key="exec",
)

if df.empty:
    st.warning("No records match your current filters. Adjust selections in the sidebar.")
    st.stop()

kpis = calculate_kpis(df)

# Row 1: Core KPI cards
c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card(
        "Total Revenue",
        format_inr(kpis["total_revenue"]),
        f"Net after discounts | {format_inr(kpis['total_revenue'], compact=False)}",
        accent="teal",
    )
with c2:
    render_kpi_card(
        "Total Sales (Gross)",
        format_inr(kpis["total_sales"]),
        f"Discount Leakage: {kpis['effective_discount_pct']:.2f}% ({format_inr(kpis['discount_amount'])})",
        accent="navy",
    )
with c3:
    render_kpi_card(
        "Total Units Sold",
        format_number(kpis["total_units"]),
        f"Sales Records: {kpis['num_records']:,}",
        accent="emerald",
    )
with c4:
    render_kpi_card(
        "Avg Revenue / Record",
        format_inr(kpis["avg_transaction_value"]),
        f"YoY Growth: {kpis['yoy_growth_pct']:+.2f}%" if kpis["yoy_growth_pct"] is not None else "Single-year selection",
        accent="amber",
    )

# Row 2: Operational KPI cards
c5, c6, c7, c8 = st.columns(4)
with c5:
    render_kpi_card("Active Stores", str(kpis["num_stores"]), f"Across {df['Region'].nunique()} region(s)", accent="navy")
with c6:
    render_kpi_card("Unique Product IDs", format_number(kpis["num_products"], compact=False), f"{df['Product_Category'].nunique()} categories", accent="teal")
with c7:
    render_kpi_card("Average Store Rating", f"{kpis['avg_store_rating']:.2f} / 5.0", "Mean rating across records", accent="emerald")
with c8:
    render_kpi_card("Low-Stock Records (<100)", f"{kpis['low_stock_pct']:.2f}%", f"{kpis['low_stock_count']:,} records flagged", accent="amber")

with st.expander("KPI Calculation Definitions", expanded=False):
    st.markdown(
        """
        - **Total Revenue**: `SUM(Revenue)` = `SUM(Unit_Price × Units_Sold × (1 - Discount_Percentage / 100))`
        - **Total Sales (Gross)**: `SUM(Total_Sales)` = `SUM(Unit_Price × Units_Sold)`
        - **Avg Revenue / Record**: `Total Revenue / COUNT(rows)` (the source dataset has no separate `Transaction_ID`, so each row represents a single sales line record).
        - **Effective Discount Rate**: `(Total Sales - Total Revenue) / Total Sales × 100`
        - **Low-Stock Records**: Percentage of sales records where `Stock_On_Hand < 100` units.
        """
    )

# Charts row 1
col_l, col_r = st.columns([1.6, 1])
with col_l:
    render_section_title("Monthly Revenue Trend")
    mon_df = monthly_sales_trend(df)
    fig_mon = px.line(
        mon_df,
        x="Year_Month",
        y="Revenue",
        markers=True,
        labels={"Year_Month": "Month", "Revenue": "Revenue (INR)"},
    )
    fig_mon.update_traces(line_color=THEME["teal"], line_width=2.8, marker=dict(size=6, color=THEME["navy"]))
    fig_mon.update_xaxes(tickangle=-45)
    st.plotly_chart(apply_plotly_theme(fig_mon, height=340), use_container_width=True)

with col_r:
    render_section_title("Revenue Share by Category")
    cat_df = category_performance(df)
    fig_cat = px.pie(
        cat_df,
        names="Product_Category",
        values="Revenue",
        hole=0.52,
        color_discrete_sequence=CHART_PALETTE,
    )
    fig_cat.update_traces(textposition="inside", textinfo="percent+label")
    st.plotly_chart(apply_plotly_theme(fig_cat, height=340), use_container_width=True)

# Charts row 2
col_a, col_b = st.columns(2)
with col_a:
    render_section_title("Revenue by Region (vs Per-Store Average)")
    reg_df = region_performance(df)
    fig_reg = px.bar(
        reg_df,
        x="Region",
        y="Revenue",
        color="Region",
        text=reg_df["Revenue"].map(format_inr),
        color_discrete_sequence=CHART_PALETTE,
    )
    fig_reg.update_traces(textposition="outside", showlegend=False)
    st.plotly_chart(apply_plotly_theme(fig_reg, height=340), use_container_width=True)

with col_b:
    render_section_title("Store-Wise Revenue Ranking")
    st_df = store_performance(df).sort_values("Revenue", ascending=True)
    fig_st = px.bar(
        st_df,
        x="Revenue",
        y="Store_Location",
        orientation="h",
        color="Region",
        text=st_df["Revenue"].map(format_inr),
        color_discrete_sequence=CHART_PALETTE,
    )
    fig_st.update_traces(textposition="outside")
    st.plotly_chart(apply_plotly_theme(fig_st, height=340), use_container_width=True)

# Snapshot table
render_section_title("Store Performance Snapshot")
display_st = store_performance(df)[
    ["Store_ID", "Store_Location", "Region", "Revenue", "Units_Sold", "Share_Pct", "Avg_Store_Rating", "Avg_Discount", "Low_Stock_Pct"]
].copy()
display_st.columns = [
    "Store ID", "Location", "Region", "Revenue (INR)", "Units Sold",
    "Share (%)", "Avg Rating", "Avg Discount (%)", "Low Stock (%)",
]
st.dataframe(
    display_st.style.format({
        "Revenue (INR)": "₹{:,.0f}",
        "Units Sold": "{:,}",
        "Share (%)": "{:.2f}%",
        "Avg Rating": "{:.2f}",
        "Avg Discount (%)": "{:.2f}%",
        "Low Stock (%)": "{:.2f}%",
    }),
    use_container_width=True,
    hide_index=True,
)
