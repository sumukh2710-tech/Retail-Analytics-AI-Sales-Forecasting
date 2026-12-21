"""Page 1: Executive Overview — SaaS retail intelligence landing page."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import plotly.express as px
import streamlit as st

from src.business_insights import generate_business_insights
from src.config import CHART_PALETTE, THEME, format_inr, format_number
from src.sales_analytics import (
    calculate_kpis,
    category_performance,
    monthly_sales_trend,
    product_performance,
    region_performance,
    store_performance,
)
from src.ui_components import (
    apply_plotly_theme,
    render_insight_card,
    render_kpi_card,
    render_section_title,
    setup_page,
)

_, df, _ = setup_page(
    "Executive Overview",
    "Smarter Insights. Better Decisions. Stronger Retail Performance.",
    icon="📊",
    filter_key="exec",
)

if df.empty:
    st.warning("No records match your current filters. Broaden selections in the sidebar to view KPIs and charts.")
    st.stop()

kpis = calculate_kpis(df)
yoy = kpis["yoy_growth_pct"]
yoy_delta = f"{yoy:+.2f}% YoY" if yoy is not None else None
yoy_type = "up" if (yoy is not None and yoy >= 0) else "down"

# Row 1: Primary Revenue & Sales KPIs
c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card(
        "Total Revenue",
        format_inr(kpis["total_revenue"]),
        f"Net after discounts ({format_inr(kpis['total_revenue'], compact=False)})",
        accent="teal",
        icon="💰",
        delta=yoy_delta,
        delta_type=yoy_type if yoy is not None else "neutral",
    )
with c2:
    render_kpi_card(
        "Total Sales (Gross)",
        format_inr(kpis["total_sales"]),
        f"Discounts: {format_inr(kpis['discount_amount'])}",
        accent="navy",
        icon="🧾",
        delta=f"{kpis['effective_discount_pct']:.2f}% off",
        delta_type="neutral",
    )
with c3:
    render_kpi_card(
        "Total Units Sold",
        format_number(kpis["total_units"]),
        f"{kpis['num_records']:,} sales records",
        accent="blue",
        icon="📦",
    )
with c4:
    render_kpi_card(
        "Avg Revenue / Record",
        format_inr(kpis["avg_transaction_value"]),
        "Mean net value per sales line",
        accent="success",
        icon="📈",
    )

# Row 2: Operational KPIs
c5, c6, c7, c8 = st.columns(4)
with c5:
    render_kpi_card(
        "Total Stores",
        str(kpis["num_stores"]),
        f"Across {df['Region'].nunique()} region(s)",
        accent="navy",
        icon="🏬",
    )
with c6:
    render_kpi_card(
        "Unique Products",
        format_number(kpis["num_products"], compact=False),
        f"{df['Product_Category'].nunique()} categories · {df['Brand'].nunique()} brands",
        accent="teal",
        icon="🏷️",
    )
with c7:
    render_kpi_card(
        "Average Store Rating",
        f"{kpis['avg_store_rating']:.2f} / 5.0",
        "Customer satisfaction index",
        accent="success",
        icon="⭐",
    )
with c8:
    render_kpi_card(
        "Low-Stock Records (<100)",
        f"{kpis['low_stock_pct']:.2f}%",
        f"{kpis['low_stock_count']:,} records flagged",
        accent="warning",
        icon="⚠️",
    )

with st.expander("KPI Calculation Definitions", expanded=False):
    st.markdown(
        """
        - **Total Revenue**: `SUM(Revenue)` = `SUM(Unit_Price × Units_Sold × (1 - Discount_Percentage / 100))`
        - **Total Sales (Gross)**: `SUM(Total_Sales)` = `SUM(Unit_Price × Units_Sold)`
        - **Avg Revenue / Record**: `Total Revenue / COUNT(rows)` (the source dataset has no separate `Transaction_ID`, so each row represents a single sales line record).
        - **Effective Discount Rate**: `(Total Sales - Total Revenue) / Total Sales × 100`
        - **Low-Stock Records**: Share of sales records where `Stock_On_Hand < 100` units.
        """
    )

# Row 3: Revenue Trend Area + Category Donut
col_l, col_r = st.columns([1.65, 1])
with col_l:
    with st.container(border=True):
        render_section_title("Revenue Performance Trend", "Monthly net revenue (INR)")
        mon_df = monthly_sales_trend(df)
        fig_mon = px.area(
            mon_df,
            x="Year_Month",
            y="Revenue",
            markers=True,
            labels={"Year_Month": "", "Revenue": "Revenue (INR)"},
        )
        fig_mon.update_traces(
            line=dict(color=THEME["teal"], width=2.5),
            fillcolor="rgba(13, 148, 136, 0.12)",
            marker=dict(size=6, color=THEME["navy"]),
        )
        fig_mon.update_xaxes(tickangle=-40)
        st.plotly_chart(apply_plotly_theme(fig_mon, height=320), use_container_width=True)

with col_r:
    with st.container(border=True):
        render_section_title("Category-Wise Revenue", "Share of total revenue")
        cat_df = category_performance(df)
        fig_cat = px.pie(
            cat_df,
            names="Product_Category",
            values="Revenue",
            hole=0.58,
            color_discrete_sequence=CHART_PALETTE,
        )
        fig_cat.update_traces(textposition="inside", textinfo="percent+label", textfont_size=11)
        fig_cat.update_layout(showlegend=False)
        st.plotly_chart(apply_plotly_theme(fig_cat, height=320), use_container_width=True)

# Row 4: Regional Sales + Top Stores + Top Products
col_a, col_b, col_c = st.columns([1, 1.15, 1.1])
with col_a:
    with st.container(border=True):
        render_section_title("Regional Sales Distribution")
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
        fig_reg.update_yaxes(range=[0, reg_df["Revenue"].max() * 1.18])
        st.plotly_chart(apply_plotly_theme(fig_reg, height=310), use_container_width=True)

with col_b:
    with st.container(border=True):
        render_section_title("Top-Performing Stores")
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
        fig_st.update_xaxes(range=[0, st_df["Revenue"].max() * 1.24])
        st.plotly_chart(apply_plotly_theme(fig_st, height=310), use_container_width=True)

with col_c:
    with st.container(border=True):
        render_section_title("Top-Selling Products", "Top 6 by revenue")
        top_p, _ = product_performance(df, top_n=6)
        top_p = top_p.sort_values("Revenue", ascending=True)
        fig_tp = px.bar(
            top_p,
            x="Revenue",
            y="Product_ID",
            orientation="h",
            text=top_p["Revenue"].map(format_inr),
            color_discrete_sequence=[THEME["blue"]],
        )
        fig_tp.update_traces(textposition="outside")
        fig_tp.update_xaxes(range=[0, top_p["Revenue"].max() * 1.24])
        st.plotly_chart(apply_plotly_theme(fig_tp, height=310), use_container_width=True)

# Row 5: Key Automated Business Insights
render_section_title("Key Business Insights", "Automatically computed from active filters")
insights = generate_business_insights(df)[:3]
ins_cols = st.columns(3)
for col, item in zip(ins_cols, insights):
    with col:
        render_insight_card(item)

# Row 6: Snapshot table
with st.container(border=True):
    render_section_title("Store Performance Summary")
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
