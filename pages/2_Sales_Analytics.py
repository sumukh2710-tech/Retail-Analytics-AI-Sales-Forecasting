"""Page 2: Sales Analytics — time trends, YoY, discounts, promotions, and holidays."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import CHART_PALETTE, THEME, format_inr
from src.sales_analytics import (
    category_performance,
    daily_sales_trend,
    monthly_sales_trend,
    quarterly_sales_trend,
    region_performance,
    weekly_sales_trend,
)
from src.ui_components import (
    apply_plotly_theme,
    render_kpi_card,
    render_section_title,
    setup_page,
)

_, df, _ = setup_page(
    "Sales Analytics",
    "Explore revenue momentum across time horizons, regional & category splits, discount tiers, and promotion effectiveness.",
    icon="📈",
    filter_key="sales",
)

if df.empty:
    st.warning("No records match your current filters.")
    st.stop()

mon_df = monthly_sales_trend(df)
peak_month = mon_df.loc[mon_df["Revenue"].idxmax()]
peak_daily_m = mon_df.loc[mon_df["Avg_Daily_Revenue"].idxmax()]
promo_yes = df.loc[df["Promotion_Applied"] == "Yes", "Revenue"].mean()
promo_no = df.loc[df["Promotion_Applied"] == "No", "Revenue"].mean()

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Peak Total Month", str(peak_month["Year_Month"]), format_inr(peak_month["Revenue"]), "teal", icon="🏆")
with c2:
    render_kpi_card("Peak Daily Run-Rate", str(peak_daily_m["Year_Month"]), f"{format_inr(peak_daily_m['Avg_Daily_Revenue'])}/day", "navy", icon="⚡")
with c3:
    render_kpi_card("Promo Avg Revenue", format_inr(promo_yes) if promo_yes == promo_yes else "N/A", "Promotion = Yes", "success", icon="🎟️")
with c4:
    render_kpi_card("Non-Promo Avg Revenue", format_inr(promo_no) if promo_no == promo_no else "N/A", "Promotion = No", "warning", icon="💼")

with st.container(border=True):
    render_section_title("Time-Series Revenue Trends", "Switch views across granularities")
    tab_m, tab_d, tab_w, tab_q, tab_yoy = st.tabs(
        ["Monthly", "Daily + Rolling Avg", "Weekly", "Quarterly", "Year-over-Year"]
    )

    with tab_m:
        fig = go.Figure()
        fig.add_trace(
            go.Bar(x=mon_df["Year_Month"], y=mon_df["Revenue"], name="Total Monthly Revenue", marker_color=THEME["navy"])
        )
        fig.add_trace(
            go.Scatter(
                x=mon_df["Year_Month"],
                y=mon_df["Avg_Daily_Revenue"],
                name="Avg Daily Revenue (right axis)",
                yaxis="y2",
                mode="lines+markers",
                line=dict(color=THEME["teal_light"], width=2.5),
            )
        )
        fig.update_layout(
            yaxis=dict(title="Monthly Revenue (INR)"),
            yaxis2=dict(title="Avg Daily Revenue (INR)", overlaying="y", side="right", showgrid=False),
            xaxis_tickangle=-40,
        )
        st.plotly_chart(apply_plotly_theme(fig, height=360), use_container_width=True)

    with tab_d:
        win = st.slider("Rolling Average Window (Days)", min_value=3, max_value=30, value=7, step=1)
        daily_df = daily_sales_trend(df, rolling_window=win)
        fig_d = go.Figure()
        fig_d.add_trace(
            go.Scatter(x=daily_df["Date"], y=daily_df["Revenue"], name="Daily Revenue", line=dict(color="#94A3B8", width=1))
        )
        fig_d.add_trace(
            go.Scatter(
                x=daily_df["Date"],
                y=daily_df["Rolling_Revenue"],
                name=f"{win}-Day Rolling Avg",
                line=dict(color=THEME["teal"], width=2.5),
            )
        )
        st.plotly_chart(apply_plotly_theme(fig_d, height=360), use_container_width=True)

    with tab_w:
        wk_df = weekly_sales_trend(df)
        fig_w = px.area(wk_df, x="Week_Start", y="Revenue", markers=True, labels={"Week_Start": "Week Starting"})
        fig_w.update_traces(line_color=THEME["blue"], fillcolor="rgba(59, 130, 246, 0.12)", line_width=2.2)
        st.plotly_chart(apply_plotly_theme(fig_w, height=360), use_container_width=True)

    with tab_q:
        q_df = quarterly_sales_trend(df)
        fig_q = px.bar(
            q_df, x="Period", y="Revenue", color=q_df["Year"].astype(str),
            text=q_df["Revenue"].map(format_inr),
            color_discrete_sequence=[THEME["navy"], THEME["teal"]],
            labels={"color": "Year"},
        )
        fig_q.update_traces(textposition="outside")
        fig_q.update_yaxes(range=[0, q_df["Revenue"].max() * 1.18])
        st.plotly_chart(apply_plotly_theme(fig_q, height=360), use_container_width=True)

    with tab_yoy:
        yoy_df = (
            df.groupby(["Year", "Month", "Month_Short"], as_index=False)["Revenue"]
            .sum()
            .sort_values(["Month", "Year"])
        )
        month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        fig_yoy = px.line(
            yoy_df, x="Month_Short", y="Revenue", color=yoy_df["Year"].astype(str), markers=True,
            category_orders={"Month_Short": month_order},
            color_discrete_sequence=[THEME["navy"], THEME["teal"]],
            labels={"Month_Short": "Month", "color": "Year"},
        )
        st.plotly_chart(apply_plotly_theme(fig_yoy, height=360), use_container_width=True)

# Region & Category Sales Split
r_col, c_col = st.columns(2)
with r_col:
    with st.container(border=True):
        render_section_title("Region-Wise Revenue")
        reg_df = region_performance(df)
        fig_r = px.bar(
            reg_df, x="Region", y="Revenue", color="Region",
            text=reg_df["Revenue"].map(format_inr), color_discrete_sequence=CHART_PALETTE,
        )
        fig_r.update_traces(textposition="outside", showlegend=False)
        fig_r.update_yaxes(range=[0, reg_df["Revenue"].max() * 1.18])
        st.plotly_chart(apply_plotly_theme(fig_r, height=300), use_container_width=True)

with c_col:
    with st.container(border=True):
        render_section_title("Category-Wise Sales (Gross vs Net)")
        cat_df = category_performance(df)
        fig_c = px.bar(
            cat_df, x="Product_Category", y=["Total_Sales", "Revenue"], barmode="group",
            color_discrete_sequence=[THEME["navy"], THEME["teal"]],
            labels={"value": "INR", "variable": "Metric"},
        )
        st.plotly_chart(apply_plotly_theme(fig_c, height=300), use_container_width=True)

# Promotion, Discount, Holiday
col1, col2, col3 = st.columns(3)
with col1:
    with st.container(border=True):
        render_section_title("Promotion Effectiveness")
        promo_df = df.groupby("Promotion_Applied", as_index=False).agg(Revenue=("Revenue", "sum"))
        fig_p = px.bar(
            promo_df, x="Promotion_Applied", y="Revenue", color="Promotion_Applied",
            text=promo_df["Revenue"].map(format_inr),
            color_discrete_sequence=[THEME["navy"], THEME["teal"]],
        )
        fig_p.update_traces(textposition="outside", showlegend=False)
        fig_p.update_yaxes(range=[0, promo_df["Revenue"].max() * 1.2])
        st.plotly_chart(apply_plotly_theme(fig_p, height=295), use_container_width=True)

with col2:
    with st.container(border=True):
        render_section_title("Discount Tier vs Avg Revenue")
        disc_df = (
            df.groupby("Discount_Percentage", as_index=False)
            .agg(Avg_Revenue=("Revenue", "mean"))
            .sort_values("Discount_Percentage")
        )
        disc_df["Tier"] = disc_df["Discount_Percentage"].astype(str) + "%"
        fig_disc = px.bar(
            disc_df, x="Tier", y="Avg_Revenue", color="Tier",
            text=disc_df["Avg_Revenue"].map(format_inr),
            color_discrete_sequence=CHART_PALETTE,
            labels={"Avg_Revenue": "Avg Revenue / Record (INR)"},
        )
        fig_disc.update_traces(textposition="outside", showlegend=False)
        fig_disc.update_yaxes(range=[0, disc_df["Avg_Revenue"].max() * 1.2])
        st.plotly_chart(apply_plotly_theme(fig_disc, height=295), use_container_width=True)

with col3:
    with st.container(border=True):
        render_section_title("Holiday vs Non-Holiday (Daily)")
        hol_df = (
            df.groupby("Holiday_Label", as_index=False)
            .agg(Revenue=("Revenue", "sum"), Unique_Days=("Date", "nunique"))
        )
        hol_df["Avg_Daily_Revenue"] = hol_df["Revenue"] / hol_df["Unique_Days"].clip(lower=1)
        fig_h = px.bar(
            hol_df, x="Holiday_Label", y="Avg_Daily_Revenue", color="Holiday_Label",
            text=hol_df["Avg_Daily_Revenue"].map(format_inr),
            color_discrete_sequence=[THEME["navy"], THEME["warning"]],
            labels={"Avg_Daily_Revenue": "Avg Daily Revenue (INR)"},
        )
        fig_h.update_traces(textposition="outside", showlegend=False)
        fig_h.update_yaxes(range=[0, hol_df["Avg_Daily_Revenue"].max() * 1.2])
        st.plotly_chart(apply_plotly_theme(fig_h, height=295), use_container_width=True)

st.caption(
    "Data quality note: `Holiday_Flag = 1` falls on days 10–12 of Jan–Sep and days 10–31 of Oct–Dec in the source dataset. "
    "`Promotion_Applied = 'Yes'` appears independently across all discount tiers (including 0%)."
)

c_dow, c_wk = st.columns([1.45, 1])
with c_dow:
    with st.container(border=True):
        render_section_title("Day-of-Week Revenue Pattern")
        dow_df = (
            df.groupby(["Day_Of_Week", "Day_Name"], as_index=False)
            .agg(Revenue=("Revenue", "sum"))
            .sort_values("Day_Of_Week")
        )
        fig_dow = px.bar(
            dow_df, x="Day_Name", y="Revenue",
            text=dow_df["Revenue"].map(format_inr),
            color_discrete_sequence=[THEME["teal"]],
        )
        fig_dow.update_traces(textposition="outside")
        fig_dow.update_yaxes(range=[0, dow_df["Revenue"].max() * 1.18])
        st.plotly_chart(apply_plotly_theme(fig_dow, height=300), use_container_width=True)

with c_wk:
    with st.container(border=True):
        render_section_title("Weekday vs Weekend Run-Rate")
        wkend = (
            df.groupby("Weekend_Label", as_index=False)
            .agg(Revenue=("Revenue", "sum"), Days=("Date", "nunique"))
        )
        wkend["Avg_Daily_Revenue"] = wkend["Revenue"] / wkend["Days"].clip(lower=1)
        fig_wkend = px.bar(
            wkend, x="Weekend_Label", y="Avg_Daily_Revenue", color="Weekend_Label",
            text=wkend["Avg_Daily_Revenue"].map(format_inr),
            color_discrete_sequence=[THEME["navy"], THEME["teal"]],
        )
        fig_wkend.update_traces(textposition="outside", showlegend=False)
        fig_wkend.update_yaxes(range=[0, wkend["Avg_Daily_Revenue"].max() * 1.2])
        st.plotly_chart(apply_plotly_theme(fig_wkend, height=300), use_container_width=True)
