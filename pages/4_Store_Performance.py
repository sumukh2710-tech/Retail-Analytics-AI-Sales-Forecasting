"""Page 4: Store Performance — store rankings, regional benchmarks, ratings, and heatmap."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import plotly.express as px
import streamlit as st

from src.config import CHART_PALETTE, THEME, format_inr, format_number
from src.sales_analytics import region_performance, store_performance
from src.ui_components import (
    apply_plotly_theme,
    render_kpi_card,
    render_section_title,
    setup_page,
)

_, df, _ = setup_page(
    "Store Performance",
    "Store-wise revenue, units sold, customer ratings, regional per-store benchmarks, and category mix heatmaps.",
    icon="🏬",
    filter_key="store_perf",
)

if df.empty:
    st.warning("No records match your current filters.")
    st.stop()

st_df = store_performance(df)
reg_df = region_performance(df)

best_st = st_df.iloc[0]
worst_st = st_df.iloc[-1]
top_rated = st_df.sort_values("Avg_Store_Rating", ascending=False).iloc[0]
top_reg_ps = reg_df.sort_values("Revenue_Per_Store", ascending=False).iloc[0]

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Best-Performing Store", best_st["Store_Location"], f"{format_inr(best_st['Revenue'])} ({best_st['Share_Pct']:.2f}%)", "success", icon="🏆")
with c2:
    render_kpi_card("Lowest Revenue Store", worst_st["Store_Location"], f"{format_inr(worst_st['Revenue'])} ({worst_st['Share_Pct']:.2f}%)", "warning", icon="📉")
with c3:
    render_kpi_card("Highest Rated Store", top_rated["Store_Location"], f"{top_rated['Avg_Store_Rating']:.3f} / 5.0", "teal", icon="⭐")
with c4:
    render_kpi_card("Top Region / Store", top_reg_ps["Region"], f"{format_inr(top_reg_ps['Revenue_Per_Store'])} per store", "navy", icon="🗺️")

col_l, col_r = st.columns(2)
with col_l:
    with st.container(border=True):
        render_section_title("Store-Wise Revenue vs Units Sold")
        fig_sc = px.scatter(
            st_df, x="Units_Sold", y="Revenue", size="Avg_Store_Rating",
            color="Region", text="Store_Location",
            color_discrete_sequence=CHART_PALETTE, size_max=28,
            hover_data=["Store_ID", "Avg_Discount", "Promo_Rate_Pct"],
        )
        fig_sc.update_traces(textposition="top center")
        st.plotly_chart(apply_plotly_theme(fig_sc, height=345), use_container_width=True)

with col_r:
    with st.container(border=True):
        render_section_title("Region: Total Revenue vs Revenue per Store")
        fig_reg = px.bar(
            reg_df, x="Region", y=["Revenue", "Revenue_Per_Store"], barmode="group",
            color_discrete_sequence=[THEME["navy"], THEME["teal"]],
            labels={"value": "INR", "variable": "Metric"},
        )
        st.plotly_chart(apply_plotly_theme(fig_reg, height=345), use_container_width=True)

col_a, col_b = st.columns(2)
with col_a:
    with st.container(border=True):
        render_section_title("Average Store Rating by Location")
        st_r = st_df.sort_values("Avg_Store_Rating", ascending=True)
        fig_rat = px.bar(
            st_r, x="Avg_Store_Rating", y="Store_Location", orientation="h",
            color="Region", text=st_r["Avg_Store_Rating"].map(lambda x: f"{x:.3f}"),
            color_discrete_sequence=CHART_PALETTE,
        )
        fig_rat.update_xaxes(range=[min(3.5, st_r["Avg_Store_Rating"].min() - 0.1), 5.0])
        fig_rat.update_traces(textposition="outside")
        st.plotly_chart(apply_plotly_theme(fig_rat, height=330), use_container_width=True)

with col_b:
    with st.container(border=True):
        render_section_title("Units Sold by Store")
        st_u = st_df.sort_values("Units_Sold", ascending=True)
        fig_u = px.bar(
            st_u, x="Units_Sold", y="Store_Location", orientation="h",
            text=st_u["Units_Sold"].map(format_number),
            color_discrete_sequence=[THEME["teal"]],
        )
        fig_u.update_traces(textposition="outside")
        fig_u.update_xaxes(range=[0, st_u["Units_Sold"].max() * 1.24])
        st.plotly_chart(apply_plotly_theme(fig_u, height=330), use_container_width=True)

with st.container(border=True):
    render_section_title("Store × Product Category Revenue Heatmap", "Values in ₹ Crore")
    piv = df.pivot_table(index="Store_Location", columns="Product_Category", values="Revenue", aggfunc="sum", fill_value=0)
    fig_hm = px.imshow(
        piv / 1e7, text_auto=".1f", aspect="auto",
        color_continuous_scale=["#F0FDFA", "#5EEAD4", THEME["teal"], THEME["navy"]],
        labels={"x": "Product Category", "y": "Store Location", "color": "Revenue (₹ Cr)"},
    )
    st.plotly_chart(apply_plotly_theme(fig_hm, height=345), use_container_width=True)

with st.container(border=True):
    render_section_title("Detailed Store Metrics Table")
    st.dataframe(
        st_df.style.format({
            "Revenue": "₹{:,.0f}",
            "Total_Sales": "₹{:,.0f}",
            "Units_Sold": "{:,}",
            "Records": "{:,}",
            "Avg_Revenue": "₹{:,.0f}",
            "Avg_Store_Rating": "{:.3f}",
            "Avg_Discount": "{:.2f}%",
            "Avg_Stock": "{:.1f}",
            "Promo_Rate_Pct": "{:.2f}%",
            "Share_Pct": "{:.2f}%",
            "Low_Stock_Pct": "{:.2f}%",
        }),
        use_container_width=True,
        hide_index=True,
    )
