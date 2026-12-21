"""Page 3: Product Analytics — categories, subcategories, brands, SKUs & inventory health."""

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
    brand_performance,
    category_performance,
    inventory_health_summary,
    product_performance,
    subcategory_performance,
)
from src.ui_components import (
    apply_plotly_theme,
    render_kpi_card,
    render_section_title,
    setup_page,
)

_, df, _ = setup_page(
    "Product Analytics",
    "Category mix, subcategory hierarchy, brand comparisons, SKU rankings, and stock level exposure.",
    icon="📦",
    filter_key="prod",
)

if df.empty:
    st.warning("No records match your current filters.")
    st.stop()

cat_df = category_performance(df)
subcat_df = subcategory_performance(df)
br_df = brand_performance(df)
top_p, bot_p = product_performance(df, top_n=10)
status_df, cat_inv = inventory_health_summary(df)

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Top Category", cat_df.iloc[0]["Product_Category"], f"{format_inr(cat_df.iloc[0]['Revenue'])} ({cat_df.iloc[0]['Share_Pct']:.1f}%)", "teal", icon="🏅")
with c2:
    render_kpi_card("Top Subcategory", subcat_df.iloc[0]["Product_Subcategory"], format_inr(subcat_df.iloc[0]["Revenue"]), "navy", icon="🗂️")
with c3:
    render_kpi_card("Leading Brand", br_df.iloc[0]["Brand"], format_inr(br_df.iloc[0]["Revenue"]), "success", icon="⭐")
with c4:
    render_kpi_card("Avg Stock On Hand", f"{df['Stock_On_Hand'].mean():.1f} units", f"Units Sold: {format_number(df['Units_Sold'].sum())}", "warning", icon="📊")

col_l, col_r = st.columns(2)
with col_l:
    with st.container(border=True):
        render_section_title("Category-Wise Revenue")
        cat_s = cat_df.sort_values("Revenue", ascending=True)
        fig_cat = px.bar(
            cat_s, x="Revenue", y="Product_Category", orientation="h",
            color="Product_Category", text=cat_s["Revenue"].map(format_inr),
            color_discrete_sequence=CHART_PALETTE,
        )
        fig_cat.update_traces(textposition="outside", showlegend=False)
        fig_cat.update_xaxes(range=[0, cat_s["Revenue"].max() * 1.24])
        st.plotly_chart(apply_plotly_theme(fig_cat, height=330), use_container_width=True)

with col_r:
    with st.container(border=True):
        render_section_title("Subcategory Revenue Breakdown (Treemap)")
        fig_tree = px.treemap(
            subcat_df,
            path=["Product_Category", "Product_Subcategory"],
            values="Revenue",
            color="Revenue",
            color_continuous_scale=["#CCFBF1", THEME["teal"], THEME["navy"]],
        )
        fig_tree.update_traces(textinfo="label+percent parent")
        st.plotly_chart(apply_plotly_theme(fig_tree, height=330), use_container_width=True)

with st.container(border=True):
    render_section_title("Brand Performance Comparison", "Revenue colored by average unit price")
    fig_br = px.bar(
        br_df, x="Brand", y="Revenue", color="Avg_Unit_Price",
        color_continuous_scale=["#99F6E4", THEME["teal"], THEME["navy"]],
        text=br_df["Revenue"].map(format_inr),
    )
    fig_br.update_traces(textposition="outside")
    fig_br.update_yaxes(range=[0, br_df["Revenue"].max() * 1.18])
    fig_br.update_xaxes(tickangle=-35)
    st.plotly_chart(apply_plotly_theme(fig_br, height=360), use_container_width=True)

p_col1, p_col2 = st.columns(2)
with p_col1:
    with st.container(border=True):
        render_section_title("Top 10 Products by Revenue")
        tp_s = top_p.sort_values("Revenue", ascending=True)
        fig_top = px.bar(
            tp_s, x="Revenue", y="Product_ID", orientation="h",
            text=tp_s["Revenue"].map(format_inr),
            color_discrete_sequence=[THEME["teal"]],
        )
        fig_top.update_traces(textposition="outside")
        fig_top.update_xaxes(range=[0, tp_s["Revenue"].max() * 1.24])
        st.plotly_chart(apply_plotly_theme(fig_top, height=345), use_container_width=True)

with p_col2:
    with st.container(border=True):
        render_section_title("Lowest 10 Products by Revenue")
        bp_s = bot_p.sort_values("Revenue", ascending=False)
        fig_bot = px.bar(
            bp_s, x="Revenue", y="Product_ID", orientation="h",
            text=bp_s["Revenue"].map(format_inr),
            color_discrete_sequence=[THEME["warning"]],
        )
        fig_bot.update_traces(textposition="outside")
        fig_bot.update_xaxes(range=[0, bp_s["Revenue"].max() * 1.24])
        st.plotly_chart(apply_plotly_theme(fig_bot, height=345), use_container_width=True)

st.caption(
    "Data quality advisory: Source `Product_ID` values appear across multiple categories, subcategories, and brands. "
    "Use Category + Subcategory + Brand views alongside `Product_ID` rankings for assortment decisions."
)

i_col1, i_col2 = st.columns([1, 1.35])
with i_col1:
    with st.container(border=True):
        render_section_title("Records by Stock Status")
        fig_inv_pie = px.pie(
            status_df, names="Stock_Status", values="Records", hole=0.55,
            color="Stock_Status",
            color_discrete_map={
                "Critical (<65)": THEME["danger"],
                "Low (65-99)": THEME["warning"],
                "Healthy (>=100)": THEME["success"],
            },
        )
        fig_inv_pie.update_traces(textposition="inside", textinfo="percent+label")
        fig_inv_pie.update_layout(showlegend=False)
        st.plotly_chart(apply_plotly_theme(fig_inv_pie, height=310), use_container_width=True)

with i_col2:
    with st.container(border=True):
        render_section_title("Low-Stock Exposure (<100 Units) by Category")
        ci_s = cat_inv.sort_values("Low_Stock_Pct", ascending=False)
        fig_inv_cat = px.bar(
            ci_s, x="Product_Category", y="Low_Stock_Pct",
            text=ci_s["Low_Stock_Pct"].map(lambda x: f"{x:.2f}%"),
            color_discrete_sequence=[THEME["navy"]],
            labels={"Low_Stock_Pct": "Low-Stock Records (%)"},
        )
        fig_inv_cat.update_traces(textposition="outside")
        fig_inv_cat.update_yaxes(range=[0, ci_s["Low_Stock_Pct"].max() * 1.24])
        st.plotly_chart(apply_plotly_theme(fig_inv_cat, height=310), use_container_width=True)
