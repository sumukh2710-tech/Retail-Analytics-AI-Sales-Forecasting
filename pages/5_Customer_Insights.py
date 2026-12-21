"""Page 5: Customer Insights — customer segments, payment modes, discount & purchase patterns."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import plotly.express as px
import streamlit as st

from src.config import CHART_PALETTE, THEME, format_inr
from src.ui_components import (
    apply_plotly_theme,
    render_kpi_card,
    render_section_title,
    setup_page,
)

_, df, _ = setup_page(
    "Customer Insights",
    "Returning vs New customer purchasing behavior, payment mode preferences, and promotional participation.",
    icon="👥",
    filter_key="cust",
)

if df.empty:
    st.warning("No records match your current filters.")
    st.stop()

cust_df = (
    df.groupby("Customer_Type", as_index=False)
    .agg(
        Revenue=("Revenue", "sum"),
        Units_Sold=("Units_Sold", "sum"),
        Records=("Revenue", "count"),
        Avg_Revenue=("Revenue", "mean"),
        Avg_Discount=("Discount_Percentage", "mean"),
        Avg_Units=("Units_Sold", "mean"),
    )
)
total_rev = cust_df["Revenue"].sum()
cust_df["Share_Pct"] = cust_df["Revenue"] / total_rev * 100.0 if total_rev else 0.0

pay_df = (
    df.groupby("Payment_Mode", as_index=False)
    .agg(Revenue=("Revenue", "sum"), Records=("Revenue", "count"), Avg_Revenue=("Revenue", "mean"))
    .sort_values("Revenue", ascending=False)
)
pay_df["Share_Pct"] = pay_df["Revenue"] / total_rev * 100.0 if total_rev else 0.0

ret_row = cust_df.loc[cust_df["Customer_Type"] == "Returning"]
new_row = cust_df.loc[cust_df["Customer_Type"] == "New"]

c1, c2, c3, c4 = st.columns(4)
with c1:
    val = f"{ret_row['Share_Pct'].iloc[0]:.2f}%" if not ret_row.empty else "0%"
    sub = format_inr(ret_row["Revenue"].iloc[0]) if not ret_row.empty else "No data"
    render_kpi_card("Returning Customer Share", val, sub, "teal", icon="🔁")
with c2:
    val = f"{new_row['Share_Pct'].iloc[0]:.2f}%" if not new_row.empty else "0%"
    sub = format_inr(new_row["Revenue"].iloc[0]) if not new_row.empty else "No data"
    render_kpi_card("New Customer Share", val, sub, "navy", icon="✨")
with c3:
    render_kpi_card("Top Payment Mode", pay_df.iloc[0]["Payment_Mode"], f"{pay_df.iloc[0]['Share_Pct']:.2f}% of revenue", "success", icon="💳")
with c4:
    render_kpi_card("Avg Discount Claimed", f"{df['Discount_Percentage'].mean():.2f}%", f"Promo adoption: {df['Promotion_Flag'].mean()*100:.2f}%", "warning", icon="🎟️")

col_l, col_r = st.columns(2)
with col_l:
    with st.container(border=True):
        render_section_title("Customer-Type Revenue Distribution")
        fig_c = px.pie(
            cust_df, names="Customer_Type", values="Revenue", hole=0.58,
            color_discrete_sequence=[THEME["navy"], THEME["teal"]],
        )
        fig_c.update_traces(textposition="inside", textinfo="percent+label")
        fig_c.update_layout(showlegend=False)
        st.plotly_chart(apply_plotly_theme(fig_c, height=325), use_container_width=True)

with col_r:
    with st.container(border=True):
        render_section_title("Payment-Mode Revenue Share")
        fig_p = px.bar(
            pay_df, x="Payment_Mode", y="Revenue", color="Payment_Mode",
            text=pay_df["Revenue"].map(format_inr),
            color_discrete_sequence=CHART_PALETTE,
        )
        fig_p.update_traces(textposition="outside", showlegend=False)
        fig_p.update_yaxes(range=[0, pay_df["Revenue"].max() * 1.18])
        st.plotly_chart(apply_plotly_theme(fig_p, height=325), use_container_width=True)

c_a, c_b = st.columns(2)
with c_a:
    with st.container(border=True):
        render_section_title("Revenue by Category & Customer Type")
        cat_cust = df.groupby(["Product_Category", "Customer_Type"], as_index=False)["Revenue"].sum()
        fig_cc = px.bar(
            cat_cust, x="Product_Category", y="Revenue", color="Customer_Type", barmode="group",
            color_discrete_sequence=[THEME["navy"], THEME["teal"]],
        )
        st.plotly_chart(apply_plotly_theme(fig_cc, height=325), use_container_width=True)

with c_b:
    with st.container(border=True):
        render_section_title("Payment Mode Mix by Customer Type")
        pay_cust = df.groupby(["Payment_Mode", "Customer_Type"], as_index=False).size().rename(columns={"size": "Records"})
        fig_pc = px.bar(
            pay_cust, x="Payment_Mode", y="Records", color="Customer_Type", barmode="stack",
            color_discrete_sequence=[THEME["navy"], THEME["teal"]],
        )
        st.plotly_chart(apply_plotly_theme(fig_pc, height=325), use_container_width=True)

with st.container(border=True):
    render_section_title("Monthly Revenue Trend by Customer Type")
    mon_cust = df.groupby(["Year_Month", "Customer_Type"], as_index=False)["Revenue"].sum().sort_values("Year_Month")
    fig_mc = px.line(
        mon_cust, x="Year_Month", y="Revenue", color="Customer_Type", markers=True,
        color_discrete_sequence=[THEME["navy"], THEME["teal"]],
    )
    fig_mc.update_xaxes(tickangle=-40)
    st.plotly_chart(apply_plotly_theme(fig_mc, height=325), use_container_width=True)

with st.container(border=True):
    render_section_title("Customer Segment Comparison Table")
    st.dataframe(
        cust_df.style.format({
            "Revenue": "₹{:,.0f}",
            "Units_Sold": "{:,}",
            "Records": "{:,}",
            "Avg_Revenue": "₹{:,.0f}",
            "Avg_Discount": "{:.2f}%",
            "Avg_Units": "{:.2f}",
            "Share_Pct": "{:.2f}%",
        }),
        use_container_width=True,
        hide_index=True,
    )
