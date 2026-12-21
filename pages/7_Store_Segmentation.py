"""Page 7: Store Segmentation — K-Means clustering, Elbow & Silhouette, segment playbooks."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import CHART_PALETTE, THEME, format_inr
from src.export import dataframe_to_csv_bytes, object_to_json_bytes
from src.store_segmentation import load_saved_segmentation, run_store_segmentation
from src.ui_components import (
    apply_plotly_theme,
    get_cached_data,
    inject_custom_css,
    render_header,
    render_kpi_card,
    render_section_title,
    safe_set_page_config,
)

safe_set_page_config("Store Segmentation | Retail Analytics Intelligence", icon="🎯")
inject_custom_css()

df = get_cached_data()

render_header(
    "K-Means Store Segmentation",
    "Cluster retail stores objectively across standardized revenue, units, ratings, sales frequency, discounts, and promo adoption.",
    icon="🎯",
    badge_text="StandardScaler · K-Means (n_init=25)",
)

saved = load_saved_segmentation()
default_k = saved["chosen_k"] if saved else 3

with st.container(border=True):
    sl_col, note_col = st.columns([1.2, 2.2])
    with sl_col:
        chosen_k = st.slider("Number of Clusters (k)", min_value=2, max_value=6, value=int(default_k), step=1)


@st.cache_data(show_spinner="Running K-Means segmentation...")
def cached_segmentation(k: int) -> dict:
    return run_store_segmentation(df, n_clusters=k, save_outputs=False)


seg = saved if (saved and chosen_k == saved["chosen_k"]) else cached_segmentation(chosen_k)
store_table = pd.DataFrame(seg["store_table"])
profiles = seg["cluster_profiles"]

with note_col:
    st.markdown(
        f"<div style='padding-top:1.15rem;font-size:0.84rem;color:{THEME['muted']};'>{seg['note']}</div>",
        unsafe_allow_html=True,
    )

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Stores Clustered", str(seg["n_stores"]), f"{len(seg['features_used'])} behavioral KPIs", "navy", icon="🏬")
with c2:
    render_kpi_card("Active Clusters (k)", str(seg["chosen_k"]), f"Best Silhouette k = {seg['best_silhouette_k']}", "teal", icon="🎯")
with c3:
    render_kpi_card("Silhouette Score", f"{seg['chosen_silhouette']:.4f}", "Higher = clearer separation", "success", icon="📐")
with c4:
    render_kpi_card("Top Segment", profiles[0]["Segment"], f"{profiles[0]['Store_Count']} store(s)", "blue", icon="🏆")

col_e, col_s = st.columns(2)
with col_e:
    with st.container(border=True):
        render_section_title("Elbow Method (Within-Cluster Inertia)")
        fig_el = go.Figure()
        fig_el.add_trace(
            go.Scatter(
                x=seg["k_values"], y=seg["inertias"], mode="lines+markers",
                line=dict(color=THEME["navy"], width=2.5),
                marker=dict(size=9, color=THEME["teal"]),
            )
        )
        fig_el.update_layout(xaxis_title="Number of Clusters (k)", yaxis_title="Inertia (SSE)")
        st.plotly_chart(apply_plotly_theme(fig_el, height=310), use_container_width=True)

with col_s:
    with st.container(border=True):
        render_section_title("Silhouette Score by Cluster Count")
        fig_sil = px.bar(
            x=[f"k={k}" for k in seg["k_values"]],
            y=seg["silhouettes"],
            text=[f"{v:.4f}" for v in seg["silhouettes"]],
            color=[THEME["teal"] if k == seg["chosen_k"] else THEME["navy"] for k in seg["k_values"]],
            color_discrete_map="identity",
            labels={"x": "Clusters", "y": "Silhouette Score"},
        )
        fig_sil.update_traces(textposition="outside")
        fig_sil.update_yaxes(range=[0, max(seg["silhouettes"]) * 1.22])
        st.plotly_chart(apply_plotly_theme(fig_sil, height=310), use_container_width=True)

col_l, col_r = st.columns([1.45, 1])
with col_l:
    with st.container(border=True):
        render_section_title("Store Segmentation Map (Units vs Total Revenue)")
        fig_sc = px.scatter(
            store_table, x="Total_Units_Sold", y="Total_Revenue",
            color="Segment", size="Avg_Store_Rating", text="Store_Location",
            color_discrete_sequence=CHART_PALETTE,
            hover_data=["Store_ID", "Region", "Avg_Discount", "Promo_Rate_Pct", "Sales_Frequency"],
            size_max=28,
        )
        fig_sc.update_traces(textposition="top center")
        st.plotly_chart(apply_plotly_theme(fig_sc, height=360), use_container_width=True)

with col_r:
    with st.container(border=True):
        render_section_title("Cluster Distribution")
        dist_df = store_table.groupby("Segment", as_index=False)["Store_ID"].count().rename(columns={"Store_ID": "Stores"})
        fig_dist = px.pie(dist_df, names="Segment", values="Stores", hole=0.58, color_discrete_sequence=CHART_PALETTE)
        fig_dist.update_traces(textposition="inside", textinfo="label+value")
        fig_dist.update_layout(showlegend=False)
        st.plotly_chart(apply_plotly_theme(fig_dist, height=360), use_container_width=True)

with st.container(border=True):
    render_section_title("Cluster Comparison Across Normalized KPIs", "0 = lowest cluster, 1 = highest")
    prof_df = pd.DataFrame(profiles)
    comp_metrics = ["Avg_Store_Revenue", "Avg_Units_Sold", "Avg_Store_Rating", "Avg_Discount", "Promo_Rate_Pct"]
    norm_rows = []
    for m in comp_metrics:
        vals = prof_df[m].astype(float)
        span = vals.max() - vals.min()
        scaled = (vals - vals.min()) / span if span > 0 else pd.Series([0.5] * len(vals))
        for seg_name, raw_v, sc_v in zip(prof_df["Segment"], vals, scaled):
            norm_rows.append({"Segment": seg_name, "Metric": m.replace("_", " "), "Normalized": float(sc_v), "Raw": float(raw_v)})
    fig_cmp = px.bar(
        pd.DataFrame(norm_rows), x="Metric", y="Normalized", color="Segment", barmode="group",
        hover_data=["Raw"], color_discrete_sequence=CHART_PALETTE,
    )
    st.plotly_chart(apply_plotly_theme(fig_cmp, height=325), use_container_width=True)

render_section_title("Segment Profiles & Actionable Recommendations")
for prof in profiles:
    with st.expander(f"{prof['Segment']} — {', '.join(prof['Stores'])} ({prof['Store_Count']} stores)", expanded=True):
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Avg Store Revenue", format_inr(prof["Avg_Store_Revenue"]))
        m2.metric("Avg Units Sold", f"{prof['Avg_Units_Sold']:,.0f}")
        m3.metric("Avg Rating", f"{prof['Avg_Store_Rating']:.3f} ★")
        m4.metric("Avg Discount", f"{prof['Avg_Discount']:.2f}%")
        st.markdown("**Tailored Recommendations:**")
        for rec in prof["Recommendations"]:
            st.markdown(f"- {rec}")

with st.container(border=True):
    hd_l, hd_r1, hd_r2 = st.columns([2.2, 1, 1])
    with hd_l:
        render_section_title("Store Segmentation Assignment Table")
    with hd_r1:
        st.download_button(
            "Export CSV",
            data=dataframe_to_csv_bytes(store_table),
            file_name=f"store_segmentation_k{seg['chosen_k']}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with hd_r2:
        st.download_button(
            "Export JSON",
            data=object_to_json_bytes(seg),
            file_name=f"store_segmentation_k{seg['chosen_k']}.json",
            mime="application/json",
            use_container_width=True,
        )

    st.dataframe(
        store_table.style.format({
            "Total_Revenue": "₹{:,.0f}",
            "Total_Units_Sold": "{:,}",
            "Avg_Revenue": "₹{:,.0f}",
            "Avg_Store_Rating": "{:.3f}",
            "Sales_Frequency": "{:,}",
            "Avg_Discount": "{:.2f}%",
            "Promo_Rate_Pct": "{:.2f}%",
            "Avg_Stock": "{:.1f}",
            "Returning_Pct": "{:.2f}%",
        }),
        use_container_width=True,
        hide_index=True,
    )
