"""Page 8: AI Business Insights — automated rule-based intelligence engine."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from src.business_insights import generate_business_insights
from src.export import dataframe_to_csv_bytes, insights_to_dataframe, object_to_json_bytes
from src.forecasting import load_saved_forecast_results
from src.store_segmentation import load_saved_segmentation
from src.ui_components import (
    render_insight_card,
    render_kpi_card,
    render_section_title,
    setup_page,
)

_, df, _ = setup_page(
    "AI Business Insights",
    "Zero-API automated intelligence engine separating Verified Calculated Facts from Strategic Recommendations.",
    icon="💡",
    filter_key="insights",
)

if df.empty:
    st.warning("No records match your current filters.")
    st.stop()

fc_saved = load_saved_forecast_results()
seg_saved = load_saved_segmentation()

insights = generate_business_insights(
    df,
    forecast_summary=fc_saved,
    segmentation_summary=seg_saved,
    save_json=False,
)

pos_cnt = sum(1 for i in insights if i["severity"] == "positive")
warn_cnt = sum(1 for i in insights if i["severity"] == "warning")
info_cnt = sum(1 for i in insights if i["severity"] == "info")

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Total Insights", str(len(insights)), "Live from active filters", "navy", icon="🧠")
with c2:
    render_kpi_card("Growth Drivers", str(pos_cnt), "Positive signals", "success", icon="✅")
with c3:
    render_kpi_card("Risks & Advisories", str(warn_cnt), "Discounts, stock & DQ", "warning", icon="⚠️")
with c4:
    render_kpi_card("Operational Findings", str(info_cnt), "Mix, region & tiers", "blue", icon="ℹ️")

categories = sorted({i["category"] for i in insights})
sel_cats = st.multiselect("Filter Insights by Business Domain", categories, default=[])
filtered_insights = [i for i in insights if not sel_cats or i["category"] in sel_cats]

render_section_title("Facts vs Strategic Recommendations", f"Showing {len(filtered_insights)} of {len(insights)} insights")

col_a, col_b = st.columns(2)
for idx, item in enumerate(filtered_insights):
    with (col_a if idx % 2 == 0 else col_b):
        render_insight_card(item)

with st.container(border=True):
    hd_l, dl1, dl2 = st.columns([2.2, 1, 1])
    with hd_l:
        render_section_title("Export Insights Report")
    with dl1:
        st.download_button(
            "Download CSV",
            data=dataframe_to_csv_bytes(insights_to_dataframe(filtered_insights)),
            file_name="retail_business_insights.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            "Download JSON",
            data=object_to_json_bytes(filtered_insights),
            file_name="retail_business_insights.json",
            mime="application/json",
            use_container_width=True,
        )
