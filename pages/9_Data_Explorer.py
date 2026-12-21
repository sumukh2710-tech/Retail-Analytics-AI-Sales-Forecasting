"""Page 9: Data Explorer — cleaned dataset browser, search, DQ report, summary stats, and exports."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src.config import DATA_QUALITY_REPORT_PATH, PREPROCESSING_SUMMARY_PATH
from src.export import dataframe_to_csv_bytes, object_to_json_bytes
from src.ui_components import render_kpi_card, render_section_title, setup_page

full_df, df, _ = setup_page(
    "Data Explorer",
    "Browse, search, slice, validate, and export the cleaned retail dataset, summary statistics, and automated quality reports.",
    icon="🗄️",
    filter_key="explorer",
)

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Filtered Rows", f"{len(df):,}", f"of {len(full_df):,} total", "teal", icon="📋")
with c2:
    render_kpi_card("Columns", str(len(df.columns)), "19 raw + 20 engineered", "navy", icon="🧱")
with c3:
    render_kpi_card("Missing Values", str(int(df.isna().sum().sum())), "Post-preprocessing", "success", icon="✅")
with c4:
    mem_mb = df.memory_usage(deep=True).sum() / (1024 ** 2)
    render_kpi_card("Slice Memory", f"{mem_mb:.2f} MB", "Optimized dtypes", "blue", icon="💾")

with st.container(border=True):
    tab_data, tab_stats, tab_dq, tab_prep = st.tabs(
        ["Cleaned Dataset Viewer", "Summary Statistics", "Data Quality Report", "Preprocessing Summary"]
    )

    with tab_data:
        col_s, col_r = st.columns([2.2, 1])
        with col_s:
            query = st.text_input("Search across Store, Product ID, Category, Subcategory, Brand, or Payment Mode", "")
        with col_r:
            max_rows = st.selectbox("Rows to Display", [100, 250, 500, 1000], index=1)

        default_cols = [
            "Date", "Store_ID", "Store_Location", "Region", "Product_ID",
            "Product_Category", "Product_Subcategory", "Brand", "Unit_Price",
            "Units_Sold", "Total_Sales", "Discount_Percentage", "Revenue",
            "Customer_Type", "Payment_Mode", "Promotion_Applied", "Stock_On_Hand", "Store_Rating",
        ]
        selected_cols = st.multiselect(
            "Select Columns to View & Export",
            options=list(df.columns),
            default=[c for c in default_cols if c in df.columns],
        )

        view_df = df
        if query.strip():
            q = query.strip().lower()
            search_cols = [c for c in ["Store_ID", "Store_Location", "Region", "Product_ID", "Product_Category", "Product_Subcategory", "Brand", "Payment_Mode"] if c in df.columns]
            mask = pd.Series(False, index=df.index)
            for c in search_cols:
                mask |= df[c].astype(str).str.lower().str.contains(q, na=False)
            view_df = df.loc[mask]

        export_cols = selected_cols if selected_cols else list(df.columns)
        st.caption(f"Showing first {min(max_rows, len(view_df)):,} of {len(view_df):,} matching records.")
        st.dataframe(view_df[export_cols].head(max_rows), use_container_width=True, hide_index=True)

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                f"Download Filtered CSV ({len(view_df):,} rows)",
                data=dataframe_to_csv_bytes(view_df[export_cols]),
                file_name="cleaned_retail_sales_filtered.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with dl2:
            st.download_button(
                "Download Sample JSON (1,000 rows)",
                data=object_to_json_bytes(view_df[export_cols].head(1000).to_dict(orient="records")),
                file_name="cleaned_retail_sales_sample.json",
                mime="application/json",
                use_container_width=True,
            )

    with tab_stats:
        render_section_title("Numeric Column Summary Statistics")
        num_cols = df.select_dtypes(include=["number"]).columns.tolist()
        desc_df = df[num_cols].describe().T
        desc_df["missing"] = df[num_cols].isna().sum()
        st.dataframe(desc_df.style.format("{:,.2f}"), use_container_width=True)

        render_section_title("Categorical Column Cardinality")
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        cat_info = pd.DataFrame(
            {
                "Column": cat_cols,
                "Unique Values": [int(df[c].nunique()) for c in cat_cols],
                "Top Value": [str(df[c].mode().iloc[0]) if not df[c].mode().empty else "" for c in cat_cols],
                "Missing": [int(df[c].isna().sum()) for c in cat_cols],
            }
        )
        st.dataframe(cat_info, use_container_width=True, hide_index=True)

    with tab_dq:
        render_section_title("Automated Data Quality Report")
        if DATA_QUALITY_REPORT_PATH.exists():
            dq = json.loads(DATA_QUALITY_REPORT_PATH.read_text(encoding="utf-8"))
            st.download_button(
                "Download Data Quality Report JSON",
                data=object_to_json_bytes(dq),
                file_name="data_quality_report.json",
                mime="application/json",
            )
            st.json(dq)
        else:
            st.info("Data quality report not yet generated. Run the preprocessing pipeline.")

    with tab_prep:
        if PREPROCESSING_SUMMARY_PATH.exists():
            md_text = PREPROCESSING_SUMMARY_PATH.read_text(encoding="utf-8")
            st.markdown(md_text)
            st.download_button(
                "Download Preprocessing Summary (.md)",
                data=md_text.encode("utf-8"),
                file_name="preprocessing_summary.md",
                mime="text/markdown",
            )
        else:
            st.info("Preprocessing summary markdown not yet generated.")
