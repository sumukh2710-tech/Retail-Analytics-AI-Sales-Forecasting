"""Shared enterprise BI styling, caching, sidebar filters, KPI cards, and Plotly theme helpers."""

from __future__ import annotations

from typing import Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import CHART_PALETTE, THEME, format_inr, format_number
from src.data_loader import load_cleaned_dataset
from src.sales_analytics import apply_filters


def inject_custom_css() -> None:
    """Apply clean, modern Navy & Teal Power BI-inspired CSS across all pages."""
    st.markdown(
        f"""
        <style>
        /* Global app typography & spacing */
        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1440px;
        }}

        /* Sidebar refinement */
        section[data-testid="stSidebar"] {{
            background-color: {THEME["navy"]};
            border-right: 1px solid #1E3A5F;
        }}
        section[data-testid="stSidebar"] * {{
            color: #F1F5F9 !important;
        }}
        section[data-testid="stSidebar"] input,
        section[data-testid="stSidebar"] div[data-baseweb="select"] > div {{
            background-color: #163354 !important;
            border-color: #2B4C73 !important;
            color: #F8FAFC !important;
        }}
        section[data-testid="stSidebar"] .stMultiSelect [data-baseweb="tag"] {{
            background-color: {THEME["teal"]} !important;
            color: #FFFFFF !important;
        }}
        section[data-testid="stSidebar"] button {{
            background-color: {THEME["teal"]} !important;
            color: #FFFFFF !important;
            border: 1px solid {THEME["teal_light"]} !important;
        }}
        section[data-testid="stSidebar"] button:hover {{
            background-color: {THEME["teal_light"]} !important;
        }}
        section[data-testid="stSidebar"] code {{
            background-color: #163354 !important;
            color: #5EEAD4 !important;
            border-radius: 4px;
            padding: 1px 4px;
        }}
        section[data-testid="stSidebar"] hr {{
            border-color: #27486D !important;
        }}

        /* Page header banner */
        .page-header {{
            background: linear-gradient(90deg, {THEME["navy"]} 0%, {THEME["navy_mid"]} 100%);
            padding: 1.25rem 1.6rem;
            border-radius: 12px;
            border-left: 5px solid {THEME["teal_light"]};
            margin-bottom: 1.25rem;
            color: #FFFFFF;
        }}
        .page-header h1 {{
            margin: 0;
            font-size: 1.65rem;
            font-weight: 700;
            letter-spacing: -0.01em;
            color: #FFFFFF !important;
        }}
        .page-header p {{
            margin: 0.35rem 0 0 0;
            font-size: 0.92rem;
            color: #CBD5E1;
        }}

        /* Enterprise KPI card */
        .kpi-card {{
            background: {THEME["card"]};
            border: 1px solid {THEME["border"]};
            border-top: 3px solid {THEME["teal"]};
            border-radius: 10px;
            padding: 0.95rem 1.1rem;
            box-shadow: 0 1px 3px rgba(15, 41, 66, 0.06);
            height: 100%;
            margin-bottom: 0.75rem;
        }}
        .kpi-card.navy {{
            border-top-color: {THEME["navy"]};
        }}
        .kpi-card.amber {{
            border-top-color: {THEME["amber"]};
        }}
        .kpi-card.emerald {{
            border-top-color: {THEME["emerald"]};
        }}
        .kpi-label {{
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {THEME["muted"]};
            margin-bottom: 0.35rem;
        }}
        .kpi-value {{
            font-size: 1.48rem;
            font-weight: 700;
            color: {THEME["navy"]};
            line-height: 1.2;
        }}
        .kpi-sub {{
            font-size: 0.76rem;
            color: {THEME["muted"]};
            margin-top: 0.3rem;
        }}

        /* Section headings */
        .section-title {{
            font-size: 1.05rem;
            font-weight: 700;
            color: {THEME["navy"]};
            margin: 1rem 0 0.55rem 0;
            padding-bottom: 0.25rem;
            border-bottom: 2px solid {THEME["border"]};
        }}

        /* Insight cards */
        .insight-card {{
            background: {THEME["card"]};
            border: 1px solid {THEME["border"]};
            border-left: 4px solid {THEME["teal"]};
            border-radius: 10px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 1px 2px rgba(15, 41, 66, 0.05);
        }}
        .insight-card.warning {{
            border-left-color: {THEME["amber"]};
        }}
        .insight-card.positive {{
            border-left-color: {THEME["emerald"]};
        }}
        .insight-card.info {{
            border-left-color: {THEME["indigo"]};
        }}
        .insight-badge {{
            display: inline-block;
            font-size: 0.7rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            padding: 0.16rem 0.5rem;
            border-radius: 999px;
            background: #E2E8F0;
            color: {THEME["navy"]};
            margin-bottom: 0.45rem;
        }}
        .insight-title {{
            font-size: 1rem;
            font-weight: 700;
            color: {THEME["navy"]};
            margin-bottom: 0.35rem;
        }}
        .insight-fact {{
            font-size: 0.88rem;
            color: {THEME["slate"]};
            margin-bottom: 0.4rem;
            line-height: 1.45;
        }}
        .insight-rec {{
            font-size: 0.86rem;
            color: {THEME["navy"]};
            background: #F0FDFA;
            border: 1px solid #99F6E4;
            border-radius: 6px;
            padding: 0.45rem 0.7rem;
            line-height: 1.4;
        }}

        /* Subtle footer note */
        .kpi-footnote {{
            font-size: 0.76rem;
            color: {THEME["muted"]};
            margin-top: 0.25rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(title: str, subtitle: str) -> None:
    """Render a consistent enterprise banner header."""
    st.markdown(
        f"""
        <div class="page-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str = "", accent: str = "teal") -> None:
    """Render a styled KPI card."""
    accent_class = accent if accent in ("teal", "navy", "amber", "emerald") else "teal"
    st.markdown(
        f"""
        <div class="kpi-card {accent_class}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_title(title: str) -> None:
    """Render a styled section subheader with bottom divider."""
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)


def render_insight_card(item: dict) -> None:
    """Render a single AI Business Insight card separating Fact vs Recommendation."""
    sev = item.get("severity", "info")
    st.markdown(
        f"""
        <div class="insight-card {sev}">
            <div class="insight-badge">{item.get('category', 'Insight')}</div>
            <div class="insight-title">{item.get('title', '')}</div>
            <div class="insight-fact"><strong>Calculated Fact:</strong> {item.get('fact', '')}</div>
            <div class="insight-rec"><strong>Recommendation:</strong> {item.get('recommendation', '')}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_plotly_theme(fig: go.Figure, height: int = 380, title: str | None = None) -> go.Figure:
    """Apply consistent light enterprise styling to all Plotly figures."""
    layout_kwargs = dict(
        template="plotly_white",
        height=height,
        font=dict(family="Inter, Segoe UI, Arial, sans-serif", color=THEME["slate"], size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        colorway=CHART_PALETTE,
        margin=dict(l=40, r=28, t=44 if title else 28, b=40),
        hoverlabel=dict(bgcolor=THEME["navy"], font_color="#FFFFFF", font_size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=11),
        ),
    )
    if title:
        layout_kwargs["title"] = dict(
            text=title,
            font=dict(size=14, color=THEME["navy"]),
            x=0.01,
            xanchor="left",
        )
    else:
        layout_kwargs["title"] = dict(text="")
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(showgrid=False, linecolor=THEME["border"])
    fig.update_yaxes(gridcolor="#EEF2F6", linecolor=THEME["border"], zeroline=False)
    return fig


@st.cache_data(show_spinner="Loading cleaned retail dataset...")
def get_cached_data() -> pd.DataFrame:
    """Cache the cleaned 73,000-row dataset across pages and filter updates."""
    return load_cleaned_dataset(auto_build=True)


def render_sidebar_filters(df: pd.DataFrame, key_prefix: str = "global") -> Tuple[pd.DataFrame, dict]:
    """Render shared interactive filters in the sidebar and return filtered DataFrame + metadata."""
    st.sidebar.markdown("### Retail Analytics Filters")
    st.sidebar.caption("Selections dynamically update KPIs, charts, and tables.")

    min_d = df["Date"].min().date()
    max_d = df["Date"].max().date()

    date_sel = st.sidebar.date_input(
        "Date Range",
        value=(min_d, max_d),
        min_value=min_d,
        max_value=max_d,
        key=f"{key_prefix}_date",
    )
    if isinstance(date_sel, tuple) and len(date_sel) == 2:
        date_range = date_sel
    else:
        date_range = (min_d, max_d)

    all_regions = sorted(df["Region"].unique().tolist())
    sel_regions = st.sidebar.multiselect("Region", all_regions, default=[], key=f"{key_prefix}_region")

    store_options_df = df if not sel_regions else df.loc[df["Region"].isin(sel_regions)]
    all_stores = sorted(store_options_df["Store_Location"].unique().tolist())
    sel_stores = st.sidebar.multiselect("Store Location", all_stores, default=[], key=f"{key_prefix}_store")

    all_cats = sorted(df["Product_Category"].unique().tolist())
    sel_cats = st.sidebar.multiselect("Product Category", all_cats, default=[], key=f"{key_prefix}_cat")

    brand_options_df = df if not sel_cats else df.loc[df["Product_Category"].isin(sel_cats)]
    all_brands = sorted(brand_options_df["Brand"].unique().tolist())
    sel_brands = st.sidebar.multiselect("Brand", all_brands, default=[], key=f"{key_prefix}_brand")

    all_custs = sorted(df["Customer_Type"].unique().tolist())
    sel_custs = st.sidebar.multiselect("Customer Type", all_custs, default=[], key=f"{key_prefix}_cust")

    filtered = apply_filters(
        df,
        date_range=date_range,
        stores=sel_stores,
        regions=sel_regions,
        categories=sel_cats,
        brands=sel_brands,
        customer_types=sel_custs,
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f"**Active Records:** {format_number(len(filtered), compact=False)} / {format_number(len(df), compact=False)}"
    )
    st.sidebar.markdown(f"**Filtered Revenue:** {format_inr(filtered['Revenue'].sum())}")
    st.sidebar.caption(f"Period: {date_range[0]} → {date_range[1]}")

    meta = {
        "date_range": date_range,
        "regions": sel_regions,
        "stores": sel_stores,
        "categories": sel_cats,
        "brands": sel_brands,
        "customer_types": sel_custs,
    }
    return filtered, meta


def setup_page(title: str, subtitle: str, icon: str = "📊", filter_key: str = "global") -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Standard page boilerplate: page config, CSS, data load, sidebar filters, and header."""
    st.set_page_config(
        page_title=f"{title} | Retail Analytics & AI Forecasting",
        page_icon=icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()
    raw_clean_df = get_cached_data()
    filtered_df, meta = render_sidebar_filters(raw_clean_df, key_prefix=filter_key)
    render_header(title, subtitle)
    return raw_clean_df, filtered_df, meta
