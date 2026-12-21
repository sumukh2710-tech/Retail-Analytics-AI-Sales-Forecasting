"""Reusable SaaS UI design system, sidebar branding, KPI cards, Plotly theme, and filters."""

from __future__ import annotations

from typing import Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit.errors import StreamlitAPIException

from src.config import CHART_PALETTE, THEME, format_inr, format_number
from src.data_loader import load_cleaned_dataset
from src.sales_analytics import apply_filters

BRAND_NAME = "RETAIL ANALYTICS"
BRAND_SUB = "INTELLIGENCE"
BRAND_TAGLINE = "Smarter Insights. Better Decisions. Stronger Retail Performance."

LOGO_SVG = """
<svg width="34" height="34" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg">
  <rect width="36" height="36" rx="9" fill="#172B4D"/>
  <rect x="8" y="19" width="4.5" height="9" rx="1.5" fill="#14B8A6"/>
  <rect x="15.75" y="14" width="4.5" height="14" rx="1.5" fill="#3B82F6"/>
  <rect x="23.5" y="9" width="4.5" height="19" rx="1.5" fill="#0D9488"/>
  <path d="M9 15.5L16.5 10.5L22.5 12.5L27 7.5" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
</svg>
"""

ACCENT_STYLES = {
    "teal": ("#0D9488", "#F0FDFA", "#0F766E"),
    "navy": ("#172B4D", "#EFF3F8", "#172B4D"),
    "blue": ("#3B82F6", "#EFF6FF", "#1D4ED8"),
    "emerald": ("#16A34A", "#F0FDF4", "#15803D"),
    "success": ("#16A34A", "#F0FDF4", "#15803D"),
    "amber": ("#F59E0B", "#FFFBEB", "#B45309"),
    "warning": ("#F59E0B", "#FFFBEB", "#B45309"),
    "danger": ("#DC2626", "#FEF2F2", "#B91C1C"),
}


def safe_set_page_config(title: str, icon: str = "📊") -> None:
    """Call st.set_page_config safely whether run standalone or via st.navigation."""
    try:
        st.set_page_config(
            page_title=title,
            page_icon=icon,
            layout="wide",
            initial_sidebar_state="expanded",
        )
    except StreamlitAPIException:
        # Already configured by app.py navigation router
        pass


def inject_custom_css() -> None:
    """Apply clean, modern SaaS Light Theme CSS inspired by Linear, Stripe, and Power BI."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            color: {THEME["text"]};
        }}

        /* Main canvas */
        [data-testid="stAppViewContainer"],
        .main {{
            background-color: {THEME["bg"]};
        }}
        .block-container {{
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            padding-left: 2rem;
            padding-right: 2rem;
            max-width: 1460px;
        }}

        /* Crisp white SaaS sidebar */
        section[data-testid="stSidebar"] {{
            background-color: #FFFFFF;
            border-right: 1px solid {THEME["border"]};
        }}
        section[data-testid="stSidebar"] > div {{
            padding-top: 1rem;
        }}
        section[data-testid="stSidebar"] [data-testid="stSidebarNav"] {{
            padding-top: 0.25rem;
        }}
        /* Section labels inside st.navigation */
        section[data-testid="stSidebar"] [data-testid="stNavSectionHeader"] {{
            font-size: 0.68rem !important;
            font-weight: 700 !important;
            text-transform: uppercase !important;
            letter-spacing: 0.08em !important;
            color: {THEME["muted"]} !important;
            margin-top: 0.65rem !important;
            margin-bottom: 0.2rem !important;
        }}
        /* Nav items */
        section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] {{
            border-radius: 8px;
            margin: 2px 0;
            padding: 0.42rem 0.65rem;
            font-size: 0.87rem;
            font-weight: 500;
            color: {THEME["slate"]} !important;
            transition: background-color 0.15s ease, color 0.15s ease;
        }}
        section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"]:hover {{
            background-color: #F1F5F9 !important;
            color: {THEME["navy"]} !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"][aria-current="page"] {{
            background-color: rgba(13, 148, 136, 0.10) !important;
            color: {THEME["teal"]} !important;
            font-weight: 600 !important;
            border-left: 3px solid {THEME["teal"]};
            border-radius: 0 8px 8px 0;
        }}
        section[data-testid="stSidebar"] hr {{
            border-color: {THEME["border"]};
            margin: 0.85rem 0;
        }}
        section[data-testid="stSidebar"] code {{
            background-color: #F1F5F9;
            color: {THEME["navy"]};
            border: 1px solid {THEME["border"]};
            border-radius: 4px;
            padding: 1px 5px;
            font-size: 0.78rem;
        }}
        section[data-testid="stSidebar"] button[kind="secondary"] {{
            background-color: #FFFFFF;
            color: {THEME["navy"]};
            border: 1px solid {THEME["border"]};
            border-radius: 8px;
            font-weight: 600;
            transition: all 0.15s ease;
        }}
        section[data-testid="stSidebar"] button[kind="secondary"]:hover {{
            border-color: {THEME["teal"]};
            color: {THEME["teal"]};
            background-color: #F0FDFA;
        }}

        /* Brand block in sidebar */
        .brand-box {{
            display: flex;
            align-items: center;
            gap: 0.65rem;
            padding: 0.25rem 0.25rem 0.75rem 0.25rem;
            border-bottom: 1px solid {THEME["border"]};
            margin-bottom: 0.5rem;
        }}
        .brand-title {{
            font-size: 0.82rem;
            font-weight: 800;
            letter-spacing: 0.04em;
            color: {THEME["navy"]};
            line-height: 1.15;
        }}
        .brand-sub {{
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            color: {THEME["teal"]};
        }}

        /* Sidebar filter summary pill */
        .filter-summary {{
            background: #F8FAFC;
            border: 1px solid {THEME["border"]};
            border-radius: 10px;
            padding: 0.7rem 0.85rem;
            margin-top: 0.75rem;
            font-size: 0.80rem;
            color: {THEME["slate"]};
        }}
        .filter-summary strong {{
            color: {THEME["navy"]};
        }}

        /* Modern clean SaaS page header */
        .page-header {{
            background: #FFFFFF;
            border: 1px solid {THEME["border"]};
            border-radius: 14px;
            padding: 1.2rem 1.5rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 1px 2px rgba(23, 43, 77, 0.04);
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
            flex-wrap: wrap;
        }}
        .page-header-left {{
            display: flex;
            align-items: center;
            gap: 0.9rem;
        }}
        .page-header-icon {{
            width: 44px;
            height: 44px;
            border-radius: 11px;
            background: linear-gradient(135deg, rgba(13,148,136,0.14), rgba(59,130,246,0.12));
            border: 1px solid rgba(13,148,136,0.22);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.3rem;
            flex-shrink: 0;
        }}
        .page-header h1 {{
            margin: 0 !important;
            padding: 0 !important;
            font-size: 1.48rem !important;
            font-weight: 700 !important;
            letter-spacing: -0.02em;
            color: {THEME["navy"]} !important;
            line-height: 1.2;
        }}
        .page-header p {{
            margin: 0.22rem 0 0 0;
            font-size: 0.88rem;
            color: {THEME["muted"]};
            line-height: 1.4;
        }}
        .header-pill {{
            background: #F0FDFA;
            border: 1px solid #99F6E4;
            color: #0F766E;
            font-size: 0.76rem;
            font-weight: 600;
            padding: 0.36rem 0.75rem;
            border-radius: 999px;
            white-space: nowrap;
        }}

        /* Modern KPI card with subtle hover lift */
        .kpi-card {{
            background: #FFFFFF;
            border: 1px solid {THEME["border"]};
            border-radius: 12px;
            padding: 1rem 1.15rem;
            box-shadow: 0 1px 2px rgba(23, 43, 77, 0.04);
            height: 100%;
            min-height: 116px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            margin-bottom: 0.75rem;
            transition: transform 0.16s ease, box-shadow 0.16s ease, border-color 0.16s ease;
        }}
        .kpi-card:hover {{
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(23, 43, 77, 0.08);
            border-color: #CBD5E1;
        }}
        .kpi-top {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
            margin-bottom: 0.45rem;
        }}
        .kpi-label {{
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {THEME["muted"]};
        }}
        .kpi-icon-badge {{
            width: 30px;
            height: 30px;
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0.95rem;
            flex-shrink: 0;
        }}
        .kpi-value {{
            font-size: 1.52rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: {THEME["navy"]};
            font-variant-numeric: tabular-nums;
            line-height: 1.2;
        }}
        .kpi-footer {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.4rem;
            margin-top: 0.4rem;
            flex-wrap: wrap;
        }}
        .kpi-sub {{
            font-size: 0.75rem;
            color: {THEME["muted"]};
        }}
        .kpi-delta {{
            font-size: 0.70rem;
            font-weight: 700;
            padding: 0.12rem 0.45rem;
            border-radius: 999px;
            white-space: nowrap;
        }}
        .kpi-delta.up {{
            background: #F0FDF4;
            color: #15803D;
        }}
        .kpi-delta.down {{
            background: #FEF2F2;
            color: #B91C1C;
        }}
        .kpi-delta.neutral {{
            background: #F1F5F9;
            color: {THEME["slate"]};
        }}

        /* Section headers */
        .section-title {{
            font-size: 0.98rem;
            font-weight: 700;
            color: {THEME["navy"]};
            letter-spacing: -0.01em;
            margin: 0.55rem 0 0.45rem 0;
            padding-bottom: 0.35rem;
            border-bottom: 1px solid {THEME["border"]};
            display: flex;
            justify-content: space-between;
            align-items: baseline;
        }}
        .section-sub {{
            font-size: 0.76rem;
            font-weight: 500;
            color: {THEME["muted"]};
        }}

        /* Bordered white containers (chart cards) */
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background: #FFFFFF;
            border: 1px solid {THEME["border"]} !important;
            border-radius: 12px !important;
            box-shadow: 0 1px 2px rgba(23, 43, 77, 0.03);
            padding: 0.85rem 1rem 0.6rem 1rem !important;
        }}

        /* Modern tabs */
        button[data-baseweb="tab"] {{
            font-size: 0.86rem;
            font-weight: 600;
            color: {THEME["muted"]};
            padding: 0.55rem 0.95rem;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: {THEME["teal"]} !important;
        }}

        /* Download & action buttons */
        div[data-testid="stDownloadButton"] button {{
            background-color: #FFFFFF;
            color: {THEME["navy"]};
            border: 1px solid {THEME["border"]};
            border-radius: 8px;
            font-weight: 600;
            font-size: 0.84rem;
            transition: all 0.15s ease;
        }}
        div[data-testid="stDownloadButton"] button:hover {{
            border-color: {THEME["teal"]};
            color: {THEME["teal"]};
            background-color: #F0FDFA;
        }}

        /* Insight cards */
        .insight-card {{
            background: #FFFFFF;
            border: 1px solid {THEME["border"]};
            border-radius: 12px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 1px 2px rgba(23, 43, 77, 0.04);
            transition: border-color 0.15s ease, box-shadow 0.15s ease;
        }}
        .insight-card:hover {{
            border-color: #CBD5E1;
            box-shadow: 0 6px 16px rgba(23, 43, 77, 0.06);
        }}
        .insight-card.positive {{ border-left: 4px solid {THEME["success"]}; }}
        .insight-card.warning  {{ border-left: 4px solid {THEME["warning"]}; }}
        .insight-card.info     {{ border-left: 4px solid {THEME["blue"]}; }}
        .insight-card.danger   {{ border-left: 4px solid {THEME["danger"]}; }}
        .insight-badge {{
            display: inline-block;
            font-size: 0.68rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            padding: 0.16rem 0.55rem;
            border-radius: 999px;
            background: #F1F5F9;
            color: {THEME["navy"]};
            margin-bottom: 0.45rem;
        }}
        .insight-badge.positive {{ background: #F0FDF4; color: #15803D; }}
        .insight-badge.warning  {{ background: #FFFBEB; color: #B45309; }}
        .insight-badge.info     {{ background: #EFF6FF; color: #1D4ED8; }}
        .insight-title {{
            font-size: 0.98rem;
            font-weight: 700;
            color: {THEME["navy"]};
            margin-bottom: 0.35rem;
        }}
        .insight-fact {{
            font-size: 0.86rem;
            color: {THEME["slate"]};
            margin-bottom: 0.48rem;
            line-height: 1.5;
        }}
        .insight-rec {{
            font-size: 0.84rem;
            color: {THEME["navy"]};
            background: #F0FDFA;
            border: 1px solid #CCFBF1;
            border-radius: 8px;
            padding: 0.5rem 0.75rem;
            line-height: 1.45;
        }}

        /* Footnote */
        .kpi-footnote {{
            font-size: 0.75rem;
            color: {THEME["muted"]};
            margin-top: 0.4rem;
        }}

        /* Expanders */
        details[data-testid="stExpander"] {{
            background: #FFFFFF;
            border: 1px solid {THEME["border"]};
            border-radius: 10px;
        }}

        /* Responsive tweaks for tablets/mobile */
        @media (max-width: 768px) {{
            .block-container {{
                padding-left: 0.9rem;
                padding-right: 0.9rem;
                padding-top: 0.9rem;
            }}
            .page-header {{
                padding: 0.95rem 1.05rem;
            }}
            .page-header h1 {{
                font-size: 1.2rem !important;
            }}
            .kpi-value {{
                font-size: 1.25rem;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_brand() -> None:
    """Render the custom SVG brand identity block at the top of the white sidebar."""
    svg_compact = " ".join(line.strip() for line in LOGO_SVG.strip().splitlines())
    html = (
        f'<div class="brand-box">'
        f'<div style="flex-shrink:0;">{svg_compact}</div>'
        f'<div><div class="brand-title">{BRAND_NAME}</div><div class="brand-sub">{BRAND_SUB}</div></div>'
        f'</div>'
    )
    st.sidebar.markdown(html, unsafe_allow_html=True)


def render_header(
    title: str,
    subtitle: str,
    icon: str = "📊",
    badge_text: Optional[str] = None,
) -> None:
    """Render a clean, modern SaaS page header card with optional right-side status pill."""
    badge_html = f'<div class="header-pill">{badge_text}</div>' if badge_text else ""
    html = (
        f'<div class="page-header">'
        f'<div class="page-header-left"><div class="page-header-icon">{icon}</div>'
        f'<div><h1>{title}</h1><p>{subtitle}</p></div></div>'
        f'{badge_html}'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_kpi_card(
    label: str,
    value: str,
    sub: str = "",
    accent: str = "teal",
    icon: str = "",
    delta: Optional[str] = None,
    delta_type: str = "neutral",
) -> None:
    """Render a modern white SaaS KPI card with optional icon badge and comparison pill."""
    color, soft_bg, _ = ACCENT_STYLES.get(accent, ACCENT_STYLES["teal"])
    icon_html = (
        f'<div class="kpi-icon-badge" style="background:{soft_bg}; color:{color};">{icon}</div>'
        if icon
        else ""
    )
    delta_cls = delta_type if delta_type in ("up", "down", "neutral") else "neutral"
    delta_html = f'<span class="kpi-delta {delta_cls}">{delta}</span>' if delta else ""
    html = (
        f'<div class="kpi-card" style="border-top: 3px solid {color};">'
        f'<div><div class="kpi-top"><div class="kpi-label">{label}</div>{icon_html}</div>'
        f'<div class="kpi-value">{value}</div></div>'
        f'<div class="kpi-footer"><span class="kpi-sub">{sub}</span>{delta_html}</div>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_section_title(title: str, subtitle: str = "") -> None:
    """Render a clean section header with optional right-aligned subtitle."""
    sub_html = f'<span class="section-sub">{subtitle}</span>' if subtitle else ""
    st.markdown(
        f'<div class="section-title"><span>{title}</span>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def render_insight_card(item: dict) -> None:
    """Render a structured AI Business Insight card separating Fact vs Recommendation."""
    sev = item.get("severity", "info")
    sev_cls = sev if sev in ("positive", "warning", "info", "danger") else "info"
    html = (
        f'<div class="insight-card {sev_cls}">'
        f'<div class="insight-badge {sev_cls}">{item.get("category", "Insight")}</div>'
        f'<div class="insight-title">{item.get("title", "")}</div>'
        f'<div class="insight-fact"><strong>Calculated Fact:</strong> {item.get("fact", "")}</div>'
        f'<div class="insight-rec"><strong>Recommendation:</strong> {item.get("recommendation", "")}</div>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def apply_plotly_theme(fig: go.Figure, height: int = 360, title: str | None = None) -> go.Figure:
    """Apply consistent SaaS light theme to all Plotly figures (zero 'undefined' titles)."""
    layout_kwargs = dict(
        template="plotly_white",
        height=height,
        font=dict(family="Inter, -apple-system, Segoe UI, Arial, sans-serif", color=THEME["slate"], size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        colorway=CHART_PALETTE,
        margin=dict(l=38, r=32, t=42 if title else 28, b=38),
        hoverlabel=dict(bgcolor=THEME["navy"], font_color="#FFFFFF", font_size=12, bordercolor=THEME["navy"]),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=11, color=THEME["muted"]),
        ),
    )
    if title:
        layout_kwargs["title"] = dict(
            text=title,
            font=dict(size=13.5, color=THEME["navy"], weight=700),
            x=0.01,
            xanchor="left",
        )
    else:
        layout_kwargs["title"] = dict(text="")
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        showgrid=False,
        linecolor=THEME["border"],
        tickfont=dict(size=11, color=THEME["muted"]),
        title_font=dict(size=11.5, color=THEME["slate"]),
    )
    fig.update_yaxes(
        gridcolor="#EEF2F6",
        linecolor="rgba(0,0,0,0)",
        zeroline=False,
        tickfont=dict(size=11, color=THEME["muted"]),
        title_font=dict(size=11.5, color=THEME["slate"]),
    )
    return fig


@st.cache_data(show_spinner="Loading retail dataset...")
def get_cached_data() -> pd.DataFrame:
    """Cache the cleaned 73,000-row dataset across pages and filter updates."""
    return load_cleaned_dataset(auto_build=True)


def render_sidebar_filters(df: pd.DataFrame, key_prefix: str = "global") -> Tuple[pd.DataFrame, dict]:
    """Render clean global filters inside the sidebar and return filtered DataFrame + metadata."""
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f'<div style="font-size:0.70rem;font-weight:700;text-transform:uppercase;letter-spacing:0.08em;color:{THEME["muted"]};margin-bottom:0.45rem;">Filters</div>',
        unsafe_allow_html=True,
    )

    min_d = df["Date"].min().date()
    max_d = df["Date"].max().date()

    date_sel = st.sidebar.date_input(
        "Date Range",
        value=(min_d, max_d),
        min_value=min_d,
        max_value=max_d,
        key=f"{key_prefix}_date",
    )
    date_range = date_sel if isinstance(date_sel, tuple) and len(date_sel) == 2 else (min_d, max_d)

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

    st.sidebar.markdown(
        f"""
        <div class="filter-summary">
            <div><strong>Active Rows:</strong> {format_number(len(filtered), compact=False)} / {format_number(len(df), compact=False)}</div>
            <div style="margin-top:0.2rem;"><strong>Filtered Revenue:</strong> {format_inr(filtered['Revenue'].sum())}</div>
            <div style="margin-top:0.2rem;font-size:0.72rem;color:{THEME['muted']};">{date_range[0]} → {date_range[1]}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.sidebar.button("Refresh Data Cache", key=f"{key_prefix}_refresh", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    meta = {
        "date_range": date_range,
        "regions": sel_regions,
        "stores": sel_stores,
        "categories": sel_cats,
        "brands": sel_brands,
        "customer_types": sel_custs,
    }
    return filtered, meta


def setup_page(
    title: str,
    subtitle: str,
    icon: str = "📊",
    filter_key: str = "global",
    show_filters: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Standard SaaS page boilerplate safe for both standalone runs and st.navigation."""
    safe_set_page_config(f"{title} | Retail Analytics Intelligence", icon=icon)
    inject_custom_css()
    raw_clean_df = get_cached_data()

    if show_filters:
        filtered_df, meta = render_sidebar_filters(raw_clean_df, key_prefix=filter_key)
    else:
        filtered_df, meta = raw_clean_df, {}

    last_date = raw_clean_df["Date"].max().strftime("%b %d, %Y") if not raw_clean_df.empty else "N/A"
    badge = f"Data through {last_date} · {len(filtered_df):,} rows"
    render_header(title, subtitle, icon=icon, badge_text=badge)
    return raw_clean_df, filtered_df, meta
