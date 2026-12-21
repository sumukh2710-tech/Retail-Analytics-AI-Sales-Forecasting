"""Page 6: AI-Powered Sales Forecasting — polished SaaS forecasting workspace."""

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
from src.export import dataframe_to_csv_bytes, forecast_dict_to_dataframe
from src.forecasting import (
    HAS_XGBOOST,
    load_saved_forecast_results,
    prepare_time_series,
    train_and_evaluate_models,
)
from src.model_evaluation import build_comparison_table
from src.ui_components import (
    apply_plotly_theme,
    get_cached_data,
    inject_custom_css,
    render_header,
    render_kpi_card,
    render_section_title,
    safe_set_page_config,
)

safe_set_page_config("AI Sales Forecasting | Retail Analytics Intelligence", icon="🔮")
inject_custom_css()

df = get_cached_data()

render_header(
    "AI Sales Forecasting",
    "Leak-free chronological evaluation comparing ARIMA, SARIMA, Exponential Smoothing, Random Forest, and XGBoost.",
    icon="🔮",
    badge_text=f"XGBoost: {'Active' if HAS_XGBOOST else 'Unavailable'} · 5 Models",
)


@st.cache_data(show_spinner="Training and evaluating forecasting models...")
def run_custom_forecast(scope_type: str, scope_value: str, freq: str, horizon: int) -> dict:
    series = prepare_time_series(df, freq=freq, scope_type=scope_type, scope_value=scope_value)
    res = train_and_evaluate_models(series, freq=freq, future_horizon=horizon)
    return {k: v for k, v in res.items() if k != "trained_objects"}


# Inline SaaS Control Toolbar inside clean card
with st.container(border=True):
    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.05, 1.15, 1.15, 1.05])
    with ctrl1:
        granularity = st.radio("Granularity", ["Daily", "Monthly"], horizontal=True, index=0)
        freq = "D" if granularity == "Daily" else "ME"
    with ctrl2:
        scope_type = st.selectbox("Forecast Scope", ["All Stores", "Region", "Store"])
    with ctrl3:
        scope_value = "All"
        if scope_type == "Region":
            scope_value = st.selectbox("Select Region", sorted(df["Region"].unique().tolist()))
        elif scope_type == "Store":
            scope_value = st.selectbox("Select Store", sorted(df["Store_Location"].unique().tolist()))
        else:
            st.selectbox("Selection", ["All 8 Stores Combined"], disabled=True)
    with ctrl4:
        if freq == "D":
            horizon = st.selectbox("Forecast Horizon", [30, 60, 90], index=2, format_func=lambda d: f"Next {d} Days")
        else:
            horizon = st.selectbox("Forecast Horizon", [3, 6, 12], index=0, format_func=lambda m: f"Next {m} Months")

saved = load_saved_forecast_results()
is_default_scope = scope_type == "All Stores"

if is_default_scope and saved is not None:
    result = saved.get("daily" if freq == "D" else "monthly")
    source_note = "Using pre-trained models saved via Joblib (`models/forecasting_models.joblib`). Switch Scope to run live."
else:
    mapped_scope = "All" if scope_type == "All Stores" else scope_type
    result = run_custom_forecast(mapped_scope, scope_value, freq, 90 if freq == "D" else max(horizon, 6))
    source_note = f"Live chronological model evaluation completed for {scope_type}: {scope_value}."

if result is None:
    st.error("Forecasting results are unavailable. Re-run `python scripts/run_pipeline.py` to generate saved artifacts.")
    st.stop()

best_model = result["best_model"]
comp_df = build_comparison_table(result["metrics"])
available_models = list(result["future_forecasts"].keys())

sel_col, note_col = st.columns([1.2, 2.2])
with sel_col:
    selected_model = st.selectbox(
        "Active Forecasting Model",
        available_models,
        index=available_models.index(best_model) if best_model in available_models else 0,
        format_func=lambda m: f"{m} (Best RMSE)" if m == best_model else m,
    )
with note_col:
    st.markdown(f"<div style='padding-top:1.95rem;font-size:0.82rem;color:{THEME['muted']};'>{source_note}</div>", unsafe_allow_html=True)

# KPI Row
sel_row = next((m for m in result["metrics"] if m["model"] == selected_model), {})
fc_sel = result["future_forecasts"][selected_model]
fc_means = fc_sel["mean"][:horizon]
fc_dates = result["future_dates"][:horizon]
fc_lowers = fc_sel["lower"][:horizon]
fc_uppers = fc_sel["upper"][:horizon]
proj_total = sum(fc_means)
proj_avg = proj_total / len(fc_means) if fc_means else 0.0
unit_label = "day" if freq == "D" else "mo"
h_label = f"{horizon} {'Days' if freq == 'D' else 'Months'}"

c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    render_kpi_card("Selected Model", selected_model, "Lowest holdout RMSE" if selected_model == best_model else "Manual comparison", "teal", icon="🤖")
with c2:
    render_kpi_card("Holdout RMSE", format_inr(sel_row.get("rmse")), f"MAE: {format_inr(sel_row.get('mae'))}", "navy", icon="📏")
with c3:
    mape_val = sel_row.get("mape_pct")
    render_kpi_card("Holdout MAPE", f"{mape_val:.2f}%" if mape_val is not None else "N/A", f"R²: {sel_row.get('r2')}", "warning", icon="🎯")
with c4:
    render_kpi_card(f"Projected ({h_label})", format_inr(proj_total), f"Avg: {format_inr(proj_avg)}/{unit_label}", "success", icon="🚀")
with c5:
    render_kpi_card("Train / Test Split", f"{result['train_size']} / {result['test_size']}", "Chronological (no leakage)", "blue", icon="🛡️")

# Main Forecast Chart Card
with st.container(border=True):
    render_section_title(
        f"Historical Actuals, Holdout Validation & {h_label} Forecast ({selected_model})",
        f"95% CI: {fc_sel.get('ci_method', 'Empirical')}",
    )
    show_tail = len(result["train_dates"]) if freq == "ME" else min(120, len(result["train_dates"]))
    train_dates_plot = result["train_dates"][-show_tail:]
    train_vals_plot = result["train_values"][-show_tail:]
    test_dates = result["test_dates"]
    test_actuals = result["test_actuals"]
    test_pred = result["test_predictions"].get(selected_model, [])

    fig_fc = go.Figure()
    fig_fc.add_trace(
        go.Scatter(x=train_dates_plot, y=train_vals_plot, name="Historical Train", line=dict(color="#94A3B8", width=1.6))
    )
    fig_fc.add_trace(
        go.Scatter(x=test_dates, y=test_actuals, name="Holdout Actual", line=dict(color=THEME["navy"], width=2.2))
    )
    if test_pred:
        fig_fc.add_trace(
            go.Scatter(
                x=test_dates, y=test_pred, name=f"Holdout Predicted ({selected_model})",
                line=dict(color=THEME["warning"], width=2.1, dash="dot"),
            )
        )
    fig_fc.add_trace(
        go.Scatter(
            x=fc_dates + fc_dates[::-1],
            y=fc_uppers + fc_lowers[::-1],
            fill="toself",
            fillcolor="rgba(13, 148, 136, 0.14)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name="95% Confidence Interval",
        )
    )
    fig_fc.add_trace(
        go.Scatter(
            x=fc_dates, y=fc_means, name=f"Future Forecast ({h_label})",
            line=dict(color=THEME["teal"], width=2.7),
        )
    )
    fig_fc.update_layout(yaxis_title="Revenue (INR)", xaxis_title="Date")
    st.plotly_chart(apply_plotly_theme(fig_fc, height=415), use_container_width=True)
    st.caption(
        f"Historical mean: {format_inr(result['baseline_stats']['hist_mean'])} · "
        f"Std dev: {format_inr(result['baseline_stats']['hist_std'])} · "
        f"CV: {result['baseline_stats']['hist_cv_pct']:.2f}%"
    )

# Model Comparison Row
col_l, col_r = st.columns([1.2, 1])
with col_l:
    with st.container(border=True):
        render_section_title("Model Evaluation Comparison", "Ranked by holdout RMSE")
        st.dataframe(
            comp_df.style.format({
                "MAE": lambda x: f"₹{x:,.0f}" if pd.notna(x) else "N/A",
                "RMSE": lambda x: f"₹{x:,.0f}" if pd.notna(x) else "N/A",
                "MAPE (%)": lambda x: f"{x:.2f}%" if pd.notna(x) else "N/A",
                "R²": lambda x: f"{x:.4f}" if pd.notna(x) else "N/A",
            }),
            use_container_width=True,
            hide_index=True,
        )

with col_r:
    with st.container(border=True):
        render_section_title("RMSE Comparison Across Models", "Lower is better")
        valid_comp = comp_df.dropna(subset=["RMSE"]).copy().sort_values("RMSE", ascending=True)
        fig_cmp = px.bar(
            valid_comp, x="RMSE", y="Model", orientation="h",
            color=[THEME["teal"] if m == best_model else THEME["navy"] for m in valid_comp["Model"]],
            color_discrete_map="identity",
            text=valid_comp["RMSE"].map(format_inr),
        )
        fig_cmp.update_traces(textposition="outside")
        fig_cmp.update_xaxes(range=[0, valid_comp["RMSE"].max() * 1.25])
        st.plotly_chart(apply_plotly_theme(fig_cmp, height=290), use_container_width=True)

with st.expander("Overlay All Models on Holdout Period", expanded=False):
    fig_all = go.Figure()
    fig_all.add_trace(go.Scatter(x=test_dates, y=test_actuals, name="Actual", line=dict(color=THEME["navy"], width=2.5)))
    for i, (m_name, preds) in enumerate(result["test_predictions"].items()):
        fig_all.add_trace(
            go.Scatter(
                x=test_dates, y=preds, name=m_name,
                line=dict(color=CHART_PALETTE[(i + 1) % len(CHART_PALETTE)], width=1.6, dash="dash"),
            )
        )
    st.plotly_chart(apply_plotly_theme(fig_all, height=340), use_container_width=True)

decomp = result.get("decomposition", {})
if decomp.get("available"):
    with st.container(border=True):
        render_section_title(f"Seasonal Decomposition (Additive, Period = {decomp['period']})")
        d_tab1, d_tab2, d_tab3 = st.tabs(["Trend", "Seasonality", "Residuals"])
        with d_tab1:
            ft = px.line(x=decomp["dates"], y=decomp["trend"], labels={"x": "Date", "y": "Trend (INR)"})
            ft.update_traces(line_color=THEME["navy"], line_width=2.2)
            st.plotly_chart(apply_plotly_theme(ft, height=270), use_container_width=True)
        with d_tab2:
            fs = px.line(
                x=decomp["dates"][-min(60, len(decomp["dates"])):],
                y=decomp["seasonal"][-min(60, len(decomp["dates"])):],
                labels={"x": "Date", "y": "Seasonal Component"},
            )
            fs.update_traces(line_color=THEME["teal"], line_width=2.0)
            st.plotly_chart(apply_plotly_theme(fs, height=270), use_container_width=True)
        with d_tab3:
            fr = px.bar(
                x=decomp["dates"][-min(90, len(decomp["dates"])):],
                y=decomp["residual"][-min(90, len(decomp["dates"])):],
                labels={"x": "Date", "y": "Residual"},
            )
            fr.update_traces(marker_color="#64748B")
            st.plotly_chart(apply_plotly_theme(fr, height=270), use_container_width=True)

with st.container(border=True):
    fc_export_df = forecast_dict_to_dataframe(result, selected_model).head(horizon)
    hd_l, hd_r = st.columns([3, 1])
    with hd_l:
        render_section_title(f"Forecast Output Table ({h_label})")
    with hd_r:
        st.download_button(
            label="Export Forecast CSV",
            data=dataframe_to_csv_bytes(fc_export_df),
            file_name=f"forecast_{selected_model.lower().replace(' ', '_')}_{horizon}{'d' if freq == 'D' else 'm'}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    st.dataframe(
        fc_export_df.style.format({
            "Forecast_Revenue": "₹{:,.2f}",
            "Lower_95_CI": "₹{:,.2f}",
            "Upper_95_CI": "₹{:,.2f}",
        }),
        use_container_width=True,
        hide_index=True,
    )
