"""End-to-end pipeline: preprocessing, EDA, forecasting, segmentation, insights, and charts."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.business_insights import generate_business_insights
from src.config import ASSETS_DIR, THEME, ensure_directories, format_inr
from src.eda import run_full_eda
from src.forecasting import (
    HAS_XGBOOST,
    prepare_time_series,
    save_forecast_artifacts,
    train_and_evaluate_models,
)
from src.preprocessing import run_preprocessing_pipeline
from src.sales_analytics import category_performance, monthly_sales_trend, store_performance
from src.store_segmentation import run_store_segmentation


def generate_static_charts(df: pd.DataFrame, daily_fc: dict, seg: dict) -> None:
    """Save clean publication-grade charts to assets/ for README documentation."""
    ensure_directories()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })

    # 1. Monthly Revenue Trend
    mon = monthly_sales_trend(df)
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.plot(mon["Year_Month"], mon["Revenue"] / 1e7, marker="o", color=THEME["teal"], linewidth=2.4, markersize=5)
    ax.fill_between(range(len(mon)), mon["Revenue"] / 1e7, alpha=0.12, color=THEME["teal"])
    ax.set_title("Monthly Retail Revenue Trend (Jan 2023 – Dec 2024)", fontsize=13, fontweight="bold", color=THEME["navy"], pad=12)
    ax.set_ylabel("Revenue (₹ Crore)", fontsize=10, color=THEME["slate"])
    ax.set_xticks(range(len(mon)))
    ax.set_xticklabels(mon["Year_Month"], rotation=45, ha="right", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(ASSETS_DIR / "monthly_revenue_trend.png", dpi=160)
    plt.close(fig)

    # 2. Category & Store Performance
    cat = category_performance(df).sort_values("Revenue", ascending=True)
    st_df = store_performance(df).sort_values("Revenue", ascending=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    bars1 = ax1.barh(cat["Product_Category"], cat["Revenue"] / 1e7, color=THEME["navy"])
    ax1.set_title("Revenue by Product Category (₹ Cr)", fontsize=11, fontweight="bold", color=THEME["navy"])
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    for b in bars1:
        ax1.text(b.get_width() + 5, b.get_y() + b.get_height() / 2, f"₹{b.get_width():,.0f} Cr", va="center", fontsize=8)
    ax1.set_xlim(0, cat["Revenue"].max() / 1e7 * 1.18)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    bars2 = ax2.barh(st_df["Store_Location"], st_df["Revenue"] / 1e7, color=THEME["teal"])
    ax2.set_title("Revenue by Store Location (₹ Cr)", fontsize=11, fontweight="bold", color=THEME["navy"])
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    for b in bars2:
        ax2.text(b.get_width() + 3, b.get_y() + b.get_height() / 2, f"₹{b.get_width():,.0f} Cr", va="center", fontsize=8)
    ax2.set_xlim(0, st_df["Revenue"].max() / 1e7 * 1.2)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(ASSETS_DIR / "category_store_performance.png", dpi=160)
    plt.close(fig)

    # 3. Daily Forecast & Model Comparison
    best_m = daily_fc["best_model"]
    fc_best = daily_fc["future_forecasts"][best_m]
    hist_dates = pd.to_datetime(daily_fc["train_dates"][-60:] + daily_fc["test_dates"])
    hist_vals = np.array(daily_fc["train_values"][-60:] + daily_fc["test_actuals"]) / 1e7
    test_dates = pd.to_datetime(daily_fc["test_dates"])
    test_pred = np.array(daily_fc["test_predictions"][best_m]) / 1e7
    fut_dates = pd.to_datetime(daily_fc["future_dates"][:90])
    fut_mean = np.array(fc_best["mean"][:90]) / 1e7
    fut_lo = np.array(fc_best["lower"][:90]) / 1e7
    fut_hi = np.array(fc_best["upper"][:90]) / 1e7

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.8, 1]})
    ax1.plot(hist_dates, hist_vals, color=THEME["navy"], linewidth=1.2, alpha=0.85, label="Historical Actual")
    ax1.plot(test_dates, test_pred, color=THEME["amber"], linewidth=1.6, linestyle="--", label=f"Holdout Pred ({best_m})")
    ax1.plot(fut_dates, fut_mean, color=THEME["teal"], linewidth=2.0, label="90-Day Forecast")
    ax1.fill_between(fut_dates, fut_lo, fut_hi, color=THEME["teal"], alpha=0.18, label="95% CI")
    ax1.set_title(f"Daily Revenue Forecast — Best Model: {best_m}", fontsize=11, fontweight="bold", color=THEME["navy"])
    ax1.set_ylabel("Daily Revenue (₹ Crore)", fontsize=9)
    ax1.legend(loc="lower left", fontsize=8)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    valid_metrics = sorted([m for m in daily_fc["metrics"] if m.get("rmse") is not None], key=lambda x: x["rmse"])
    m_names = [m["model"] for m in valid_metrics][::-1]
    m_rmse = [m["rmse"] / 1e7 for m in valid_metrics][::-1]
    colors = [THEME["teal"] if n == best_m else THEME["navy"] for n in m_names]
    bars = ax2.barh(m_names, m_rmse, color=colors)
    ax2.set_title("Model Holdout RMSE (₹ Crore, Lower = Better)", fontsize=11, fontweight="bold", color=THEME["navy"])
    for b in bars:
        ax2.text(b.get_width() + 0.01, b.get_y() + b.get_height() / 2, f"₹{b.get_width():.2f} Cr", va="center", fontsize=8)
    ax2.set_xlim(0, max(m_rmse) * 1.25)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(ASSETS_DIR / "forecast_model_comparison.png", dpi=160)
    plt.close(fig)

    # 4. Store Segmentation
    st_tbl = pd.DataFrame(seg["store_table"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(seg["k_values"], seg["silhouettes"], marker="o", color=THEME["teal"], linewidth=2.2, markersize=7)
    ax1.axvline(seg["chosen_k"], color=THEME["amber"], linestyle="--", linewidth=1.4, label=f"Chosen k={seg['chosen_k']}")
    ax1.set_title("K-Means Silhouette Score vs Cluster Count", fontsize=11, fontweight="bold", color=THEME["navy"])
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("Silhouette Score")
    ax1.legend(fontsize=8)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    seg_colors = {s: c for s, c in zip(st_tbl["Segment"].unique(), [THEME["teal"], THEME["navy"], THEME["amber"], THEME["indigo"], THEME["emerald"]])}
    for s_name, grp in st_tbl.groupby("Segment"):
        ax2.scatter(grp["Total_Units_Sold"] / 1e3, grp["Total_Revenue"] / 1e7, s=160, color=seg_colors[s_name], label=s_name, edgecolors="#FFFFFF", linewidth=1.2)
        for _, row in grp.iterrows():
            ax2.annotate(row["Store_Location"], (row["Total_Units_Sold"] / 1e3, row["Total_Revenue"] / 1e7), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8)
    ax2.set_title("Store Segmentation (Units vs Total Revenue)", fontsize=11, fontweight="bold", color=THEME["navy"])
    ax2.set_xlabel("Total Units Sold (Thousands)")
    ax2.set_ylabel("Total Revenue (₹ Crore)")
    ax2.legend(fontsize=8, loc="best")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(ASSETS_DIR / "store_segmentation.png", dpi=160)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    print("=== STEP 1: Data Cleaning & Preprocessing ===")
    df, dq_report, _ = run_preprocessing_pipeline(save_outputs=True, save_csv=True)
    print(f"Cleaned rows: {len(df):,}, cols: {len(df.columns)}, missing after: {dq_report['total_missing_after']}")

    print("\n=== STEP 2: Exploratory Data Analysis ===")
    eda_summary = run_full_eda(df, save_json=True)
    ov = eda_summary["overall"]
    print(f"Total Revenue: {format_inr(ov['total_revenue'])} | Total Sales: {format_inr(ov['total_sales'])} | Units: {ov['total_units_sold']:,}")
    print(f"YoY Growth (2024 vs 2023): {eda_summary['time_series']['yoy_revenue_growth_pct']}%")

    print(f"\n=== STEP 3: Forecasting Models (XGBoost available: {HAS_XGBOOST}) ===")
    daily_series = prepare_time_series(df, freq="D", scope_type="All")
    daily_fc = train_and_evaluate_models(daily_series, freq="D", future_horizon=90)
    print(f"Daily Best Model: {daily_fc['best_model']}")
    for m in daily_fc["metrics"]:
        print(f"  [Daily] {m['model']:22s} MAE={m['mae']} RMSE={m['rmse']} MAPE={m['mape_pct']}% R2={m['r2']}")

    monthly_series = prepare_time_series(df, freq="ME", scope_type="All")
    monthly_fc = train_and_evaluate_models(monthly_series, freq="ME", future_horizon=6)
    print(f"Monthly Best Model: {monthly_fc['best_model']}")
    for m in monthly_fc["metrics"]:
        print(f"  [Monthly] {m['model']:20s} MAE={m['mae']} RMSE={m['rmse']} MAPE={m['mape_pct']}% R2={m['r2']}")

    save_forecast_artifacts(daily_fc, monthly_fc)

    print("\n=== STEP 4: Store Segmentation (K-Means) ===")
    seg = run_store_segmentation(df, n_clusters=3, save_outputs=True)
    print(f"Chosen k={seg['chosen_k']}, silhouette={seg['chosen_silhouette']:.4f}, best_sil_k={seg['best_silhouette_k']}")
    for p in seg["cluster_profiles"]:
        print(f"  {p['Segment']:20s}: {p['Stores']} (avg rev {format_inr(p['Avg_Store_Revenue'])})")

    print("\n=== STEP 5: AI Business Insights ===")
    fc_stripped = {
        "daily": {k: v for k, v in daily_fc.items() if k != "trained_objects"},
        "monthly": {k: v for k, v in monthly_fc.items() if k != "trained_objects"},
    }
    insights = generate_business_insights(df, forecast_summary=fc_stripped, segmentation_summary=seg, save_json=True)
    print(f"Generated {len(insights)} verified insights.")

    print("\n=== STEP 6: Static README Charts ===")
    generate_static_charts(df, daily_fc, seg)
    print(f"Charts saved to {ASSETS_DIR}")

    print(f"\n=== PIPELINE COMPLETE in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
