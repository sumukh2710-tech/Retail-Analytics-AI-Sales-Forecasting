"""Rule-based AI Business Insights engine strictly grounded in computed metrics."""

from __future__ import annotations

import json
from typing import Dict, List, Optional

import pandas as pd

from src.config import (
    INSIGHTS_REPORT_PATH,
    LOW_STOCK_THRESHOLD,
    ensure_directories,
    format_inr,
)
from src.sales_analytics import (
    brand_performance,
    category_performance,
    monthly_sales_trend,
    product_performance,
    region_performance,
    store_performance,
)


def generate_business_insights(
    df: pd.DataFrame,
    forecast_summary: Optional[dict] = None,
    segmentation_summary: Optional[dict] = None,
    save_json: bool = False,
) -> List[Dict[str, str]]:
    """Generate structured insights distinguishing Calculated Facts from Recommendations."""
    if df.empty:
        return [
            {
                "category": "Filter Selection",
                "severity": "info",
                "title": "No Matching Records",
                "fact": "The currently applied filters returned 0 sales records.",
                "recommendation": "Broaden your date range, store, region, or category selections to inspect insights.",
            }
        ]

    insights: List[Dict[str, str]] = []
    total_rev = float(df["Revenue"].sum())
    total_sales = float(df["Total_Sales"].sum())
    disc_amt = float(df["Discount_Amount"].sum())
    eff_disc = (disc_amt / total_sales * 100.0) if total_sales else 0.0

    # 1. Category Leader & Laggard
    cat_df = category_performance(df)
    if len(cat_df) >= 1:
        top_cat = cat_df.iloc[0]
        bot_cat = cat_df.iloc[-1]
        spread_pct = ((top_cat["Revenue"] - bot_cat["Revenue"]) / bot_cat["Revenue"] * 100.0) if bot_cat["Revenue"] else 0.0
        insights.append(
            {
                "category": "Product Categories",
                "severity": "positive",
                "title": f"Top Category: {top_cat['Product_Category']}",
                "fact": (
                    f"{top_cat['Product_Category']} leads revenue at {format_inr(top_cat['Revenue'])} "
                    f"({top_cat['Share_Pct']:.2f}% share, {int(top_cat['Units_Sold']):,} units), ahead of "
                    f"{bot_cat['Product_Category']} at {format_inr(bot_cat['Revenue'])} ({bot_cat['Share_Pct']:.2f}% share) "
                    f"by {spread_pct:.2f}%."
                ),
                "recommendation": (
                    f"Maintain priority stock buffers in {top_cat['Product_Category']} while reviewing assortment "
                    f"depth and cross-merchandising opportunities for {bot_cat['Product_Category']}."
                ),
            }
        )

    # 2. Store Performance
    st_df = store_performance(df)
    if len(st_df) >= 1:
        best_st = st_df.iloc[0]
        worst_st = st_df.iloc[-1]
        gap = float(best_st["Revenue"] - worst_st["Revenue"])
        gap_pct = (gap / worst_st["Revenue"] * 100.0) if worst_st["Revenue"] else 0.0
        insights.append(
            {
                "category": "Store Performance",
                "severity": "positive",
                "title": f"Best Store: {best_st['Store_Location']} ({best_st['Store_ID']})",
                "fact": (
                    f"{best_st['Store_Location']} ({best_st['Region']}) generated {format_inr(best_st['Revenue'])} "
                    f"({best_st['Share_Pct']:.2f}% share, avg rating {best_st['Avg_Store_Rating']:.2f}). "
                    f"Lowest-revenue store is {worst_st['Store_Location']} ({worst_st['Store_ID']}) at "
                    f"{format_inr(worst_st['Revenue'])} — a gap of {format_inr(gap)} ({gap_pct:.2f}%)."
                ),
                "recommendation": (
                    f"Audit replenishment speed, SKU availability, and customer conversion in {worst_st['Store_Location']} "
                    f"against {best_st['Store_Location']} operational practices."
                ),
            }
        )

    # 3. Region Performance (highlight store-count normalization!)
    reg_df = region_performance(df)
    if len(reg_df) >= 2:
        top_reg = reg_df.iloc[0]
        top_per_store = reg_df.sort_values("Revenue_Per_Store", ascending=False).iloc[0]
        insights.append(
            {
                "category": "Regional Dynamics",
                "severity": "info",
                "title": f"Highest Revenue Region: {top_reg['Region']}",
                "fact": (
                    f"{top_reg['Region']} accounts for {format_inr(top_reg['Revenue'])} ({top_reg['Share_Pct']:.2f}% share) "
                    f"across {int(top_reg['Stores'])} store(s). On a per-store normalized basis, "
                    f"{top_per_store['Region']} leads at {format_inr(top_per_store['Revenue_Per_Store'])} per store."
                ),
                "recommendation": (
                    "Evaluate regional expansion and marketing budgets using revenue-per-store rather than "
                    "raw regional totals so single-store regions (North, East) are benchmarked fairly."
                ),
            }
        )

    # 4. Monthly Peak & Seasonality / YoY
    mon_df = monthly_sales_trend(df)
    if len(mon_df) >= 2:
        peak_m = mon_df.loc[mon_df["Revenue"].idxmax()]
        low_m = mon_df.loc[mon_df["Revenue"].idxmin()]
        peak_daily = mon_df.loc[mon_df["Avg_Daily_Revenue"].idxmax()]
        insights.append(
            {
                "category": "Seasonality & Trends",
                "severity": "info",
                "title": f"Peak Revenue Month: {peak_m['Year_Month']}",
                "fact": (
                    f"{peak_m['Year_Month']} recorded the highest total revenue at {format_inr(peak_m['Revenue'])} "
                    f"({int(peak_m['Unique_Days'])} days), while {low_m['Year_Month']} was lowest at "
                    f"{format_inr(low_m['Revenue'])} ({int(low_m['Unique_Days'])} days). Normalizing for month length, "
                    f"{peak_daily['Year_Month']} led average daily revenue at {format_inr(peak_daily['Avg_Daily_Revenue'])}/day."
                ),
                "recommendation": (
                    "Plan staffing and inventory around daily run-rate rather than raw monthly totals "
                    "so shorter months (February) are not mistakenly flagged as demand drops."
                ),
            }
        )

    # YoY comparison if 2+ years present
    years = sorted(df["Year"].unique())
    if len(years) >= 2:
        y_prev, y_curr = years[-2], years[-1]
        r_prev = float(df.loc[df["Year"] == y_prev, "Revenue"].sum())
        r_curr = float(df.loc[df["Year"] == y_curr, "Revenue"].sum())
        yoy_pct = ((r_curr - r_prev) / r_prev * 100.0) if r_prev else 0.0
        direction = "grew" if yoy_pct >= 0 else "declined"
        insights.append(
            {
                "category": "Year-over-Year Growth",
                "severity": "positive" if yoy_pct >= 0 else "warning",
                "title": f"{y_curr} vs {y_prev} Revenue Change: {yoy_pct:+.2f}%",
                "fact": (
                    f"Total revenue {direction} from {format_inr(r_prev)} in {y_prev} to "
                    f"{format_inr(r_curr)} in {y_curr} ({yoy_pct:+.2f}%, diff {format_inr(r_curr - r_prev)})."
                ),
                "recommendation": (
                    "Investigate pricing elasticity, store traffic, and discount mix shifts between "
                    f"{y_prev} and {y_curr} to re-ignite top-line momentum."
                    if yoy_pct < 0
                    else "Sustain momentum by reinvesting incremental margin into high-performing categories and retention."
                ),
            }
        )

    # 5. Top / Lowest Products & Brands
    top_prod, bot_prod = product_performance(df, top_n=5)
    b_df = brand_performance(df)
    if not top_prod.empty and not b_df.empty:
        tp = top_prod.iloc[0]
        bp = bot_prod.iloc[0]
        tb = b_df.iloc[0]
        insights.append(
            {
                "category": "Product & Brand Mix",
                "severity": "info",
                "title": f"Leading Brand: {tb['Brand']} | Top Product: {tp['Product_ID']}",
                "fact": (
                    f"Brand {tb['Brand']} leads with {format_inr(tb['Revenue'])}. "
                    f"By Product_ID, {tp['Product_ID']} generated {format_inr(tp['Revenue'])} "
                    f"vs {bp['Product_ID']} at {format_inr(bp['Revenue'])}. Note: Product_IDs are reused across "
                    "multiple categories and brands in the source dataset."
                ),
                "recommendation": (
                    "Standardize unique SKU identifiers in the ERP/POS master table before executing "
                    "automated SKU-level markdowns or discontinuation decisions."
                ),
            }
        )

    # 6. Discount & Promotion Effectiveness
    promo_grp = df.groupby("Promotion_Applied")["Revenue"].agg(["count", "sum", "mean"])
    if "Yes" in promo_grp.index and "No" in promo_grp.index:
        p_yes_avg = float(promo_grp.loc["Yes", "mean"])
        p_no_avg = float(promo_grp.loc["No", "mean"])
        p_lift = ((p_yes_avg - p_no_avg) / p_no_avg * 100.0) if p_no_avg else 0.0
        promo_share = float(promo_grp.loc["Yes", "sum"] / total_rev * 100.0) if total_rev else 0.0
        insights.append(
            {
                "category": "Discounts & Promotions",
                "severity": "warning" if eff_disc >= 9.0 else "info",
                "title": f"Effective Discount Leakage: {eff_disc:.2f}% ({format_inr(disc_amt)})",
                "fact": (
                    f"Promotional transactions represent {promo_share:.2f}% of revenue, with average revenue "
                    f"per record of {format_inr(p_yes_avg)} vs {format_inr(p_no_avg)} for non-promotional "
                    f"sales ({p_lift:+.2f}% difference). Total price discounts reduced gross sales by {format_inr(disc_amt)}."
                ),
                "recommendation": (
                    "Test reducing blanket 15–20% discounts on price-inelastic items and reallocate budget "
                    "toward targeted Returning-customer loyalty incentives where avg lift is verifiable."
                ),
            }
        )

    # 7. Inventory Risk
    low_stock_df = df.loc[df["Stock_On_Hand"] < LOW_STOCK_THRESHOLD]
    low_stock_pct = (len(low_stock_df) / len(df) * 100.0) if len(df) else 0.0
    if len(low_stock_df) > 0:
        worst_inv_cat = (
            low_stock_df.groupby("Product_Category").size().sort_values(ascending=False).index[0]
        )
        insights.append(
            {
                "category": "Inventory Risk",
                "severity": "warning" if low_stock_pct >= 10.0 else "info",
                "title": f"Low-Stock Exposure: {low_stock_pct:.2f}% of Records (<{LOW_STOCK_THRESHOLD} Units)",
                "fact": (
                    f"{len(low_stock_df):,} sales records ({low_stock_pct:.2f}%) occurred with Stock_On_Hand below "
                    f"{LOW_STOCK_THRESHOLD} units. {worst_inv_cat} accounts for the largest count of low-stock observations."
                ),
                "recommendation": (
                    f"Set automated reorder point alerts below {LOW_STOCK_THRESHOLD} units, prioritizing high-velocity "
                    f"SKUs inside {worst_inv_cat} and High-Performing stores."
                ),
            }
        )

    # 8. Data Quality / Holiday Flag Advisory
    hol_dates = df.loc[df["Holiday_Flag"] == 1, "Date"].dt.date.unique()
    if len(hol_dates) > 0:
        insights.append(
            {
                "category": "Data Quality Governance",
                "severity": "warning",
                "title": "Holiday Flag Pattern Requires Verification",
                "fact": (
                    f"Holiday_Flag = 1 spans {len(hol_dates)} distinct dates in the filtered dataset "
                    "(concentrated on days 10–12 of Jan–Sep and days 10–31 of Oct–Dec in the full dataset)."
                ),
                "recommendation": (
                    "Join sales records with an authoritative national/regional holiday calendar before using "
                    "Holiday_Flag for promotional lift modeling or holiday staffing plans."
                ),
            }
        )

    # 9. Forecasting Outlook (if available)
    if forecast_summary and "daily" in forecast_summary:
        d_res = forecast_summary["daily"]
        best_m = d_res.get("best_model")
        fc_dict = d_res.get("future_forecasts", {}).get(best_m, {})
        means = fc_dict.get("mean", [])
        if means:
            next_30 = float(sum(means[:30]))
            next_90 = float(sum(means[:90])) if len(means) >= 90 else float(sum(means))
            hist_daily = float(d_res.get("baseline_stats", {}).get("hist_mean", 0.0))
            insights.append(
                {
                    "category": "AI Sales Forecast",
                    "severity": "positive",
                    "title": f"Best Daily Model: {best_m}",
                    "fact": (
                        f"Selected via lowest holdout RMSE, {best_m} projects {format_inr(next_30)} over the next "
                        f"30 days and {format_inr(next_90)} over the next {min(90, len(means))} days, compared with "
                        f"a historical daily mean of {format_inr(hist_daily)}."
                    ),
                    "recommendation": (
                        "Review weekly actuals against the 95% forecast band; trigger procurement adjustments "
                        "only when actual demand breaks consistently outside the confidence interval."
                    ),
                }
            )

    # 10. Segmentation Summary (if available)
    if segmentation_summary and segmentation_summary.get("cluster_profiles"):
        profiles = segmentation_summary["cluster_profiles"]
        top_seg = profiles[0]
        insights.append(
            {
                "category": "Store Segmentation",
                "severity": "info",
                "title": f"K-Means Identified {segmentation_summary['chosen_k']} Store Tiers",
                "fact": (
                    f"Using {len(segmentation_summary['features_used'])} standardized store KPIs "
                    f"(silhouette={segmentation_summary['chosen_silhouette']:.4f}), the top tier "
                    f"('{top_seg['Segment']}') includes {', '.join(top_seg['Stores'])} averaging "
                    f"{format_inr(top_seg['Avg_Store_Revenue'])} per store."
                ),
                "recommendation": (
                    "Tailor inventory allocation, store manager KPIs, and marketing support distinctly "
                    "by segment instead of applying a uniform policy across all 8 locations."
                ),
            }
        )

    if save_json:
        ensure_directories()
        INSIGHTS_REPORT_PATH.write_text(json.dumps(insights, indent=2), encoding="utf-8")

    return insights
