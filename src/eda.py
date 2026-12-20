"""Comprehensive Exploratory Data Analysis (EDA) module computed strictly from real data."""

from __future__ import annotations

import json
from typing import Dict

import numpy as np
import pandas as pd

from src.config import EDA_SUMMARY_PATH, LOW_STOCK_THRESHOLD, ensure_directories


def compute_overall_summary(df: pd.DataFrame) -> dict:
    """Compute headline retail metrics across the supplied dataframe."""
    n = len(df)
    total_revenue = float(df["Revenue"].sum())
    total_sales = float(df["Total_Sales"].sum())
    total_units = int(df["Units_Sold"].sum())
    total_discount = float(df["Discount_Amount"].sum())
    avg_revenue = float(df["Revenue"].mean()) if n else 0.0
    avg_units = float(df["Units_Sold"].mean()) if n else 0.0
    avg_discount_pct = float(df["Discount_Percentage"].mean()) if n else 0.0
    avg_rating = float(df["Store_Rating"].mean()) if n else 0.0

    # Revenue realization ratio
    effective_discount_rate = (total_discount / total_sales * 100.0) if total_sales else 0.0

    return {
        "records": int(n),
        "total_revenue": round(total_revenue, 2),
        "total_sales": round(total_sales, 2),
        "total_discount_amount": round(total_discount, 2),
        "effective_discount_rate_pct": round(effective_discount_rate, 2),
        "total_units_sold": total_units,
        "avg_revenue_per_record": round(avg_revenue, 2),
        "median_revenue_per_record": round(float(df["Revenue"].median()) if n else 0.0, 2),
        "avg_unit_price": round(float(df["Unit_Price"].mean()) if n else 0.0, 2),
        "avg_units_per_record": round(avg_units, 2),
        "avg_discount_pct": round(avg_discount_pct, 2),
        "avg_store_rating": round(avg_rating, 3),
        "num_stores": int(df["Store_ID"].nunique()),
        "num_regions": int(df["Region"].nunique()),
        "num_products": int(df["Product_ID"].nunique()),
        "num_categories": int(df["Product_Category"].nunique()),
        "num_subcategories": int(df["Product_Subcategory"].nunique()),
        "num_brands": int(df["Brand"].nunique()),
        "low_stock_records": int((df["Stock_On_Hand"] < LOW_STOCK_THRESHOLD).sum()),
        "low_stock_pct": round(float((df["Stock_On_Hand"] < LOW_STOCK_THRESHOLD).mean() * 100) if n else 0.0, 2),
        "date_start": str(df["Date"].min().date()) if n else None,
        "date_end": str(df["Date"].max().date()) if n else None,
    }


def compute_product_eda(df: pd.DataFrame) -> dict:
    """Category, subcategory, brand, and product-level EDA."""
    cat_df = (
        df.groupby("Product_Category", as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Total_Sales=("Total_Sales", "sum"),
            Units_Sold=("Units_Sold", "sum"),
            Records=("Revenue", "count"),
            Avg_Revenue=("Revenue", "mean"),
            Avg_Discount=("Discount_Percentage", "mean"),
            Avg_Stock=("Stock_On_Hand", "mean"),
        )
        .sort_values("Revenue", ascending=False)
    )
    total_rev = cat_df["Revenue"].sum()
    cat_df["Revenue_Share_Pct"] = (cat_df["Revenue"] / total_rev * 100).round(2) if total_rev else 0.0

    subcat_df = (
        df.groupby(["Product_Category", "Product_Subcategory"], as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Units_Sold=("Units_Sold", "sum"),
            Records=("Revenue", "count"),
            Avg_Revenue=("Revenue", "mean"),
        )
        .sort_values("Revenue", ascending=False)
    )

    brand_df = (
        df.groupby("Brand", as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Units_Sold=("Units_Sold", "sum"),
            Records=("Revenue", "count"),
            Avg_Unit_Price=("Unit_Price", "mean"),
            Avg_Discount=("Discount_Percentage", "mean"),
        )
        .sort_values("Revenue", ascending=False)
    )

    prod_df = (
        df.groupby("Product_ID", as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Units_Sold=("Units_Sold", "sum"),
            Records=("Revenue", "count"),
            Avg_Price=("Unit_Price", "mean"),
            Avg_Stock=("Stock_On_Hand", "mean"),
        )
        .sort_values("Revenue", ascending=False)
    )

    return {
        "by_category": cat_df.to_dict(orient="records"),
        "by_subcategory": subcat_df.to_dict(orient="records"),
        "by_brand": brand_df.to_dict(orient="records"),
        "top_10_products": prod_df.head(10).to_dict(orient="records"),
        "bottom_10_products": prod_df.tail(10).sort_values("Revenue", ascending=True).to_dict(orient="records"),
    }


def compute_store_eda(df: pd.DataFrame) -> dict:
    """Store-level and region-level performance summaries."""
    store_df = (
        df.groupby(["Store_ID", "Store_Location", "Region"], as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Total_Sales=("Total_Sales", "sum"),
            Units_Sold=("Units_Sold", "sum"),
            Records=("Revenue", "count"),
            Avg_Revenue=("Revenue", "mean"),
            Avg_Store_Rating=("Store_Rating", "mean"),
            Avg_Discount=("Discount_Percentage", "mean"),
            Avg_Stock=("Stock_On_Hand", "mean"),
            Promo_Rate_Pct=("Promotion_Flag", lambda s: s.mean() * 100),
        )
        .sort_values("Revenue", ascending=False)
    )
    total_rev = store_df["Revenue"].sum()
    store_df["Revenue_Share_Pct"] = (store_df["Revenue"] / total_rev * 100).round(2) if total_rev else 0.0

    region_df = (
        df.groupby("Region", as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Units_Sold=("Units_Sold", "sum"),
            Records=("Revenue", "count"),
            Stores=("Store_ID", "nunique"),
            Avg_Revenue_Per_Store=("Revenue", lambda s: s.sum()),
            Avg_Store_Rating=("Store_Rating", "mean"),
            Avg_Discount=("Discount_Percentage", "mean"),
        )
        .sort_values("Revenue", ascending=False)
    )
    region_df["Avg_Revenue_Per_Store"] = region_df["Revenue"] / region_df["Stores"]
    region_df["Revenue_Share_Pct"] = (region_df["Revenue"] / total_rev * 100).round(2) if total_rev else 0.0

    return {
        "by_store": store_df.to_dict(orient="records"),
        "by_region": region_df.to_dict(orient="records"),
    }


def compute_customer_promo_eda(df: pd.DataFrame) -> dict:
    """Customer type, payment mode, discount, promotion, and holiday summaries."""
    cust_df = (
        df.groupby("Customer_Type", as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Units_Sold=("Units_Sold", "sum"),
            Records=("Revenue", "count"),
            Avg_Revenue=("Revenue", "mean"),
            Avg_Discount=("Discount_Percentage", "mean"),
        )
        .sort_values("Revenue", ascending=False)
    )

    pay_df = (
        df.groupby("Payment_Mode", as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Units_Sold=("Units_Sold", "sum"),
            Records=("Revenue", "count"),
            Avg_Revenue=("Revenue", "mean"),
        )
        .sort_values("Revenue", ascending=False)
    )

    disc_df = (
        df.groupby("Discount_Percentage", as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Total_Sales=("Total_Sales", "sum"),
            Discount_Amount=("Discount_Amount", "sum"),
            Units_Sold=("Units_Sold", "sum"),
            Records=("Revenue", "count"),
            Avg_Revenue=("Revenue", "mean"),
            Avg_Units=("Units_Sold", "mean"),
        )
        .sort_values("Discount_Percentage")
    )

    promo_df = (
        df.groupby("Promotion_Applied", as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Units_Sold=("Units_Sold", "sum"),
            Records=("Revenue", "count"),
            Avg_Revenue=("Revenue", "mean"),
            Avg_Units=("Units_Sold", "mean"),
            Avg_Discount=("Discount_Percentage", "mean"),
        )
    )

    hol_df = (
        df.groupby("Holiday_Label", as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Units_Sold=("Units_Sold", "sum"),
            Records=("Revenue", "count"),
            Avg_Revenue=("Revenue", "mean"),
            Unique_Days=("Date", "nunique"),
        )
    )
    hol_df["Avg_Daily_Revenue"] = np.where(
        hol_df["Unique_Days"] > 0, hol_df["Revenue"] / hol_df["Unique_Days"], 0.0
    )

    return {
        "by_customer_type": cust_df.to_dict(orient="records"),
        "by_payment_mode": pay_df.to_dict(orient="records"),
        "by_discount": disc_df.to_dict(orient="records"),
        "by_promotion": promo_df.to_dict(orient="records"),
        "by_holiday": hol_df.to_dict(orient="records"),
    }


def compute_time_eda(df: pd.DataFrame) -> dict:
    """Yearly, quarterly, monthly, day-of-week, and weekend trends."""
    yearly = (
        df.groupby("Year", as_index=False)
        .agg(Revenue=("Revenue", "sum"), Units_Sold=("Units_Sold", "sum"), Records=("Revenue", "count"), Avg_Revenue=("Revenue", "mean"))
        .sort_values("Year")
    )
    yoy_growth = None
    if len(yearly) >= 2:
        prev_r = float(yearly.iloc[-2]["Revenue"])
        curr_r = float(yearly.iloc[-1]["Revenue"])
        yoy_growth = round((curr_r - prev_r) / prev_r * 100.0, 2) if prev_r else None

    quarterly = (
        df.groupby(["Year", "Quarter", "Quarter_Label"], as_index=False)
        .agg(Revenue=("Revenue", "sum"), Units_Sold=("Units_Sold", "sum"), Records=("Revenue", "count"))
        .sort_values(["Year", "Quarter"])
    )
    quarterly["Period"] = quarterly["Year"].astype(str) + "-" + quarterly["Quarter_Label"]

    monthly = (
        df.groupby(["Year", "Month", "Month_Name", "Year_Month"], as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Units_Sold=("Units_Sold", "sum"),
            Records=("Revenue", "count"),
            Avg_Revenue=("Revenue", "mean"),
            Unique_Days=("Date", "nunique"),
        )
        .sort_values(["Year", "Month"])
    )
    monthly["Avg_Daily_Revenue"] = monthly["Revenue"] / monthly["Unique_Days"].clip(lower=1)

    dow = (
        df.groupby(["Day_Of_Week", "Day_Name"], as_index=False)
        .agg(Revenue=("Revenue", "sum"), Units_Sold=("Units_Sold", "sum"), Records=("Revenue", "count"), Avg_Revenue=("Revenue", "mean"))
        .sort_values("Day_Of_Week")
    )

    weekend = (
        df.groupby("Weekend_Label", as_index=False)
        .agg(Revenue=("Revenue", "sum"), Units_Sold=("Units_Sold", "sum"), Records=("Revenue", "count"), Avg_Revenue=("Revenue", "mean"), Unique_Days=("Date", "nunique"))
    )
    weekend["Avg_Daily_Revenue"] = weekend["Revenue"] / weekend["Unique_Days"].clip(lower=1)

    return {
        "yearly": yearly.to_dict(orient="records"),
        "yoy_revenue_growth_pct": yoy_growth,
        "quarterly": quarterly.to_dict(orient="records"),
        "monthly": monthly.to_dict(orient="records"),
        "day_of_week": dow.to_dict(orient="records"),
        "weekend_vs_weekday": weekend.to_dict(orient="records"),
    }


def compute_correlation_matrix(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Compute Pearson correlations among core numeric variables."""
    cols = ["Unit_Price", "Units_Sold", "Total_Sales", "Discount_Percentage", "Revenue", "Stock_On_Hand", "Store_Rating"]
    corr = df[cols].corr().round(4)
    return corr.to_dict()


def run_full_eda(df: pd.DataFrame, save_json: bool = True) -> dict:
    """Execute complete EDA and optionally save JSON summary to reports/."""
    summary = {
        "overall": compute_overall_summary(df),
        "products": compute_product_eda(df),
        "stores": compute_store_eda(df),
        "customer_promo": compute_customer_promo_eda(df),
        "time_series": compute_time_eda(df),
        "correlations": compute_correlation_matrix(df),
    }

    if save_json:
        ensure_directories()
        EDA_SUMMARY_PATH.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    return summary
