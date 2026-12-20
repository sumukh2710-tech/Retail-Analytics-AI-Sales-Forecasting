"""Interactive filtering, KPI computation, and reusable aggregations for the dashboard."""

from __future__ import annotations

from datetime import date
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import LOW_STOCK_THRESHOLD


def apply_filters(
    df: pd.DataFrame,
    date_range: Optional[Tuple[date, date]] = None,
    stores: Optional[Iterable[str]] = None,
    regions: Optional[Iterable[str]] = None,
    categories: Optional[Iterable[str]] = None,
    brands: Optional[Iterable[str]] = None,
    customer_types: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """Filter the cleaned retail dataframe efficiently using boolean masks."""
    mask = pd.Series(True, index=df.index)

    if date_range is not None and len(date_range) == 2:
        start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        mask &= (df["Date"] >= start_d) & (df["Date"] <= end_d)

    if stores:
        mask &= df["Store_Location"].isin(list(stores)) | df["Store_ID"].isin(list(stores))

    if regions:
        mask &= df["Region"].isin(list(regions))

    if categories:
        mask &= df["Product_Category"].isin(list(categories))

    if brands:
        mask &= df["Brand"].isin(list(brands))

    if customer_types:
        mask &= df["Customer_Type"].isin(list(customer_types))

    return df.loc[mask]


def calculate_kpis(df: pd.DataFrame) -> dict:
    """Compute core dashboard KPIs with explicit, documented definitions."""
    if df.empty:
        return {
            "total_revenue": 0.0,
            "total_sales": 0.0,
            "total_units": 0,
            "avg_transaction_value": 0.0,
            "num_records": 0,
            "num_stores": 0,
            "num_products": 0,
            "avg_store_rating": 0.0,
            "avg_discount_pct": 0.0,
            "discount_amount": 0.0,
            "effective_discount_pct": 0.0,
            "low_stock_count": 0,
            "low_stock_pct": 0.0,
            "returning_share_pct": 0.0,
            "yoy_growth_pct": None,
        }

    total_revenue = float(df["Revenue"].sum())
    total_sales = float(df["Total_Sales"].sum())
    total_units = int(df["Units_Sold"].sum())
    num_records = int(len(df))
    discount_amount = float(df["Discount_Amount"].sum())
    effective_discount_pct = (discount_amount / total_sales * 100.0) if total_sales else 0.0

    # YoY growth if both 2023 and 2024 exist in filtered subset
    yoy_growth = None
    years = sorted(df["Year"].unique())
    if len(years) >= 2:
        prev_y, curr_y = years[-2], years[-1]
        prev_rev = float(df.loc[df["Year"] == prev_y, "Revenue"].sum())
        curr_rev = float(df.loc[df["Year"] == curr_y, "Revenue"].sum())
        if prev_rev > 0:
            yoy_growth = round((curr_rev - prev_rev) / prev_rev * 100.0, 2)

    low_stock_count = int((df["Stock_On_Hand"] < LOW_STOCK_THRESHOLD).sum())
    returning_share = float((df["Customer_Type"] == "Returning").mean() * 100.0)

    return {
        "total_revenue": total_revenue,
        "total_sales": total_sales,
        "total_units": total_units,
        # Note: each row represents a single sales record/line item (no Transaction_ID column exists)
        "avg_transaction_value": total_revenue / num_records,
        "num_records": num_records,
        "num_stores": int(df["Store_ID"].nunique()),
        "num_products": int(df["Product_ID"].nunique()),
        "avg_store_rating": float(df["Store_Rating"].mean()),
        "avg_discount_pct": float(df["Discount_Percentage"].mean()),
        "discount_amount": discount_amount,
        "effective_discount_pct": effective_discount_pct,
        "low_stock_count": low_stock_count,
        "low_stock_pct": low_stock_count / num_records * 100.0,
        "returning_share_pct": returning_share,
        "yoy_growth_pct": yoy_growth,
    }


def daily_sales_trend(df: pd.DataFrame, rolling_window: int = 7) -> pd.DataFrame:
    """Aggregate revenue & units by calendar date with rolling moving average."""
    daily = (
        df.groupby("Date", as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Total_Sales=("Total_Sales", "sum"),
            Units_Sold=("Units_Sold", "sum"),
            Records=("Revenue", "count"),
        )
        .sort_values("Date")
    )
    daily["Rolling_Revenue"] = daily["Revenue"].rolling(rolling_window, min_periods=1).mean()
    return daily


def weekly_sales_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate revenue & units by ISO week starting Monday."""
    temp = df.copy()
    temp["Week_Start"] = temp["Date"] - pd.to_timedelta(temp["Date"].dt.dayofweek, unit="D")
    return (
        temp.groupby("Week_Start", as_index=False)
        .agg(Revenue=("Revenue", "sum"), Units_Sold=("Units_Sold", "sum"), Records=("Revenue", "count"))
        .sort_values("Week_Start")
    )


def monthly_sales_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate revenue, units, and average daily revenue by Year-Month."""
    monthly = (
        df.groupby(["Year", "Month", "Year_Month", "Month_Short"], as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Total_Sales=("Total_Sales", "sum"),
            Units_Sold=("Units_Sold", "sum"),
            Records=("Revenue", "count"),
            Unique_Days=("Date", "nunique"),
        )
        .sort_values(["Year", "Month"])
    )
    monthly["Avg_Daily_Revenue"] = monthly["Revenue"] / monthly["Unique_Days"].clip(lower=1)
    monthly["MoM_Growth_Pct"] = monthly["Revenue"].pct_change() * 100.0
    return monthly


def quarterly_sales_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate revenue & units by Year-Quarter."""
    q = (
        df.groupby(["Year", "Quarter", "Quarter_Label"], as_index=False)
        .agg(Revenue=("Revenue", "sum"), Units_Sold=("Units_Sold", "sum"), Records=("Revenue", "count"))
        .sort_values(["Year", "Quarter"])
    )
    q["Period"] = q["Year"].astype(str) + " " + q["Quarter_Label"]
    return q


def category_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Category-wise revenue, units, share, discount, and stock."""
    out = (
        df.groupby("Product_Category", as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Total_Sales=("Total_Sales", "sum"),
            Units_Sold=("Units_Sold", "sum"),
            Records=("Revenue", "count"),
            Avg_Revenue=("Revenue", "mean"),
            Avg_Unit_Price=("Unit_Price", "mean"),
            Avg_Discount=("Discount_Percentage", "mean"),
            Avg_Stock=("Stock_On_Hand", "mean"),
        )
        .sort_values("Revenue", ascending=False)
    )
    total = out["Revenue"].sum()
    out["Share_Pct"] = np.where(total > 0, out["Revenue"] / total * 100.0, 0.0)
    return out


def subcategory_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Subcategory-wise performance grouped with parent category."""
    return (
        df.groupby(["Product_Category", "Product_Subcategory"], as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Units_Sold=("Units_Sold", "sum"),
            Records=("Revenue", "count"),
            Avg_Revenue=("Revenue", "mean"),
            Avg_Stock=("Stock_On_Hand", "mean"),
        )
        .sort_values("Revenue", ascending=False)
    )


def brand_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Brand-wise revenue, units, avg price, and avg discount."""
    return (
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


def product_performance(df: pd.DataFrame, top_n: int = 10) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return top-N and bottom-N products by total revenue."""
    prod = (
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
    top_df = prod.head(top_n).copy()
    bottom_df = prod.tail(top_n).sort_values("Revenue", ascending=True).copy()
    return top_df, bottom_df


def store_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Store-level KPIs sorted by total revenue descending."""
    out = (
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
            Promo_Rate_Pct=("Promotion_Flag", lambda s: s.mean() * 100.0),
            Low_Stock_Records=("Stock_On_Hand", lambda s: int((s < LOW_STOCK_THRESHOLD).sum())),
        )
        .sort_values("Revenue", ascending=False)
    )
    total = out["Revenue"].sum()
    out["Share_Pct"] = np.where(total > 0, out["Revenue"] / total * 100.0, 0.0)
    out["Low_Stock_Pct"] = np.where(out["Records"] > 0, out["Low_Stock_Records"] / out["Records"] * 100.0, 0.0)
    return out


def region_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Region-level KPIs including per-store normalized revenue."""
    out = (
        df.groupby("Region", as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Units_Sold=("Units_Sold", "sum"),
            Records=("Revenue", "count"),
            Stores=("Store_ID", "nunique"),
            Avg_Store_Rating=("Store_Rating", "mean"),
            Avg_Discount=("Discount_Percentage", "mean"),
        )
        .sort_values("Revenue", ascending=False)
    )
    total = out["Revenue"].sum()
    out["Share_Pct"] = np.where(total > 0, out["Revenue"] / total * 100.0, 0.0)
    out["Revenue_Per_Store"] = np.where(out["Stores"] > 0, out["Revenue"] / out["Stores"], 0.0)
    return out


def inventory_health_summary(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize stock status distribution and category-level inventory exposure."""
    status_df = (
        df.groupby("Stock_Status", as_index=False)
        .agg(
            Records=("Revenue", "count"),
            Revenue=("Revenue", "sum"),
            Avg_Stock=("Stock_On_Hand", "mean"),
            Avg_Units_Sold=("Units_Sold", "mean"),
        )
    )
    cat_inv = (
        df.groupby("Product_Category", as_index=False)
        .agg(
            Avg_Stock=("Stock_On_Hand", "mean"),
            Min_Stock=("Stock_On_Hand", "min"),
            Low_Stock_Records=("Stock_On_Hand", lambda s: int((s < LOW_STOCK_THRESHOLD).sum())),
            Total_Records=("Revenue", "count"),
            Total_Units_Sold=("Units_Sold", "sum"),
        )
    )
    cat_inv["Low_Stock_Pct"] = np.where(
        cat_inv["Total_Records"] > 0,
        cat_inv["Low_Stock_Records"] / cat_inv["Total_Records"] * 100.0,
        0.0,
    )
    return status_df, cat_inv
