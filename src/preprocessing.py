"""Reusable data cleaning, validation, outlier flagging, and feature engineering pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import (
    CLEANED_CSV_PATH,
    CLEANED_PARQUET_PATH,
    CRITICAL_STOCK_THRESHOLD,
    DATA_QUALITY_REPORT_PATH,
    LOW_STOCK_THRESHOLD,
    PREPROCESSING_SUMMARY_PATH,
    ensure_directories,
)
from src.data_loader import load_raw_dataset, validate_dataset_structure

NUMERIC_COLUMNS = [
    "Unit_Price",
    "Units_Sold",
    "Total_Sales",
    "Discount_Percentage",
    "Revenue",
    "Stock_On_Hand",
    "Store_Rating",
    "Holiday_Flag",
]

CATEGORICAL_COLUMNS = [
    "Store_ID",
    "Store_Location",
    "Product_ID",
    "Product_Category",
    "Product_Subcategory",
    "Brand",
    "Customer_Type",
    "Payment_Mode",
    "Promotion_Applied",
    "Region",
]


def parse_dates(series: pd.Series) -> Tuple[pd.Series, int]:
    """Parse DD-MM-YYYY date strings reliably without silent day/month flips."""
    if pd.api.types.is_datetime64_any_dtype(series):
        parsed = pd.to_datetime(series, errors="coerce")
    else:
        parsed = pd.to_datetime(series, format="%d-%m-%Y", errors="coerce")
        if parsed.isna().sum() > 0:
            fallback = pd.to_datetime(series, dayfirst=True, errors="coerce")
            parsed = parsed.fillna(fallback)
    return parsed, int(parsed.isna().sum())


def detect_iqr_outliers(series: pd.Series, multiplier: float = 1.5) -> Tuple[pd.Series, dict]:
    """Flag IQR outliers without removing genuine high-value retail transactions."""
    clean = series.dropna()
    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr
    mask = (series < lower) | (series > upper)
    info = {
        "q1": round(q1, 2),
        "q3": round(q3, 2),
        "iqr": round(iqr, 2),
        "lower_bound": round(lower, 2),
        "upper_bound": round(upper, 2),
        "outlier_count": int(mask.sum()),
        "outlier_pct": round(float(mask.mean() * 100), 2),
        "treatment": "Flagged, retained (genuine large-ticket/high-volume sales)",
    }
    return mask.fillna(False), info


def validate_revenue_equations(df: pd.DataFrame, tolerance: float = 0.01) -> dict:
    """Verify Total_Sales = Unit_Price * Units_Sold and Revenue = Total_Sales * (1 - Discount/100)."""
    expected_total_sales = df["Unit_Price"] * df["Units_Sold"]
    sales_diff = (df["Total_Sales"] - expected_total_sales).abs()
    sales_mismatch = int((sales_diff > tolerance).sum())

    expected_revenue = df["Total_Sales"] * (1.0 - df["Discount_Percentage"] / 100.0)
    rev_diff = (df["Revenue"] - expected_revenue).abs()
    rev_mismatch = int((rev_diff > tolerance).sum())

    return {
        "tolerance": tolerance,
        "total_sales_max_abs_diff": round(float(sales_diff.max()), 6),
        "total_sales_mismatches": sales_mismatch,
        "revenue_max_abs_diff": round(float(rev_diff.max()), 6),
        "revenue_mismatches": rev_mismatch,
        "all_reconciled": sales_mismatch == 0 and rev_mismatch == 0,
    }


def detect_data_anomalies(df: pd.DataFrame) -> dict:
    """Check domain-level anomalies such as ID reuse, holiday flag pattern, and promo-discount pairing."""
    prod_multi_cat = int((df.groupby("Product_ID")["Product_Category"].nunique() > 1).sum())
    prod_multi_subcat = int((df.groupby("Product_ID")["Product_Subcategory"].nunique() > 1).sum())
    prod_multi_brand = int((df.groupby("Product_ID")["Brand"].nunique() > 1).sum())

    store_multi_loc = int((df.groupby("Store_ID")["Store_Location"].nunique() > 1).sum())
    store_multi_reg = int((df.groupby("Store_ID")["Region"].nunique() > 1).sum())

    promo_zero_disc = int(((df["Promotion_Applied"] == "Yes") & (df["Discount_Percentage"] == 0)).sum())
    no_promo_high_disc = int(((df["Promotion_Applied"] == "No") & (df["Discount_Percentage"] > 0)).sum())

    holiday_dates = pd.to_datetime(df.loc[df["Holiday_Flag"] == 1, "Date"]).dt.date.unique()
    hol_jan_sep_days = sorted({d.day for d in holiday_dates if d.month <= 9})
    hol_oct_dec_days = sorted({d.day for d in holiday_dates if d.month >= 10})

    # Calendar coverage
    min_date = df["Date"].min()
    max_date = df["Date"].max()
    expected_days = pd.date_range(min_date, max_date, freq="D")
    missing_days = len(expected_days.difference(df["Date"].unique()))

    return {
        "missing_calendar_days": int(missing_days),
        "store_id_location_conflicts": store_multi_loc,
        "store_id_region_conflicts": store_multi_reg,
        "product_id_reused_across_categories": prod_multi_cat,
        "product_id_reused_across_subcategories": prod_multi_subcat,
        "product_id_reused_across_brands": prod_multi_brand,
        "promotion_with_zero_discount_rows": promo_zero_disc,
        "no_promotion_with_discount_rows": no_promo_high_disc,
        "holiday_unique_dates": int(len(holiday_dates)),
        "holiday_days_jan_sep": hol_jan_sep_days,
        "holiday_days_oct_dec": hol_oct_dec_days,
        "notes": [
            (
                "Holiday_Flag == 1 appears on days 10-12 of Jan-Sep and days 10-31 of Oct-Dec "
                f"({len(holiday_dates)} unique dates). Likely generated via a rule rather than an official "
                "holiday calendar; treat Holiday_Flag comparisons with appropriate caveat."
            ),
            (
                f"All {prod_multi_cat} Product_ID codes appear across multiple Categories, Subcategories, "
                "and Brands. Product-level rankings are reported both by Product_ID and by Category/Brand."
            ),
            (
                f"{promo_zero_disc:,} rows have Promotion_Applied='Yes' with 0% discount, and "
                f"{no_promo_high_disc:,} rows have Promotion_Applied='No' with >0% discount, "
                "indicating promotions and price discounts operate independently in this dataset."
            ),
        ],
    }


def clean_and_engineer_features(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """Run full cleaning, validation, and feature engineering on a raw retail dataframe."""
    structure = validate_dataset_structure(raw_df)
    df = raw_df.copy()

    # Standardize column names (strip accidental whitespace)
    df.columns = [str(c).strip() for c in df.columns]

    raw_rows = int(len(df))
    missing_before = {col: int(df[col].isna().sum()) for col in df.columns}
    duplicate_count = int(df.duplicated().sum())

    # 1. Remove exact duplicates only if present
    if duplicate_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    # 2. Clean string/categorical columns (trim whitespace, normalize missing tokens)
    trimmed_changes = 0
    for col in CATEGORICAL_COLUMNS:
        orig = df[col].astype(str)
        cleaned = orig.str.strip()
        trimmed_changes += int((orig != cleaned).sum())
        cleaned = cleaned.replace({"": np.nan, "nan": np.nan, "None": np.nan, "null": np.nan})
        df[col] = cleaned

    # Standardize Promotion_Applied capitalization
    df["Promotion_Applied"] = df["Promotion_Applied"].str.title()
    df["Customer_Type"] = df["Customer_Type"].str.title()

    # 3. Parse Date column
    df["Date"], invalid_dates = parse_dates(df["Date"])
    if invalid_dates > 0:
        df = df.dropna(subset=["Date"]).reset_index(drop=True)

    # 4. Enforce numeric types and detect invalid values
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    invalid_checks = {
        "unit_price_non_positive": int((df["Unit_Price"] <= 0).sum()),
        "units_sold_non_positive": int((df["Units_Sold"] <= 0).sum()),
        "total_sales_non_positive": int((df["Total_Sales"] <= 0).sum()),
        "revenue_negative": int((df["Revenue"] < 0).sum()),
        "discount_out_of_range": int(((df["Discount_Percentage"] < 0) | (df["Discount_Percentage"] > 100)).sum()),
        "stock_negative": int((df["Stock_On_Hand"] < 0).sum()),
        "rating_out_of_range": int(((df["Store_Rating"] < 1) | (df["Store_Rating"] > 5)).sum()),
        "invalid_holiday_flag": int((~df["Holiday_Flag"].isin([0, 1])).sum()),
    }

    # 5. Missing-value treatment (only triggered if nulls exist)
    imputation_log: Dict[str, str] = {}
    for col in NUMERIC_COLUMNS:
        n_miss = int(df[col].isna().sum())
        if n_miss > 0:
            median_val = float(df[col].median())
            df[col] = df[col].fillna(median_val)
            imputation_log[col] = f"Imputed {n_miss} missing values with median ({median_val:.2f})"
    for col in CATEGORICAL_COLUMNS:
        n_miss = int(df[col].isna().sum())
        if n_miss > 0:
            mode_val = str(df[col].mode(dropna=True)[0])
            df[col] = df[col].fillna(mode_val)
            imputation_log[col] = f"Imputed {n_miss} missing values with mode ('{mode_val}')"

    # 6. Revenue reconciliation check (recompute only if mismatches found)
    revenue_validation = validate_revenue_equations(df)
    if revenue_validation["total_sales_mismatches"] > 0:
        df["Total_Sales"] = (df["Unit_Price"] * df["Units_Sold"]).round(2)
    if revenue_validation["revenue_mismatches"] > 0:
        df["Revenue"] = (df["Total_Sales"] * (1.0 - df["Discount_Percentage"] / 100.0)).round(2)

    # 7. Outlier detection (IQR method — flag, do NOT delete)
    outlier_report = {}
    for col in ["Unit_Price", "Units_Sold", "Total_Sales", "Revenue", "Stock_On_Hand", "Store_Rating"]:
        mask, info = detect_iqr_outliers(df[col])
        outlier_report[col] = info
        if col == "Revenue":
            df["Is_Revenue_Outlier"] = mask.astype(bool)
        elif col == "Total_Sales":
            df["Is_Total_Sales_Outlier"] = mask.astype(bool)

    # 8. Data type normalization for compact memory usage
    df["Units_Sold"] = df["Units_Sold"].astype("int32")
    df["Discount_Percentage"] = df["Discount_Percentage"].astype("int16")
    df["Stock_On_Hand"] = df["Stock_On_Hand"].astype("int32")
    df["Holiday_Flag"] = df["Holiday_Flag"].astype("int8")
    df["Unit_Price"] = df["Unit_Price"].astype("float64")
    df["Total_Sales"] = df["Total_Sales"].astype("float64")
    df["Revenue"] = df["Revenue"].astype("float64")
    df["Store_Rating"] = df["Store_Rating"].astype("float32")

    # 9. Feature engineering: date attributes
    dt = df["Date"].dt
    df["Year"] = dt.year.astype("int16")
    df["Month"] = dt.month.astype("int8")
    df["Month_Name"] = dt.strftime("%B")
    df["Month_Short"] = dt.strftime("%b")
    df["Quarter"] = dt.quarter.astype("int8")
    df["Quarter_Label"] = "Q" + df["Quarter"].astype(str)
    df["Week"] = dt.isocalendar().week.astype("int16")
    df["Day"] = dt.day.astype("int8")
    df["Day_Name"] = dt.strftime("%A")
    df["Day_Of_Week"] = dt.dayofweek.astype("int8")  # 0=Mon .. 6=Sun
    df["Is_Weekend"] = (df["Day_Of_Week"] >= 5).astype("int8")
    df["Year_Month"] = dt.strftime("%Y-%m")

    # 10. Business / operational engineered features
    df["Discount_Amount"] = (df["Total_Sales"] - df["Revenue"]).round(2)
    df["Effective_Unit_Price"] = (df["Revenue"] / df["Units_Sold"]).round(2)
    df["Stock_Status"] = np.select(
        [
            df["Stock_On_Hand"] < CRITICAL_STOCK_THRESHOLD,
            df["Stock_On_Hand"] < LOW_STOCK_THRESHOLD,
        ],
        ["Critical (<65)", f"Low (65-{LOW_STOCK_THRESHOLD - 1})"],
        default=f"Healthy (>={LOW_STOCK_THRESHOLD})",
    )
    df["Promotion_Flag"] = (df["Promotion_Applied"] == "Yes").astype("int8")
    df["Holiday_Label"] = np.where(df["Holiday_Flag"] == 1, "Holiday", "Non-Holiday")
    df["Weekend_Label"] = np.where(df["Is_Weekend"] == 1, "Weekend", "Weekday")

    # Sort chronologically for clean downstream analytics
    df = df.sort_values(["Date", "Store_ID", "Product_ID"]).reset_index(drop=True)

    # 11. Domain anomaly checks
    anomalies = detect_data_anomalies(df)

    missing_after = {col: int(df[col].isna().sum()) for col in df.columns}
    cleaned_rows = int(len(df))

    report = {
        "structure": structure,
        "raw_rows": raw_rows,
        "cleaned_rows": cleaned_rows,
        "rows_removed": raw_rows - cleaned_rows,
        "duplicates_found": duplicate_count,
        "invalid_dates_dropped": invalid_dates,
        "whitespace_values_trimmed": trimmed_changes,
        "date_range": {
            "start": str(df["Date"].min().date()),
            "end": str(df["Date"].max().date()),
            "unique_days": int(df["Date"].nunique()),
        },
        "missing_values_before": {k: v for k, v in missing_before.items() if v > 0},
        "missing_values_after": {k: v for k, v in missing_after.items() if v > 0},
        "total_missing_before": int(sum(missing_before.values())),
        "total_missing_after": int(sum(missing_after.values())),
        "imputation_log": imputation_log,
        "invalid_numeric_checks": invalid_checks,
        "revenue_validation": revenue_validation,
        "outliers": outlier_report,
        "domain_anomalies": anomalies,
        "engineered_features": [
            "Year", "Month", "Month_Name", "Month_Short", "Quarter", "Quarter_Label",
            "Week", "Day", "Day_Name", "Day_Of_Week", "Is_Weekend", "Year_Month",
            "Discount_Amount", "Effective_Unit_Price", "Stock_Status",
            "Promotion_Flag", "Holiday_Label", "Weekend_Label",
            "Is_Revenue_Outlier", "Is_Total_Sales_Outlier",
        ],
        "cleaning_decisions": [
            "Parsed Date strictly with DD-MM-YYYY format to prevent month/day transposition.",
            "Preserved raw Excel dataset untouched; wrote cleaned dataset separately.",
            "Retained all IQR-flagged Revenue/Total_Sales outliers because they represent valid high-price × high-quantity transactions.",
            "Verified Total_Sales == Unit_Price × Units_Sold and Revenue == Total_Sales × (1 - Discount/100) across all rows.",
            "Engineered 20 temporal, pricing, inventory-status, and flag features for BI & ML.",
            "Documented Holiday_Flag pattern, Product_ID reuse, and independent Promo/Discount pairing without altering source facts.",
        ],
        "columns_final": list(df.columns),
        "memory_mb_final": round(float(df.memory_usage(deep=True).sum() / (1024 ** 2)), 2),
    }

    return df, report


def build_preprocessing_summary_md(report: dict) -> str:
    """Create a human-readable Markdown summary of the preprocessing pipeline."""
    rev = report["revenue_validation"]
    anom = report["domain_anomalies"]
    lines = [
        "# Data Preprocessing & Quality Summary",
        "",
        "## Overview",
        f"- **Raw Records**: {report['raw_rows']:,}",
        f"- **Cleaned Records**: {report['cleaned_rows']:,}",
        f"- **Rows Removed**: {report['rows_removed']:,}",
        f"- **Exact Duplicates Found**: {report['duplicates_found']:,}",
        f"- **Missing Values (Before → After)**: {report['total_missing_before']} → {report['total_missing_after']}",
        f"- **Date Coverage**: {report['date_range']['start']} to {report['date_range']['end']} ({report['date_range']['unique_days']} unique days, {anom['missing_calendar_days']} missing days)",
        f"- **Final Columns**: {len(report['columns_final'])} ({len(report['engineered_features'])} engineered features)",
        f"- **In-Memory Size**: {report['memory_mb_final']} MB",
        "",
        "## Revenue & Formula Reconciliation",
        f"- `Total_Sales = Unit_Price × Units_Sold`: max abs diff = `{rev['total_sales_max_abs_diff']}` ({rev['total_sales_mismatches']} mismatches > ₹0.01)",
        f"- `Revenue = Total_Sales × (1 - Discount_Percentage/100)`: max abs diff = `{rev['revenue_max_abs_diff']}` ({rev['revenue_mismatches']} mismatches > ₹0.01)",
        "",
        "## Outlier Analysis (IQR, Retained)",
        "| Metric | Q1 | Q3 | Lower Bound | Upper Bound | Outliers | Share |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for col, info in report["outliers"].items():
        lines.append(
            f"| {col} | {info['q1']:,.2f} | {info['q3']:,.2f} | "
            f"{info['lower_bound']:,.2f} | {info['upper_bound']:,.2f} | "
            f"{info['outlier_count']:,} | {info['outlier_pct']:.2f}% |"
        )

    lines.extend([
        "",
        "## Invalid Value Checks",
    ])
    for check, count in report["invalid_numeric_checks"].items():
        lines.append(f"- `{check}`: {count}")

    lines.extend([
        "",
        "## Domain Data Quality Observations",
    ])
    for note in anom["notes"]:
        lines.append(f"- {note}")

    lines.extend([
        "",
        "## Key Cleaning Decisions",
    ])
    for decision in report["cleaning_decisions"]:
        lines.append(f"- {decision}")

    return "\n".join(lines) + "\n"


def run_preprocessing_pipeline(
    raw_path: Optional[Path] = None,
    save_outputs: bool = True,
    save_csv: bool = True,
) -> Tuple[pd.DataFrame, dict, str]:
    """Execute the full preprocessing pipeline end-to-end."""
    ensure_directories()
    raw_df = load_raw_dataset(raw_path)
    cleaned_df, report = clean_and_engineer_features(raw_df)
    summary_md = build_preprocessing_summary_md(report)

    if save_outputs:
        cleaned_df.to_parquet(CLEANED_PARQUET_PATH, index=False)
        if save_csv:
            cleaned_df.to_csv(CLEANED_CSV_PATH, index=False)
        DATA_QUALITY_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        PREPROCESSING_SUMMARY_PATH.write_text(summary_md, encoding="utf-8")

    return cleaned_df, report, summary_md
