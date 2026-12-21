"""Central configuration, file paths, palette, and formatting helpers."""

from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
ASSETS_DIR = BASE_DIR / "assets"

RAW_EXCEL_PATH = DATA_DIR / "Retail_Sales_Data.xlsx"
FALLBACK_EXCEL_PATH = BASE_DIR / "4877028-Retail_Sales_Data (1) (1).xlsx"
CLEANED_PARQUET_PATH = DATA_DIR / "cleaned_retail_sales.parquet"
CLEANED_CSV_PATH = DATA_DIR / "cleaned_retail_sales.csv"

DATA_QUALITY_REPORT_PATH = REPORTS_DIR / "data_quality_report.json"
PREPROCESSING_SUMMARY_PATH = REPORTS_DIR / "preprocessing_summary.md"
EDA_SUMMARY_PATH = REPORTS_DIR / "eda_summary.json"
FORECAST_METRICS_PATH = REPORTS_DIR / "forecast_metrics.json"
FORECAST_RESULTS_PATH = REPORTS_DIR / "forecast_results.json"
SEGMENTATION_REPORT_PATH = REPORTS_DIR / "store_segmentation.json"
INSIGHTS_REPORT_PATH = REPORTS_DIR / "business_insights.json"

REQUIRED_COLUMNS = [
    "Date",
    "Store_ID",
    "Store_Location",
    "Product_ID",
    "Product_Category",
    "Product_Subcategory",
    "Brand",
    "Unit_Price",
    "Units_Sold",
    "Total_Sales",
    "Discount_Percentage",
    "Revenue",
    "Customer_Type",
    "Payment_Mode",
    "Promotion_Applied",
    "Stock_On_Hand",
    "Store_Rating",
    "Region",
    "Holiday_Flag",
]

# Premium Light SaaS Design System — Retail Analytics Intelligence
THEME = {
    "navy": "#172B4D",
    "navy_mid": "#253858",
    "teal": "#0D9488",
    "teal_light": "#14B8A6",
    "teal_soft": "#CCFBF1",
    "blue": "#3B82F6",
    "indigo": "#3B82F6",
    "success": "#16A34A",
    "emerald": "#16A34A",
    "warning": "#F59E0B",
    "amber": "#F59E0B",
    "danger": "#DC2626",
    "coral": "#DC2626",
    "purple": "#6366F1",
    "text": "#1E293B",
    "slate": "#334155",
    "muted": "#64748B",
    "border": "#E2E8F0",
    "bg": "#F5F7FA",
    "card": "#FFFFFF",
}

CHART_PALETTE = [
    "#172B4D",  # Primary Navy
    "#0D9488",  # Accent Teal
    "#3B82F6",  # Secondary Blue
    "#16A34A",  # Success Green
    "#F59E0B",  # Warning Amber
    "#6366F1",  # Indigo
    "#DC2626",  # Danger Red
    "#0891B2",  # Cyan
    "#475569",  # Slate
    "#EA580C",  # Orange
]

LOW_STOCK_THRESHOLD = 100
CRITICAL_STOCK_THRESHOLD = 65


def ensure_directories() -> None:
    """Ensure all required output directories exist."""
    for folder in (DATA_DIR, MODELS_DIR, REPORTS_DIR, ASSETS_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def format_inr(value: float, compact: bool = True) -> str:
    """Format numeric currency values in Indian Rupees (Cr/L/K when compact)."""
    if value is None:
        return "₹0"
    sign = "-" if value < 0 else ""
    abs_val = abs(float(value))
    if compact:
        if abs_val >= 1e7:
            return f"{sign}₹{abs_val / 1e7:,.2f} Cr"
        if abs_val >= 1e5:
            return f"{sign}₹{abs_val / 1e5:,.2f} L"
        if abs_val >= 1e3:
            return f"{sign}₹{abs_val / 1e3:,.1f} K"
        return f"{sign}₹{abs_val:,.2f}"
    return f"{sign}₹{abs_val:,.2f}"


def format_number(value: float, compact: bool = True) -> str:
    """Format counts and unit quantities cleanly."""
    if value is None:
        return "0"
    sign = "-" if value < 0 else ""
    abs_val = abs(float(value))
    if compact:
        if abs_val >= 1e7:
            return f"{sign}{abs_val / 1e7:,.2f} Cr"
        if abs_val >= 1e6:
            return f"{sign}{abs_val / 1e6:,.2f} M"
        if abs_val >= 1e3:
            return f"{sign}{abs_val / 1e3:,.1f} K"
    return f"{sign}{abs_val:,.0f}"
