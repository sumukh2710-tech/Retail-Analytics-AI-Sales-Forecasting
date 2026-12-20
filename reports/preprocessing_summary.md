# Data Preprocessing & Quality Summary

## Overview
- **Raw Records**: 73,000
- **Cleaned Records**: 73,000
- **Rows Removed**: 0
- **Exact Duplicates Found**: 0
- **Missing Values (Before → After)**: 0 → 0
- **Date Coverage**: 2023-01-01 to 2024-12-31 (731 unique days, 0 missing days)
- **Final Columns**: 39 (20 engineered features)
- **In-Memory Size**: 75.23 MB

## Revenue & Formula Reconciliation
- `Total_Sales = Unit_Price × Units_Sold`: max abs diff = `0.0` (0 mismatches > ₹0.01)
- `Revenue = Total_Sales × (1 - Discount_Percentage/100)`: max abs diff = `0.0005` (0 mismatches > ₹0.01)

## Outlier Analysis (IQR, Retained)
| Metric | Q1 | Q3 | Lower Bound | Upper Bound | Outliers | Share |
|---|---:|---:|---:|---:|---:|---:|
| Unit_Price | 12,728.85 | 37,557.34 | -24,513.87 | 74,800.06 | 0 | 0.00% |
| Units_Sold | 13.00 | 37.00 | -23.00 | 73.00 | 0 | 0.00% |
| Total_Sales | 175,985.23 | 953,986.38 | -991,016.49 | 2,120,988.10 | 765 | 1.05% |
| Revenue | 157,537.66 | 857,115.59 | -891,829.24 | 1,906,482.48 | 937 | 1.28% |
| Stock_On_Hand | 162.00 | 387.00 | -175.50 | 724.50 | 0 | 0.00% |
| Store_Rating | 3.90 | 4.60 | 2.85 | 5.65 | 0 | 0.00% |

## Invalid Value Checks
- `unit_price_non_positive`: 0
- `units_sold_non_positive`: 0
- `total_sales_non_positive`: 0
- `revenue_negative`: 0
- `discount_out_of_range`: 0
- `stock_negative`: 0
- `rating_out_of_range`: 0
- `invalid_holiday_flag`: 0

## Domain Data Quality Observations
- Holiday_Flag == 1 appears on days 10-12 of Jan-Sep and days 10-31 of Oct-Dec (184 unique dates). Likely generated via a rule rather than an official holiday calendar; treat Holiday_Flag comparisons with appropriate caveat.
- All 998 Product_ID codes appear across multiple Categories, Subcategories, and Brands. Product-level rankings are reported both by Product_ID and by Category/Brand.
- 4,315 rows have Promotion_Applied='Yes' with 0% discount, and 40,906 rows have Promotion_Applied='No' with >0% discount, indicating promotions and price discounts operate independently in this dataset.

## Key Cleaning Decisions
- Parsed Date strictly with DD-MM-YYYY format to prevent month/day transposition.
- Preserved raw Excel dataset untouched; wrote cleaned dataset separately.
- Retained all IQR-flagged Revenue/Total_Sales outliers because they represent valid high-price × high-quantity transactions.
- Verified Total_Sales == Unit_Price × Units_Sold and Revenue == Total_Sales × (1 - Discount/100) across all rows.
- Engineered 20 temporal, pricing, inventory-status, and flag features for BI & ML.
- Documented Holiday_Flag pattern, Product_ID reuse, and independent Promo/Discount pairing without altering source facts.
