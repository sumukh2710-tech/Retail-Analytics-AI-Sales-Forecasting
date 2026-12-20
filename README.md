# Retail Analytics & AI-Powered Sales Forecasting System

[![Live App](https://img.shields.io/badge/Live%20Demo-Streamlit%20App-0D9488?style=for-the-badge&logo=streamlit&logoColor=white)](https://retail-analytics-ai-sales-forecasting-sumukh.streamlit.app/)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Repository-0F2942?style=for-the-badge&logo=github&logoColor=white)](https://github.com/sumukh2710-tech/Retail-Analytics-AI-Sales-Forecasting)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge)](LICENSE)

An end-to-end **Retail Sales Analytics, Machine Learning & AI-Powered Forecasting System** built with Python, Scikit-learn, Statsmodels, XGBoost, Plotly, and Streamlit. It transforms **73,000 retail sales records** across **8 Indian stores, 4 regions, 5 categories, and 20 brands (Jan 2023 – Dec 2024)** into an interactive, enterprise-grade decision-support platform.

**Live Dashboard:** https://retail-analytics-ai-sales-forecasting-sumukh.streamlit.app/

---

## Project Overview

Modern retail chains generate massive transaction logs across multiple locations, categories, and promotional programs. Without unified analytics and predictive modeling, leadership relies on backward-looking spreadsheets for inventory planning, pricing, and regional expansion.

This system delivers a complete, reproducible pipeline:

```text
Raw Excel Dataset (73,000 rows)
    → Data Validation, Cleaning & Feature Engineering (39 features)
    → Exploratory Data Analysis & Anomaly Governance
    → Multi-Model Time-Series & ML Forecasting (ARIMA, SARIMA, ETS, Random Forest, XGBoost)
    → Unsupervised Store Segmentation (K-Means + Elbow + Silhouette)
    → Rule-Based AI Business Insights (Facts vs Strategic Recommendations)
    → 9-Page Interactive Streamlit BI Dashboard + Exports
```

---

## Problem Statement

1. Track multi-store, multi-category, and regional sales performance dynamically without manual spreadsheet aggregation.
2. Quantify the revenue impact of discounts, promotions, holidays, payment modes, and customer types.
3. Forecast future daily and monthly revenue accurately while preventing temporal data leakage.
4. Segment retail stores objectively into performance tiers to tailor inventory and promotional strategies.
5. Translate quantitative findings into structured, actionable management recommendations without relying on paid external AI APIs.

---

## Key Objectives

- **Descriptive BI**: Monitor KPIs, trends, product mix, store rankings, customer segments, and inventory exposure.
- **Data Quality Governance**: Reconcile revenue equations, flag outliers without deleting valid large orders, and document domain anomalies.
- **Predictive Analytics**: Compare classical statistical and gradient-boosted ML forecasting models on strict chronological holdouts (30 / 60 / 90-day horizons).
- **Store Segmentation**: Apply standardized K-Means clustering validated with Elbow & Silhouette analysis.
- **Decision Support**: Serve all analytics, forecasts, insights, and CSV/JSON exports in a fast, cached Streamlit web app.

---

## Dataset Description

- **Source File**: `data/Retail_Sales_Data.xlsx` (canonical copy preserved untouched; cleaned copy stored as `data/cleaned_retail_sales.parquet`)
- **Duration**: January 1, 2023 – December 31, 2024 (**731 consecutive calendar days**, 0 gaps)
- **Records**: **73,000** rows × **19** raw columns → **39** columns after feature engineering
- **Entities**:
  - **8 Stores**: Mumbai, Bangalore, Delhi, Chennai, Pune, Hyderabad, Kolkata, Ahmedabad
  - **4 Regions**: West (3 stores), South (3 stores), North (1 store), East (1 store)
  - **5 Categories / 15 Subcategories / 20 Brands / 998 Product IDs**
  - **2 Customer Types**: Returning (60.0%), New (40.0%)
  - **4 Payment Modes**: Credit Card, Debit Card, UPI, Cash
- **Data Quality Findings (Documented Transparently)**:
  - `0` missing values, `0` exact duplicate rows, `0` invalid negative prices/units/stock.
  - `Total_Sales == Unit_Price × Units_Sold` verified with max difference `0.000000`.
  - `Revenue == Total_Sales × (1 - Discount_Percentage / 100)` verified with max difference `0.0005`.
  - `937` IQR-flagged high-value Revenue outliers (`1.28%`) were **retained** as legitimate large-ticket × high-volume sales.
  - `Holiday_Flag == 1` falls on days `10–12` (Jan–Sep) and `10–31` (Oct–Dec) — documented as a synthetic pattern caveat.
  - All `998` `Product_ID` codes appear across multiple categories/brands in the raw data — flagged in governance notes.
  - `Promotion_Applied == 'Yes'` occurs across all discount tiers including `0%` discount.

---

## Technology Stack

| Layer | Libraries / Tools |
|---|---|
| **Programming** | Python 3.11+ (tested on 3.13.9) |
| **Data Processing** | Pandas, NumPy, OpenPyXL, PyArrow |
| **Visualization** | Plotly, Matplotlib, Seaborn |
| **Machine Learning** | Scikit-learn (Random Forest, K-Means, StandardScaler), XGBoost |
| **Time-Series Forecasting** | Statsmodels (ARIMA / SARIMAX, Holt-Winters Exponential Smoothing, Seasonal Decomposition) |
| **Web Application** | Streamlit, Custom Enterprise CSS |
| **Persistence & Testing** | Joblib, Parquet, JSON, Pytest, Streamlit AppTest |
| **Deployment** | Git, GitHub, Streamlit Community Cloud |

---

## Project Architecture

```text
Retail-Analytics-AI-Sales-Forecasting/
├── app.py                              # Main Streamlit entry point & landing overview
├── requirements.txt                    # Deployment dependencies
├── README.md                           # Project documentation
├── LICENSE                             # MIT License
├── .gitignore
├── .streamlit/
│   └── config.toml                     # Enterprise Navy & Teal theme config
├── data/
│   ├── Retail_Sales_Data.xlsx          # Original Excel dataset (6.98 MB)
│   └── cleaned_retail_sales.parquet    # Cleaned dataset with 20 engineered features
├── src/
│   ├── config.py                       # Paths, palette, INR formatting helpers
│   ├── data_loader.py                  # Excel/CSV/Parquet loader & schema validator
│   ├── preprocessing.py                # Cleaning, reconciliation, outlier flags, feature engineering
│   ├── eda.py                          # Comprehensive EDA summary generator
│   ├── sales_analytics.py              # Interactive filters, KPIs, trends & breakdowns
│   ├── model_evaluation.py             # MAE, RMSE, zero-safe MAPE, R², model ranking
│   ├── forecasting.py                  # ARIMA, SARIMA, ETS, Random Forest, XGBoost engine
│   ├── store_segmentation.py           # K-Means clustering, Elbow & Silhouette analysis
│   ├── business_insights.py            # Rule-based Facts-vs-Recommendations engine
│   ├── export.py                       # CSV & JSON download serializers
│   └── ui_components.py                # Shared CSS, KPI cards, Plotly theme, sidebar filters
├── pages/
│   ├── 1_Executive_Overview.py
│   ├── 2_Sales_Analytics.py
│   ├── 3_Product_Analytics.py
│   ├── 4_Store_Performance.py
│   ├── 5_Customer_Insights.py
│   ├── 6_AI_Forecasting.py
│   ├── 7_Store_Segmentation.py
│   ├── 8_AI_Insights.py
│   └── 9_Data_Explorer.py
├── scripts/
│   └── run_pipeline.py                 # End-to-end training, report & chart generation
├── models/
│   ├── forecasting_models.joblib       # Persisted daily & monthly fitted models
│   └── store_kmeans.joblib             # Persisted StandardScaler + K-Means model
├── reports/
│   ├── data_quality_report.json
│   ├── preprocessing_summary.md
│   ├── eda_summary.json
│   ├── forecast_metrics.json
│   ├── forecast_results.json
│   ├── store_segmentation.json
│   └── business_insights.json
├── assets/                             # Charts embedded in README
└── tests/
    └── test_system.py                  # 13 automated Pytest tests
```

---

## Implemented Features (9 Interactive Pages)

1. **Executive Overview**: Dynamic KPI cards (Revenue, Gross Sales, Units, Avg Revenue/Record, YoY Growth, Stores, Ratings, Low-Stock %), KPI formula documentation, monthly trend, category share, regional & store rankings.
2. **Sales Analytics**: Daily (+ configurable rolling avg), weekly, monthly, quarterly & YoY trends; promotion effectiveness, discount tier analysis, holiday vs non-holiday comparison, day-of-week & weekend run-rate.
3. **Product Analytics**: Category & subcategory treemap, 20-brand revenue & avg price analysis, Top 10 & Bottom 10 Product IDs, stock status pie chart, and low-stock category exposure.
4. **Store Performance**: Revenue vs units bubble plot, total vs per-store regional comparison, rating benchmarks, Store × Category heatmap, full sortable store table.
5. **Customer Insights**: Returning vs New customer mix, payment-mode distribution, category & payment cross-tabs, monthly cohort trends.
6. **AI Sales Forecasting**: Pre-trained cached models for instant load + live Scope forecasting (All / Region / Store), Daily & Monthly modes, 30/60/90-day projections, 95% confidence bands, seasonal decomposition, holdout actual-vs-predicted overlay, and CSV export.
7. **Store Segmentation**: Elbow inertia plot, Silhouette score chart, interactive `k` slider (`2–6`), normalized KPI comparison, segment scatter map, actionable recommendations per tier, CSV/JSON export.
8. **AI Business Insights**: Zero-API rule-based insights engine strictly separating **Calculated Facts** from **Management Recommendations**, domain filter, and CSV/JSON export.
9. **Data Explorer**: Live search across 73,000 rows, column selector, summary statistics, interactive Data Quality Report viewer, Preprocessing Summary viewer, and filtered CSV/JSON exports.

---

## Visual Highlights

### Monthly Revenue Trend (Jan 2023 – Dec 2024)
![Monthly Revenue Trend](assets/monthly_revenue_trend.png)

### Category & Store Performance
![Category and Store Performance](assets/category_store_performance.png)

### Daily Revenue Forecast & Model RMSE Comparison
![Forecast Model Comparison](assets/forecast_model_comparison.png)

### K-Means Store Segmentation (`k = 3`, Silhouette = `0.3819`)
![Store Segmentation](assets/store_segmentation.png)

---

## Machine Learning & Forecasting Methodology

### Time-Series Forecasting
- **Aggregation**: Complete gap-free daily (`731` points) and month-end (`24` points) revenue series.
- **Validation**: Strict **chronological train/test split** (no random shuffling, no future leakage).
  - Daily holdout: last `60` days (`671` train / `60` test)
  - Monthly holdout: last `6` months (`18` train / `6` test)
- **Feature Engineering for ML Models**: Calendar encodings (`sin/cos` day-of-week & month, `days_in_month`, weekend indicator), strictly lagged values (`lag_1, 7, 14, 28` daily; `lag_1, 2, 3, 6` monthly), and shifted rolling means/stds. Multi-step forecasting runs **recursively** using only past observations and prior predictions.
- **Uncertainty**: Analytical 95% state-space intervals for ARIMA/SARIMA; residual/RMSE-based 95% intervals for Exponential Smoothing, Random Forest, and XGBoost.
- **Persistence**: Best and comparative models saved via Joblib (`models/forecasting_models.joblib`) so dashboard loads remain instant.

### Actual Model Evaluation Results (Chronological Holdout)

#### Daily Revenue Forecasting (Holdout: 60 Days)
| Rank | Model | MAE (₹) | RMSE (₹) | MAPE (%) | R² |
|---:|---|---:|---:|---:|---:|
| **1** | **ARIMA** `(2,0,1)` | **₹55,51,924** | **₹66,97,292** | **9.98%** | -0.0014 |
| 2 | SARIMA `(1,0,1)(1,0,1,7)` | ₹55,51,699 | ₹67,00,595 | 9.98% | -0.0024 |
| 3 | Random Forest | ₹56,78,303 | ₹67,65,678 | 10.29% | -0.0220 |
| 4 | Exponential Smoothing (HW) | ₹56,52,970 | ₹67,68,268 | 10.22% | -0.0228 |
| 5 | XGBoost | ₹58,46,388 | ₹70,15,644 | 10.58% | -0.0989 |

#### Monthly Revenue Forecasting (Holdout: 6 Months)
| Rank | Model | MAE (₹) | RMSE (₹) | MAPE (%) | R² |
|---:|---|---:|---:|---:|---:|
| **1** | **Exponential Smoothing (Damped)** | **₹4,66,38,385** | **₹5,18,06,315** | **2.65%** | -0.5454 |
| 2 | XGBoost | ₹4,68,72,670 | ₹5,58,43,197 | 2.65% | -0.7956 |
| 3 | Random Forest | ₹4,96,96,875 | ₹5,82,26,433 | 2.82% | -0.9522 |
| 4 | ARIMA `(1,0,0)` | ₹5,04,88,947 | ₹5,97,92,272 | 2.86% | -1.0586 |
| 5 | SARIMA `(1,0,0)(0,0,1,12)` | ₹6,18,97,311 | ₹7,06,99,269 | 3.51% | -1.8781 |

> **Analytical Interpretation**: The underlying daily/monthly revenue series is stationary and nearly mean-reverting with low autocorrelation. Consequently, **MAPE is strong (9.98% daily / 2.65% monthly)**, while `R²` stays near or below zero because complex models cannot outperform the flat mean on random white-noise variation. That explains why parsimonious statistical baselines (ARIMA daily, Damped Exponential Smoothing monthly) edge out tree ensembles — a textbook finding in retail time-series modeling.

### K-Means Store Segmentation (`k = 3`, Silhouette = `0.3819`)
| Segment | Stores | Avg Store Revenue | Avg Units Sold | Avg Rating | Avg Discount |
|---|---|---:|---:|---:|---:|
| **High-Performing** | Delhi, Bangalore, Mumbai, Chennai | ₹518.62 Cr | 2,28,277 | 4.251 | 10.04% |
| **Average-Performing** | Pune, Kolkata | ₹513.49 Cr | 2,28,559 | 4.247 | 10.01% |
| **Low-Performing** | Ahmedabad, Hyderabad | ₹505.95 Cr | 2,23,539 | 4.250 | 9.94% |

---

## Key Business Findings (Actual Dataset Calculations)

- **Total Revenue**: **₹4,113.38 Cr** net after **₹457.43 Cr** in discounts (**10.01%** effective discount leakage on ₹4,570.81 Cr gross sales).
- **Year-over-Year Trend**: Revenue moved **-0.72%** from 2023 to 2024.
- **Category Leader**: **Electronics** leads at **₹831.85 Cr** (`20.22%` share), slightly ahead of **Sports** at **₹816.63 Cr** (`19.85%`).
- **Store Leader**: **Delhi (`STR_103`, North)** leads at **₹522.31 Cr** (`12.70%`), while **Hyderabad (`STR_106`, South)** trails at **₹504.08 Cr** (`12.25%`).
- **Regional Normalization**: **West** leads total revenue (**₹1,540.99 Cr**, 3 stores), while **North** leads revenue **per store** (**₹522.31 Cr**, 1 store).
- **Customer & Payment Mix**: Returning customers contribute **60.0%** of records; all 4 payment modes (Credit Card, Debit Card, UPI, Cash) are closely balanced (~25% each).
- **Inventory Exposure**: **8,039 records (`11.01%`)** occur below the 100-unit stock threshold.

---

## Local Installation & Execution

```bash
# 1. Clone the repository
git clone https://github.com/sumukh2710-tech/Retail-Analytics-AI-Sales-Forecasting.git
cd Retail-Analytics-AI-Sales-Forecasting

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Re-run the end-to-end preprocessing, ML training & reporting pipeline
python scripts/run_pipeline.py

# 4. Run the automated test suite
pytest tests/test_system.py -v

# 5. Launch the Streamlit dashboard
streamlit run app.py
```

---

## GitHub Publishing Commands

```bash
git init
git add .
git commit -m "Initial commit - Retail Analytics AI Sales Forecasting"
git branch -M main
git remote add origin YOUR_GITHUB_REPOSITORY_URL
git push -u origin main
```

---

## Streamlit Community Cloud Deployment

1. Push the repository to GitHub (`Retail-Analytics-AI-Sales-Forecasting`).
2. Visit [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **New app**.
4. Select repository: `Retail-Analytics-AI-Sales-Forecasting`.
5. Select branch: `main`.
6. Set main file path: `app.py`.
7. Click **Deploy** (no API keys or secrets required).
8. Verify all 9 dashboard pages load cleanly.

---

## Future Enhancements

- Connect live POS/ERP databases via SQLAlchemy/PostgreSQL for automated daily ingestion.
- Replace synthetic `Holiday_Flag` with an authoritative national/state festival calendar (Diwali, Dussehra, Christmas, etc.) and exogenous marketing spend features.
- Standardize unique SKU identifiers in the product master table to enable true SKU-level demand forecasting and safety-stock optimization.
- Add optional LLM natural-language Q&A layer for executive ad-hoc queries.
- Configure GitHub Actions CI for automated Pytest verification on pull requests.

---

## License

This project is licensed under the [MIT License](LICENSE).
