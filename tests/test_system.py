"""Comprehensive Pytest suite for Retail Analytics & AI Sales Forecasting System."""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.business_insights import generate_business_insights
from src.config import (
    CLEANED_PARQUET_PATH,
    DATA_QUALITY_REPORT_PATH,
    FORECAST_METRICS_PATH,
    FORECAST_RESULTS_PATH,
    SEGMENTATION_REPORT_PATH,
)
from src.data_loader import load_cleaned_dataset, load_raw_dataset, validate_dataset_structure
from src.eda import compute_overall_summary, run_full_eda
from src.export import dataframe_to_csv_bytes, forecast_dict_to_dataframe, insights_to_dataframe, object_to_json_bytes
from src.forecasting import prepare_time_series, train_and_evaluate_models
from src.model_evaluation import build_comparison_table, evaluate_predictions, safe_mape, select_best_model
from src.preprocessing import clean_and_engineer_features, detect_iqr_outliers, validate_revenue_equations
from src.sales_analytics import apply_filters, calculate_kpis, category_performance, store_performance
from src.store_segmentation import run_store_segmentation


@pytest.fixture(scope="module")
def cleaned_df() -> pd.DataFrame:
    return load_cleaned_dataset(auto_build=False)


def test_raw_dataset_loads_and_validates():
    df = load_raw_dataset()
    assert len(df) == 73000
    status = validate_dataset_structure(df)
    assert status["valid"] is True
    assert status["missing_required_columns"] == []


def test_cleaned_dataset_integrity(cleaned_df: pd.DataFrame):
    assert CLEANED_PARQUET_PATH.exists()
    assert len(cleaned_df) == 73000
    assert cleaned_df.isna().sum().sum() == 0
    assert pd.api.types.is_datetime64_any_dtype(cleaned_df["Date"])
    assert cleaned_df["Date"].min() == pd.Timestamp("2023-01-01")
    assert cleaned_df["Date"].max() == pd.Timestamp("2024-12-31")
    assert cleaned_df["Date"].nunique() == 731

    # Engineered date & business columns must exist
    for col in [
        "Year", "Month", "Month_Name", "Quarter", "Week", "Day",
        "Day_Name", "Is_Weekend", "Year_Month", "Discount_Amount",
        "Stock_Status", "Is_Revenue_Outlier",
    ]:
        assert col in cleaned_df.columns


def test_revenue_equations_reconcile(cleaned_df: pd.DataFrame):
    res = validate_revenue_equations(cleaned_df)
    assert res["all_reconciled"] is True
    assert res["total_sales_mismatches"] == 0
    assert res["revenue_mismatches"] == 0


def test_outlier_flagging_retains_rows(cleaned_df: pd.DataFrame):
    mask, info = detect_iqr_outliers(cleaned_df["Revenue"])
    assert len(mask) == len(cleaned_df)
    assert info["outlier_count"] == int(mask.sum())
    assert info["outlier_count"] > 0


def test_preprocessing_handles_missing_and_duplicates(cleaned_df: pd.DataFrame):
    sample = cleaned_df.head(50)[
        [
            "Date", "Store_ID", "Store_Location", "Product_ID", "Product_Category",
            "Product_Subcategory", "Brand", "Unit_Price", "Units_Sold", "Total_Sales",
            "Discount_Percentage", "Revenue", "Customer_Type", "Payment_Mode",
            "Promotion_Applied", "Stock_On_Hand", "Store_Rating", "Region", "Holiday_Flag",
        ]
    ].copy()
    sample["Date"] = sample["Date"].dt.strftime("%d-%m-%Y")
    # Introduce 1 duplicate and 1 missing numeric value
    sample = pd.concat([sample, sample.iloc[[0]]], ignore_index=True)
    sample.loc[2, "Unit_Price"] = np.nan

    out, report = clean_and_engineer_features(sample)
    assert report["duplicates_found"] == 1
    assert report["total_missing_before"] == 1
    assert report["total_missing_after"] == 0
    assert len(out) == 50


def test_eda_summary_consistency(cleaned_df: pd.DataFrame):
    ov = compute_overall_summary(cleaned_df)
    assert ov["records"] == 73000
    assert ov["num_stores"] == 8
    assert ov["num_regions"] == 4
    assert ov["num_categories"] == 5
    assert np.isclose(ov["total_revenue"], cleaned_df["Revenue"].sum(), rtol=1e-6)

    full = run_full_eda(cleaned_df, save_json=False)
    assert "products" in full and "stores" in full and "time_series" in full
    assert len(full["products"]["top_10_products"]) == 10


def test_interactive_filters_and_kpis(cleaned_df: pd.DataFrame):
    sub = apply_filters(
        cleaned_df,
        date_range=(date(2024, 1, 1), date(2024, 12, 31)),
        regions=["South"],
        categories=["Electronics"],
    )
    assert not sub.empty
    assert (sub["Year"] == 2024).all()
    assert (sub["Region"] == "South").all()
    assert (sub["Product_Category"] == "Electronics").all()

    kpis = calculate_kpis(sub)
    assert np.isclose(kpis["total_revenue"], sub["Revenue"].sum())
    assert kpis["num_stores"] == 3  # Bangalore, Chennai, Hyderabad
    assert kpis["num_records"] == len(sub)

    empty = apply_filters(cleaned_df, regions=["NonExistent"])
    assert empty.empty
    assert calculate_kpis(empty)["total_revenue"] == 0.0


def test_category_and_store_aggregations(cleaned_df: pd.DataFrame):
    cat_df = category_performance(cleaned_df)
    assert len(cat_df) == 5
    assert np.isclose(cat_df["Share_Pct"].sum(), 100.0, atol=0.05)

    st_df = store_performance(cleaned_df)
    assert len(st_df) == 8
    assert np.isclose(st_df["Revenue"].sum(), cleaned_df["Revenue"].sum(), rtol=1e-6)


def test_model_evaluation_zero_safe_mape():
    y_true = [0.0, 100.0, 200.0]
    y_pred = [10.0, 110.0, 180.0]
    mape = safe_mape(y_true, y_pred)
    assert np.isclose(mape, 10.0)

    ev = evaluate_predictions(y_true, y_pred, "TestModel")
    assert ev["model"] == "TestModel"
    assert ev["mae"] > 0
    assert ev["rmse"] > 0

    tbl = build_comparison_table([
        {"model": "A", "mae": 10, "rmse": 20, "mape_pct": 5, "r2": 0.5},
        {"model": "B", "mae": 8, "rmse": 15, "mape_pct": 4, "r2": 0.7},
    ])
    assert tbl.iloc[0]["Model"] == "B"
    assert select_best_model([{"model": "A", "rmse": 20}, {"model": "B", "rmse": 15}]) == "B"


def test_saved_forecasting_artifacts_exist_and_valid():
    assert FORECAST_METRICS_PATH.exists()
    assert FORECAST_RESULTS_PATH.exists()
    data = json.loads(FORECAST_RESULTS_PATH.read_text(encoding="utf-8"))
    for key in ("daily", "monthly"):
        assert key in data
        block = data[key]
        assert block["best_model"] in block["future_forecasts"]
        assert len(block["metrics"]) >= 4
        assert len(block["test_actuals"]) == block["test_size"]
        fc = block["future_forecasts"][block["best_model"]]
        assert len(fc["mean"]) == block["horizon"]
        assert all(v >= 0 for v in fc["mean"])


def test_time_series_prep_and_store_forecast(cleaned_df: pd.DataFrame):
    s = prepare_time_series(cleaned_df, freq="D", scope_type="Store", scope_value="Mumbai")
    assert len(s) == 731
    assert s.index.is_monotonic_increasing
    assert (s >= 0).all()

    res = train_and_evaluate_models(s, freq="D", test_size=21, future_horizon=30)
    assert res["best_model"] in res["future_forecasts"]
    assert len(res["future_dates"]) == 30


def test_store_segmentation_outputs(cleaned_df: pd.DataFrame):
    seg = run_store_segmentation(cleaned_df, n_clusters=3, save_outputs=False)
    assert seg["n_stores"] == 8
    assert seg["chosen_k"] == 3
    assert len(seg["store_table"]) == 8
    assert len(seg["cluster_profiles"]) == 3
    assert -1.0 <= seg["chosen_silhouette"] <= 1.0
    assert SEGMENTATION_REPORT_PATH.exists()


def test_business_insights_and_exports(cleaned_df: pd.DataFrame):
    insights = generate_business_insights(cleaned_df)
    assert len(insights) >= 6
    for item in insights:
        assert "fact" in item and len(item["fact"]) > 10
        assert "recommendation" in item and len(item["recommendation"]) > 10

    empty_ins = generate_business_insights(cleaned_df.iloc[0:0])
    assert len(empty_ins) == 1

    csv_bytes = dataframe_to_csv_bytes(insights_to_dataframe(insights))
    assert len(csv_bytes) > 100
    json_bytes = object_to_json_bytes(insights)
    assert len(json_bytes) > 100

    fc_data = json.loads(FORECAST_RESULTS_PATH.read_text(encoding="utf-8"))
    fc_df = forecast_dict_to_dataframe(fc_data["daily"], fc_data["daily"]["best_model"])
    assert len(fc_df) == 90
    assert DATA_QUALITY_REPORT_PATH.exists()
