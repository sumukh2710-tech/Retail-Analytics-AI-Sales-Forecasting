"""Reusable Excel, CSV, and Parquet dataset loader with validation."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import pandas as pd

from src.config import (
    CLEANED_PARQUET_PATH,
    FALLBACK_EXCEL_PATH,
    RAW_EXCEL_PATH,
    REQUIRED_COLUMNS,
)


def resolve_raw_dataset_path(custom_path: Optional[Union[str, Path]] = None) -> Path:
    """Locate the raw retail dataset without fabricating replacement data."""
    if custom_path is not None:
        path = Path(custom_path)
        if not path.exists():
            raise FileNotFoundError(f"Specified dataset file not found: {path}")
        return path

    for candidate in (RAW_EXCEL_PATH, FALLBACK_EXCEL_PATH):
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        "Raw retail dataset not found. Expected at "
        f"'{RAW_EXCEL_PATH}' or '{FALLBACK_EXCEL_PATH}'."
    )


def load_raw_dataset(
    path: Optional[Union[str, Path]] = None,
    sheet_name: Union[str, int] = 0,
) -> pd.DataFrame:
    """Load the original Excel or CSV retail sales dataset."""
    file_path = resolve_raw_dataset_path(path)
    suffix = file_path.suffix.lower()

    if suffix in (".xlsx", ".xls"):
        df = pd.read_excel(file_path, sheet_name=sheet_name, engine="openpyxl")
    elif suffix == ".csv":
        df = pd.read_csv(file_path)
    elif suffix == ".parquet":
        df = pd.read_parquet(file_path)
    else:
        raise ValueError(f"Unsupported dataset format: {suffix}. Use .xlsx, .csv, or .parquet.")

    validate_dataset_structure(df)
    return df


def validate_dataset_structure(df: pd.DataFrame) -> dict:
    """Validate that required schema columns exist and the dataframe is non-empty."""
    if df is None or df.empty:
        raise ValueError("Loaded dataset is empty.")

    actual_cols = [str(c).strip() for c in df.columns]
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in actual_cols]
    extra_cols = [c for c in actual_cols if c not in REQUIRED_COLUMNS]

    if missing_cols:
        raise ValueError(
            f"Dataset is missing required columns: {missing_cols}. "
            f"Available columns: {actual_cols}"
        )

    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "missing_required_columns": missing_cols,
        "extra_columns": extra_cols,
        "valid": True,
    }


def load_cleaned_dataset(auto_build: bool = True) -> pd.DataFrame:
    """Load the cleaned parquet dataset, running preprocessing if missing."""
    if CLEANED_PARQUET_PATH.exists():
        df = pd.read_parquet(CLEANED_PARQUET_PATH)
        if not pd.api.types.is_datetime64_any_dtype(df["Date"]):
            df["Date"] = pd.to_datetime(df["Date"])
        return df

    if not auto_build:
        raise FileNotFoundError(
            f"Cleaned dataset not found at {CLEANED_PARQUET_PATH}. Run preprocessing pipeline first."
        )

    from src.preprocessing import run_preprocessing_pipeline

    cleaned_df, _, _ = run_preprocessing_pipeline(save_outputs=True, save_csv=False)
    return cleaned_df


def get_dataset_summary(df: pd.DataFrame) -> dict:
    """Return high-level metadata about a loaded dataset."""
    date_series = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "date_min": str(date_series.min().date()) if date_series.notna().any() else None,
        "date_max": str(date_series.max().date()) if date_series.notna().any() else None,
        "unique_dates": int(date_series.nunique()),
        "stores": int(df["Store_ID"].nunique()),
        "products": int(df["Product_ID"].nunique()),
        "categories": int(df["Product_Category"].nunique()),
        "regions": int(df["Region"].nunique()),
        "memory_mb": round(float(df.memory_usage(deep=True).sum() / (1024 ** 2)), 2),
    }
