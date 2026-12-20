"""Download and export helpers for CSV and JSON deliverables."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to UTF-8 CSV bytes for Streamlit downloads."""
    return df.to_csv(index=False).encode("utf-8")


def object_to_json_bytes(obj: Any) -> bytes:
    """Serialize Python dicts/lists to formatted UTF-8 JSON bytes."""
    return json.dumps(obj, indent=2, default=str).encode("utf-8")


def forecast_dict_to_dataframe(forecast_result: dict, model_name: str) -> pd.DataFrame:
    """Convert future forecast results for a selected model into an exportable DataFrame."""
    fc = forecast_result.get("future_forecasts", {}).get(model_name, {})
    dates = forecast_result.get("future_dates", [])
    means = fc.get("mean", [])
    lowers = fc.get("lower", [])
    uppers = fc.get("upper", [])
    n = min(len(dates), len(means))
    return pd.DataFrame(
        {
            "Date": dates[:n],
            "Model": model_name,
            "Forecast_Revenue": means[:n],
            "Lower_95_CI": lowers[:n] if len(lowers) >= n else [None] * n,
            "Upper_95_CI": uppers[:n] if len(uppers) >= n else [None] * n,
        }
    )


def insights_to_dataframe(insights: list[dict]) -> pd.DataFrame:
    """Convert structured business insights into a clean tabular DataFrame."""
    return pd.DataFrame(insights)
