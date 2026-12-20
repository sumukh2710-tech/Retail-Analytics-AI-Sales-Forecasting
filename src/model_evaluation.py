"""Regression and time-series model evaluation utilities."""

from __future__ import annotations

from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def safe_mape(y_true: Iterable[float], y_pred: Iterable[float], eps: float = 1e-8) -> float:
    """Compute Mean Absolute Percentage Error (%), safely skipping zero actuals."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.abs(yt) > eps
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs((yt[mask] - yp[mask]) / yt[mask])) * 100.0)


def evaluate_predictions(
    y_true: Iterable[float],
    y_pred: Iterable[float],
    model_name: str = "",
) -> Dict[str, float | str | None]:
    """Compute MAE, RMSE, zero-safe MAPE, and R² for forecast evaluation."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)

    if len(yt) == 0 or len(yt) != len(yp):
        raise ValueError("y_true and y_pred must be non-empty and equal length.")

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    mape = safe_mape(yt, yp)
    r2 = float(r2_score(yt, yp)) if len(yt) >= 2 and np.std(yt) > 0 else None

    return {
        "model": model_name,
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "mape_pct": round(mape, 2) if np.isfinite(mape) else None,
        "r2": round(r2, 4) if r2 is not None else None,
    }


def build_comparison_table(metrics_list: List[dict]) -> pd.DataFrame:
    """Return a clean model comparison DataFrame ranked by RMSE ascending."""
    if not metrics_list:
        return pd.DataFrame(columns=["Model", "MAE", "RMSE", "MAPE (%)", "R²", "Status"])

    rows = []
    for m in metrics_list:
        rows.append(
            {
                "Model": m.get("model", "Unknown"),
                "MAE": m.get("mae"),
                "RMSE": m.get("rmse"),
                "MAPE (%)": m.get("mape_pct"),
                "R²": m.get("r2"),
                "Fit Notes": m.get("notes", ""),
            }
        )
    df = pd.DataFrame(rows).sort_values("RMSE", ascending=True, na_position="last").reset_index(drop=True)
    df.insert(0, "Rank", range(1, len(df) + 1))
    return df


def select_best_model(metrics_list: List[dict], primary_metric: str = "rmse") -> str:
    """Select the model name with the lowest error on the chosen metric."""
    valid = [m for m in metrics_list if m.get(primary_metric) is not None and np.isfinite(m.get(primary_metric))]
    if not valid:
        raise ValueError("No valid model metrics available for selection.")
    best = min(valid, key=lambda x: float(x[primary_metric]))
    return str(best["model"])
