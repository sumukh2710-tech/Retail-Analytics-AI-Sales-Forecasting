"""Leak-free time-series & ML sales forecasting engine.

Models compared:
1. ARIMA (statsmodels)
2. SARIMA (statsmodels)
3. Exponential Smoothing / Holt-Winters (statsmodels)
4. Random Forest Regressor (scikit-learn)
5. XGBoost Regressor (optional if xgboost installed)
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.config import (
    FORECAST_METRICS_PATH,
    FORECAST_RESULTS_PATH,
    MODELS_DIR,
    ensure_directories,
)
from src.model_evaluation import evaluate_predictions, select_best_model

try:
    from xgboost import XGBRegressor

    HAS_XGBOOST = True
except ImportError:  # pragma: no cover
    XGBRegressor = None
    HAS_XGBOOST = False

warnings.filterwarnings("ignore")

DEFAULT_MODEL_BUNDLE_PATH = MODELS_DIR / "forecasting_models.joblib"


def prepare_time_series(
    df: pd.DataFrame,
    freq: str = "D",
    scope_type: str = "All",
    scope_value: Optional[str] = None,
) -> pd.Series:
    """Aggregate Revenue chronologically with complete date index (no gaps).

    freq: 'D' (daily) or 'ME' (month-end).
    scope_type: 'All', 'Region', or 'Store'.
    """
    filtered = df
    if scope_type == "Region" and scope_value and scope_value != "All":
        filtered = df.loc[df["Region"] == scope_value]
    elif scope_type == "Store" and scope_value and scope_value != "All":
        filtered = df.loc[(df["Store_Location"] == scope_value) | (df["Store_ID"] == scope_value)]

    if filtered.empty:
        raise ValueError(f"No data available for {scope_type}={scope_value}.")

    if freq == "D":
        series = filtered.groupby("Date")["Revenue"].sum().sort_index()
        full_idx = pd.date_range(series.index.min(), series.index.max(), freq="D")
        series = series.reindex(full_idx, fill_value=0.0)
        series.index.name = "Date"
        series.name = "Revenue"
        return series

    if freq in ("M", "ME"):
        s = filtered.set_index("Date")["Revenue"].resample("ME").sum().sort_index()
        full_idx = pd.date_range(s.index.min(), s.index.max(), freq="ME")
        s = s.reindex(full_idx, fill_value=0.0)
        s.index.name = "Date"
        s.name = "Revenue"
        return s

    raise ValueError(f"Unsupported frequency '{freq}'. Use 'D' or 'ME'.")


def compute_seasonal_decomposition(series: pd.Series, period: Optional[int] = None) -> dict:
    """Decompose a revenue series into observed, trend, seasonal, and residual components."""
    n = len(series)
    if period is None:
        period = 7 if n >= 60 else 4
    if n < 2 * period:
        return {"available": False, "reason": f"Need at least {2 * period} observations, got {n}."}

    res = seasonal_decompose(series, model="additive", period=period, extrapolate_trend="freq")
    return {
        "available": True,
        "period": period,
        "dates": [d.strftime("%Y-%m-%d") for d in series.index],
        "observed": [round(float(x), 2) for x in res.observed.values],
        "trend": [round(float(x), 2) for x in res.trend.values],
        "seasonal": [round(float(x), 2) for x in res.seasonal.values],
        "residual": [round(float(x), 2) for x in res.resid.values],
    }


def _build_lag_features_frame(series: pd.Series, freq: str = "D") -> pd.DataFrame:
    """Construct leak-free calendar + lagged + rolling features strictly from past values."""
    df = pd.DataFrame({"y": series.astype(float)}, index=series.index)
    idx = df.index

    if freq == "D":
        lags = [1, 7, 14, 28]
        df["dow"] = idx.dayofweek
        df["is_weekend"] = (idx.dayofweek >= 5).astype(int)
        df["day"] = idx.day
        df["month"] = idx.month
        df["days_in_month"] = idx.days_in_month
        df["sin_dow"] = np.sin(2 * np.pi * idx.dayofweek / 7.0)
        df["cos_dow"] = np.cos(2 * np.pi * idx.dayofweek / 7.0)
        df["sin_month"] = np.sin(2 * np.pi * idx.month / 12.0)
        df["cos_month"] = np.cos(2 * np.pi * idx.month / 12.0)
        df["time_idx"] = np.arange(len(df), dtype=float)
        shifted = df["y"].shift(1)
        df["roll_mean_7"] = shifted.rolling(7).mean()
        df["roll_std_7"] = shifted.rolling(7).std().fillna(0.0)
        df["roll_mean_14"] = shifted.rolling(14).mean()
        df["roll_mean_28"] = shifted.rolling(28).mean()
    else:
        lags = [1, 2, 3, 6]
        df["month"] = idx.month
        df["quarter"] = idx.quarter
        df["days_in_month"] = idx.days_in_month
        df["sin_month"] = np.sin(2 * np.pi * idx.month / 12.0)
        df["cos_month"] = np.cos(2 * np.pi * idx.month / 12.0)
        df["time_idx"] = np.arange(len(df), dtype=float)
        shifted = df["y"].shift(1)
        df["roll_mean_3"] = shifted.rolling(3).mean()
        df["roll_std_3"] = shifted.rolling(3).std().fillna(0.0)

    for lag in lags:
        df[f"lag_{lag}"] = df["y"].shift(lag)

    return df


def _next_step_features(history: List[float], next_date: pd.Timestamp, time_idx: int, freq: str = "D") -> dict:
    """Compute a single future feature row strictly from previously observed/predicted values."""
    arr = np.asarray(history, dtype=float)
    row: dict = {}
    if freq == "D":
        row["dow"] = next_date.dayofweek
        row["is_weekend"] = int(next_date.dayofweek >= 5)
        row["day"] = next_date.day
        row["month"] = next_date.month
        row["days_in_month"] = next_date.days_in_month
        row["sin_dow"] = float(np.sin(2 * np.pi * next_date.dayofweek / 7.0))
        row["cos_dow"] = float(np.cos(2 * np.pi * next_date.dayofweek / 7.0))
        row["sin_month"] = float(np.sin(2 * np.pi * next_date.month / 12.0))
        row["cos_month"] = float(np.cos(2 * np.pi * next_date.month / 12.0))
        row["time_idx"] = float(time_idx)
        row["roll_mean_7"] = float(np.mean(arr[-7:]))
        row["roll_std_7"] = float(np.std(arr[-7:], ddof=1)) if len(arr) >= 7 else 0.0
        row["roll_mean_14"] = float(np.mean(arr[-14:]))
        row["roll_mean_28"] = float(np.mean(arr[-28:]))
        for lag in [1, 7, 14, 28]:
            row[f"lag_{lag}"] = float(arr[-lag])
    else:
        row["month"] = next_date.month
        row["quarter"] = next_date.quarter
        row["days_in_month"] = next_date.days_in_month
        row["sin_month"] = float(np.sin(2 * np.pi * next_date.month / 12.0))
        row["cos_month"] = float(np.cos(2 * np.pi * next_date.month / 12.0))
        row["time_idx"] = float(time_idx)
        row["roll_mean_3"] = float(np.mean(arr[-3:]))
        row["roll_std_3"] = float(np.std(arr[-3:], ddof=1)) if len(arr) >= 3 else 0.0
        for lag in [1, 2, 3, 6]:
            row[f"lag_{lag}"] = float(arr[-lag])
    return row


def _recursive_ml_predict(
    model,
    feature_cols: List[str],
    history_values: List[float],
    future_dates: pd.DatetimeIndex,
    start_time_idx: int,
    freq: str = "D",
) -> np.ndarray:
    """Generate leak-free recursive multi-step predictions for lag-based ML models."""
    history = list(map(float, history_values))
    preds = []
    for step, dt in enumerate(future_dates):
        row = _next_step_features(history, dt, start_time_idx + step, freq=freq)
        X_step = pd.DataFrame([row])[feature_cols]
        pred = max(0.0, float(model.predict(X_step)[0]))
        preds.append(pred)
        history.append(pred)
    return np.asarray(preds, dtype=float)


def _fit_and_forecast_arima(
    train: pd.Series,
    test_len: int,
    future_horizon: int,
    freq: str = "D",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict, object]:
    order = (1, 0, 1) if freq == "D" else (1, 0, 0)
    fit_eval = SARIMAX(
        train,
        order=order,
        trend="c",
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)
    test_pred = np.clip(fit_eval.forecast(steps=test_len).to_numpy(dtype=float), 0, None)

    full_series = train  # caller replaces when doing full refit
    return test_pred, np.array([]), np.array([]), np.array([]), {"order": order, "aic": round(float(fit_eval.aic), 2)}, fit_eval


def train_and_evaluate_models(
    series: pd.Series,
    freq: str = "D",
    test_size: Optional[int] = None,
    future_horizon: int = 90,
) -> dict:
    """Train ARIMA, SARIMA, Exponential Smoothing, Random Forest, and XGBoost on a series.

    Uses strict chronological train/test split and refits on full series for future forecasting.
    """
    n = len(series)
    if freq == "D":
        if n < 90:
            raise ValueError(f"Need at least 90 daily observations for reliable modeling, got {n}.")
        if test_size is None:
            test_size = min(60, max(14, int(n * 0.15)))
        seasonal_period = 7
        horizon = int(future_horizon)
    else:
        if n < 16:
            raise ValueError(f"Need at least 16 monthly observations, got {n}.")
        if test_size is None:
            test_size = min(6, max(3, int(n * 0.25)))
        seasonal_period = 12 if n >= 24 else 4
        horizon = min(int(future_horizon), 12)

    train = series.iloc[:-test_size]
    test = series.iloc[-test_size:]
    future_dates = pd.date_range(
        start=series.index[-1] + (pd.Timedelta(days=1) if freq == "D" else pd.offsets.MonthEnd(1)),
        periods=horizon,
        freq="D" if freq == "D" else "ME",
    )

    metrics: List[dict] = []
    test_preds: Dict[str, List[float]] = {}
    future_forecasts: Dict[str, dict] = {}
    trained_objects: Dict[str, object] = {}

    # ------------------------------------------------------------------
    # 1. ARIMA
    # ------------------------------------------------------------------
    arima_order = (2, 0, 1) if freq == "D" else (1, 0, 0)
    try:
        m_eval = SARIMAX(
            train,
            order=arima_order,
            trend="c",
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)
        pred_t = np.clip(m_eval.forecast(steps=len(test)).to_numpy(dtype=float), 0, None)
        ev = evaluate_predictions(test.values, pred_t, "ARIMA")
        ev["notes"] = f"order={arima_order}, AIC={m_eval.aic:,.1f}"
        metrics.append(ev)
        test_preds["ARIMA"] = [round(float(x), 2) for x in pred_t]

        m_full = SARIMAX(
            series,
            order=arima_order,
            trend="c",
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)
        fc_obj = m_full.get_forecast(steps=horizon)
        mean_fc = np.clip(fc_obj.predicted_mean.to_numpy(dtype=float), 0, None)
        ci = fc_obj.conf_int(alpha=0.05)
        lower_fc = np.clip(ci.iloc[:, 0].to_numpy(dtype=float), 0, None)
        upper_fc = np.clip(ci.iloc[:, 1].to_numpy(dtype=float), 0, None)
        future_forecasts["ARIMA"] = {
            "mean": [round(float(x), 2) for x in mean_fc],
            "lower": [round(float(x), 2) for x in lower_fc],
            "upper": [round(float(x), 2) for x in upper_fc],
            "ci_method": "Analytical 95% state-space interval",
        }
        trained_objects["ARIMA"] = m_full
    except Exception as exc:
        metrics.append({"model": "ARIMA", "mae": None, "rmse": None, "mape_pct": None, "r2": None, "notes": f"Failed: {exc}"})

    # ------------------------------------------------------------------
    # 2. SARIMA
    # ------------------------------------------------------------------
    if freq == "D":
        sarima_order = (1, 0, 1)
        sarima_seasonal = (1, 0, 1, 7)
    else:
        sarima_order = (1, 0, 0)
        sarima_seasonal = (0, 0, 1, 12) if len(train) >= 16 else (0, 0, 0, 0)
    try:
        m_eval = SARIMAX(
            train,
            order=sarima_order,
            seasonal_order=sarima_seasonal,
            trend="c",
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False, maxiter=100)
        pred_t = np.clip(m_eval.forecast(steps=len(test)).to_numpy(dtype=float), 0, None)
        ev = evaluate_predictions(test.values, pred_t, "SARIMA")
        ev["notes"] = f"order={sarima_order}, seasonal={sarima_seasonal}, AIC={m_eval.aic:,.1f}"
        metrics.append(ev)
        test_preds["SARIMA"] = [round(float(x), 2) for x in pred_t]

        m_full = SARIMAX(
            series,
            order=sarima_order,
            seasonal_order=sarima_seasonal,
            trend="c",
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False, maxiter=100)
        fc_obj = m_full.get_forecast(steps=horizon)
        mean_fc = np.clip(fc_obj.predicted_mean.to_numpy(dtype=float), 0, None)
        ci = fc_obj.conf_int(alpha=0.05)
        lower_fc = np.clip(ci.iloc[:, 0].to_numpy(dtype=float), 0, None)
        upper_fc = np.clip(ci.iloc[:, 1].to_numpy(dtype=float), 0, None)
        future_forecasts["SARIMA"] = {
            "mean": [round(float(x), 2) for x in mean_fc],
            "lower": [round(float(x), 2) for x in lower_fc],
            "upper": [round(float(x), 2) for x in upper_fc],
            "ci_method": "Analytical 95% seasonal state-space interval",
        }
        trained_objects["SARIMA"] = m_full
    except Exception as exc:
        metrics.append({"model": "SARIMA", "mae": None, "rmse": None, "mape_pct": None, "r2": None, "notes": f"Failed: {exc}"})

    # ------------------------------------------------------------------
    # 3. Exponential Smoothing (Holt-Winters)
    # ------------------------------------------------------------------
    try:
        use_seasonal = freq == "D" and len(train) >= 2 * seasonal_period
        es_kwargs = dict(trend="add", damped_trend=True)
        if use_seasonal:
            es_kwargs.update(seasonal="add", seasonal_periods=seasonal_period)
        elif freq == "ME" and len(train) >= 2 * 12:
            es_kwargs.update(seasonal="add", seasonal_periods=12)

        m_eval = ExponentialSmoothing(train, **es_kwargs).fit(optimized=True)
        pred_t = np.clip(m_eval.forecast(len(test)).to_numpy(dtype=float), 0, None)
        ev = evaluate_predictions(test.values, pred_t, "Exponential Smoothing")
        ev["notes"] = f"Holt-Winters damped trend, seasonal={'yes' if 'seasonal' in es_kwargs else 'no'}"
        metrics.append(ev)
        test_preds["Exponential Smoothing"] = [round(float(x), 2) for x in pred_t]

        m_full = ExponentialSmoothing(series, **es_kwargs).fit(optimized=True)
        mean_fc = np.clip(m_full.forecast(horizon).to_numpy(dtype=float), 0, None)
        resid_std = float(np.std(m_full.resid, ddof=1)) if len(m_full.resid) > 2 else float(ev["rmse"])
        spread = 1.96 * resid_std * np.sqrt(1 + np.arange(horizon) * (0.01 if freq == "D" else 0.05))
        future_forecasts["Exponential Smoothing"] = {
            "mean": [round(float(x), 2) for x in mean_fc],
            "lower": [round(float(max(0.0, v)), 2) for v in (mean_fc - spread)],
            "upper": [round(float(v), 2) for v in (mean_fc + spread)],
            "ci_method": "Residual-based 95% empirical interval",
        }
        trained_objects["Exponential Smoothing"] = m_full
    except Exception as exc:
        metrics.append({"model": "Exponential Smoothing", "mae": None, "rmse": None, "mape_pct": None, "r2": None, "notes": f"Failed: {exc}"})

    # Prepare leak-free supervised features for tree models
    feat_df = _build_lag_features_frame(series, freq=freq).dropna()
    feature_cols = [c for c in feat_df.columns if c != "y"]
    test_start_date = test.index[0]
    train_feat = feat_df.loc[feat_df.index < test_start_date]
    test_feat = feat_df.loc[feat_df.index >= test_start_date]
    history_pre_test = series.loc[series.index < test_start_date].tolist()
    start_idx_test = int(train_feat["time_idx"].max() + 1)
    start_idx_future = int(feat_df["time_idx"].max() + 1)

    # ------------------------------------------------------------------
    # 4. Random Forest Regressor
    # ------------------------------------------------------------------
    try:
        rf_params = dict(
            n_estimators=200 if freq == "D" else 150,
            max_depth=8 if freq == "D" else 4,
            min_samples_leaf=4 if freq == "D" else 2,
            random_state=42,
            n_jobs=-1,
        )
        rf_eval = RandomForestRegressor(**rf_params)
        rf_eval.fit(train_feat[feature_cols], train_feat["y"])
        pred_t = _recursive_ml_predict(rf_eval, feature_cols, history_pre_test, test.index, start_idx_test, freq=freq)
        ev = evaluate_predictions(test.values, pred_t, "Random Forest")
        ev["notes"] = f"n_estimators={rf_params['n_estimators']}, max_depth={rf_params['max_depth']}, recursive lags"
        metrics.append(ev)
        test_preds["Random Forest"] = [round(float(x), 2) for x in pred_t]

        rf_full = RandomForestRegressor(**rf_params)
        rf_full.fit(feat_df[feature_cols], feat_df["y"])
        mean_fc = _recursive_ml_predict(rf_full, feature_cols, series.tolist(), future_dates, start_idx_future, freq=freq)
        spread = 1.96 * float(ev["rmse"])
        future_forecasts["Random Forest"] = {
            "mean": [round(float(x), 2) for x in mean_fc],
            "lower": [round(float(max(0.0, v)), 2) for v in (mean_fc - spread)],
            "upper": [round(float(v), 2) for v in (mean_fc + spread)],
            "ci_method": "Holdout RMSE-based 95% interval",
        }
        trained_objects["Random Forest"] = {"model": rf_full, "feature_cols": feature_cols}
    except Exception as exc:
        metrics.append({"model": "Random Forest", "mae": None, "rmse": None, "mape_pct": None, "r2": None, "notes": f"Failed: {exc}"})

    # ------------------------------------------------------------------
    # 5. XGBoost Regressor (if installed)
    # ------------------------------------------------------------------
    if HAS_XGBOOST:
        try:
            xgb_params = dict(
                n_estimators=200 if freq == "D" else 100,
                max_depth=4 if freq == "D" else 3,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=42,
                objective="reg:squarederror",
                verbosity=0,
            )
            xgb_eval = XGBRegressor(**xgb_params)
            xgb_eval.fit(train_feat[feature_cols], train_feat["y"])
            pred_t = _recursive_ml_predict(xgb_eval, feature_cols, history_pre_test, test.index, start_idx_test, freq=freq)
            ev = evaluate_predictions(test.values, pred_t, "XGBoost")
            ev["notes"] = f"n_estimators={xgb_params['n_estimators']}, lr={xgb_params['learning_rate']}, recursive lags"
            metrics.append(ev)
            test_preds["XGBoost"] = [round(float(x), 2) for x in pred_t]

            xgb_full = XGBRegressor(**xgb_params)
            xgb_full.fit(feat_df[feature_cols], feat_df["y"])
            mean_fc = _recursive_ml_predict(xgb_full, feature_cols, series.tolist(), future_dates, start_idx_future, freq=freq)
            spread = 1.96 * float(ev["rmse"])
            future_forecasts["XGBoost"] = {
                "mean": [round(float(x), 2) for x in mean_fc],
                "lower": [round(float(max(0.0, v)), 2) for v in (mean_fc - spread)],
                "upper": [round(float(v), 2) for v in (mean_fc + spread)],
                "ci_method": "Holdout RMSE-based 95% interval",
            }
            trained_objects["XGBoost"] = {"model": xgb_full, "feature_cols": feature_cols}
        except Exception as exc:
            metrics.append({"model": "XGBoost", "mae": None, "rmse": None, "mape_pct": None, "r2": None, "notes": f"Failed: {exc}"})

    best_model = select_best_model(metrics, primary_metric="rmse")
    decomposition = compute_seasonal_decomposition(series, period=7 if freq == "D" else 12)

    result = {
        "freq": freq,
        "train_size": int(len(train)),
        "test_size": int(len(test)),
        "horizon": int(horizon),
        "best_model": best_model,
        "metrics": metrics,
        "train_dates": [d.strftime("%Y-%m-%d") for d in train.index],
        "train_values": [round(float(x), 2) for x in train.values],
        "test_dates": [d.strftime("%Y-%m-%d") for d in test.index],
        "test_actuals": [round(float(x), 2) for x in test.values],
        "test_predictions": test_preds,
        "future_dates": [d.strftime("%Y-%m-%d") for d in future_dates],
        "future_forecasts": future_forecasts,
        "decomposition": decomposition,
        "baseline_stats": {
            "hist_mean": round(float(series.mean()), 2),
            "hist_std": round(float(series.std()), 2),
            "hist_cv_pct": round(float(series.std() / series.mean() * 100.0), 2) if series.mean() else 0.0,
        },
        "trained_objects": trained_objects,
    }
    return result


def save_forecast_artifacts(daily_result: dict, monthly_result: dict) -> None:
    """Persist trained models via Joblib and lightweight JSON results for fast dashboard loading."""
    ensure_directories()

    bundle = {
        "daily_models": daily_result.get("trained_objects", {}),
        "monthly_models": monthly_result.get("trained_objects", {}),
        "daily_best_model": daily_result["best_model"],
        "monthly_best_model": monthly_result["best_model"],
    }
    joblib.dump(bundle, DEFAULT_MODEL_BUNDLE_PATH)

    # Strip non-JSON-serializable fitted model objects
    def _strip(res: dict) -> dict:
        return {k: v for k, v in res.items() if k != "trained_objects"}

    payload = {
        "daily": _strip(daily_result),
        "monthly": _strip(monthly_result),
    }
    FORECAST_RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    metrics_payload = {
        "daily_best_model": daily_result["best_model"],
        "daily_metrics": daily_result["metrics"],
        "monthly_best_model": monthly_result["best_model"],
        "monthly_metrics": monthly_result["metrics"],
        "xgboost_available": HAS_XGBOOST,
    }
    FORECAST_METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")


def load_saved_forecast_results() -> Optional[dict]:
    """Load precomputed forecasting evaluation and forecast JSON if available."""
    if FORECAST_RESULTS_PATH.exists():
        return json.loads(FORECAST_RESULTS_PATH.read_text(encoding="utf-8"))
    return None
