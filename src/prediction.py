"""Recursive multi-step future temperature prediction without data leakage."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd

from src.feature_engineering import MODEL_FEATURES, build_feature_row


def predict_future_temperatures(
    cleaned_df: pd.DataFrame,
    model_bundle: dict[str, Any],
    model_name: str,
    horizon_days: int = 7,
) -> dict[str, Any]:
    """Predict daily future temperatures recursively for `horizon_days` ahead.

    Each step `t+k` predicts `temp_mean`, `temp_max`, and `temp_min` using calendar features
    for date `t+k` and past-only temperature lags fed recursively from actual history plus
    prior predicted steps.
    """
    if cleaned_df is None or cleaned_df.empty:
        raise ValueError("Historical dataset is required before generating predictions.")
    if not model_bundle or "models" not in model_bundle:
        raise ValueError("Trained model bundle is missing.")
    if model_name not in model_bundle["models"]:
        raise ValueError(f"Model '{model_name}' not found in trained bundle.")
    if horizon_days < 1 or horizon_days > 60:
        raise ValueError("Horizon days must be between 1 and 60.")

    df = cleaned_df.sort_values("date").reset_index(drop=True)
    last_date = pd.Timestamp(df["date"].max()).normalize()
    history_temps = df["temp_mean"].astype(float).tolist()

    model_entry = model_bundle["models"][model_name]
    mean_model = model_entry["mean_model"]
    max_model = model_entry.get("max_model")
    min_model = model_entry.get("min_model")

    rows: list[dict[str, Any]] = []
    rolling_buffer = list(history_temps[-30:])

    for step in range(1, int(horizon_days) + 1):
        pred_date = last_date + timedelta(days=step)
        feat_dict = build_feature_row(pred_date, rolling_buffer)
        X_step = pd.DataFrame([feat_dict], columns=MODEL_FEATURES)

        pred_mean = float(mean_model.predict(X_step)[0])
        if max_model is not None and min_model is not None:
            pred_max = float(max_model.predict(X_step)[0])
            pred_min = float(min_model.predict(X_step)[0])
        else:
            pred_max = pred_mean
            pred_min = pred_mean

        # Guarantee consistent ordering min <= mean <= max
        ordered_low = min(pred_min, pred_mean, pred_max)
        ordered_high = max(pred_min, pred_mean, pred_max)
        pred_min = ordered_low
        pred_max = ordered_high
        pred_mean = float(np.clip(pred_mean, pred_min, pred_max))

        prev_val = rolling_buffer[-1]
        daily_change = pred_mean - prev_val

        rows.append(
            {
                "date": pred_date,
                "predicted_temp_mean": round(pred_mean, 2),
                "predicted_temp_max": round(pred_max, 2),
                "predicted_temp_min": round(pred_min, 2),
                "daily_change": round(daily_change, 2),
                "model_name": model_name,
                "prediction_type": "Experimental ML Estimate",
            }
        )
        rolling_buffer.append(pred_mean)

    pred_df = pd.DataFrame(rows)
    start_temp = float(history_temps[-1])
    end_temp = float(pred_df["predicted_temp_mean"].iloc[-1])
    net_change = round(end_temp - start_temp, 2)

    if net_change > 0.5:
        trend_label = "Warming Trend"
    elif net_change < -0.5:
        trend_label = "Cooling Trend"
    else:
        trend_label = "Stable Trend"

    return {
        "predictions": pred_df,
        "model_name": model_name,
        "horizon_days": int(horizon_days),
        "last_observed_date": last_date.strftime("%Y-%m-%d"),
        "last_observed_temp": round(start_temp, 2),
        "avg_predicted_temp": round(float(pred_df["predicted_temp_mean"].mean()), 2),
        "min_predicted_temp": round(float(pred_df["predicted_temp_min"].min()), 2),
        "max_predicted_temp": round(float(pred_df["predicted_temp_max"].max()), 2),
        "net_change": net_change,
        "trend_label": trend_label,
        "disclaimer": (
            "Experimental ML estimate based solely on historical temperature patterns and "
            "calendar seasonality. Not an operational meteorological forecast."
        ),
    }
