"""Leak-free time-based and lagged feature engineering for weather ML models."""

from __future__ import annotations

import numpy as np
import pandas as pd

SEASON_LABELS: dict[int, str] = {
    1: "Winter",
    2: "Spring",
    3: "Summer",
    4: "Autumn",
}

MODEL_FEATURES: list[str] = [
    "year",
    "month",
    "day",
    "day_of_week",
    "day_of_year",
    "season",
    "doy_sin",
    "doy_cos",
    "prev_day_temp",
    "prev_3d_avg_temp",
    "prev_7d_avg_temp",
    "prev_30d_avg_temp",
]


def month_to_season(month: int) -> int:
    """Map calendar month (1-12) to meteorological season integer (1=Winter..4=Autumn)."""
    if month in (12, 1, 2):
        return 1
    if month in (3, 4, 5):
        return 2
    if month in (6, 7, 8):
        return 3
    return 4


def compute_calendar_features(dt: pd.Timestamp) -> dict[str, float]:
    """Compute calendar and cyclical features for a single timestamp."""
    ts = pd.Timestamp(dt)
    doy = int(ts.dayofyear)
    angle = 2.0 * np.pi * doy / 365.25
    return {
        "year": int(ts.year),
        "month": int(ts.month),
        "day": int(ts.day),
        "day_of_week": int(ts.dayofweek),
        "day_of_year": doy,
        "season": month_to_season(int(ts.month)),
        "doy_sin": float(np.sin(angle)),
        "doy_cos": float(np.cos(angle)),
    }


def compute_lag_features_from_history(history_temps: list[float] | np.ndarray) -> dict[str, float]:
    """Compute past-only lag and rolling temperature features from chronological history."""
    if len(history_temps) == 0:
        raise ValueError("At least 1 past observation is required to compute lag features.")
    arr = np.asarray(history_temps, dtype=float)
    return {
        "prev_day_temp": float(arr[-1]),
        "prev_3d_avg_temp": float(np.mean(arr[-3:])),
        "prev_7d_avg_temp": float(np.mean(arr[-7:])),
        "prev_30d_avg_temp": float(np.mean(arr[-30:])),
    }


def build_feature_row(dt: pd.Timestamp, history_temps: list[float] | np.ndarray) -> dict[str, float]:
    """Combine calendar and past-only lag features into one ordered feature dict."""
    cal = compute_calendar_features(dt)
    lags = compute_lag_features_from_history(history_temps)
    combined = {**cal, **lags}
    return {feat: combined[feat] for feat in MODEL_FEATURES}


def engineer_features(
    df: pd.DataFrame,
    target_col: str = "temp_mean",
    drop_warmup: bool = True,
) -> pd.DataFrame:
    """Generate time-based and strictly past-only rolling/lag features.

    All rolling windows operate on `shift(1)` so observation `t` never uses `t` or future targets.
    """
    if df is None or df.empty:
        raise ValueError("Cannot engineer features on an empty dataframe.")
    if "date" not in df.columns or target_col not in df.columns:
        raise ValueError(f"Dataframe must contain `date` and `{target_col}` columns.")

    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values("date").reset_index(drop=True)

    out["year"] = out["date"].dt.year
    out["month"] = out["date"].dt.month
    out["day"] = out["date"].dt.day
    out["day_of_week"] = out["date"].dt.dayofweek
    out["day_of_year"] = out["date"].dt.dayofyear
    out["season"] = out["month"].apply(month_to_season)
    out["season_name"] = out["season"].map(SEASON_LABELS)

    angle = 2.0 * np.pi * out["day_of_year"] / 365.25
    out["doy_sin"] = np.sin(angle)
    out["doy_cos"] = np.cos(angle)

    # Strictly causal past-only lag & rolling features
    shifted = out[target_col].shift(1)
    out["prev_day_temp"] = shifted
    min_3 = 3 if (drop_warmup and len(out) >= 90) else 1
    min_7 = 7 if (drop_warmup and len(out) >= 90) else 1
    min_30 = 30 if (drop_warmup and len(out) >= 90) else 1

    out["prev_3d_avg_temp"] = shifted.rolling(window=3, min_periods=min_3).mean()
    out["prev_7d_avg_temp"] = shifted.rolling(window=7, min_periods=min_7).mean()
    out["prev_30d_avg_temp"] = shifted.rolling(window=30, min_periods=min_30).mean()

    if drop_warmup:
        out = out.dropna(subset=MODEL_FEATURES + [target_col]).reset_index(drop=True)
    else:
        out = out.dropna(subset=["prev_day_temp", target_col]).reset_index(drop=True)

    return out
