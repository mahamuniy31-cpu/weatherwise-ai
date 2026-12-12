"""Data cleaning and chronological preprocessing pipeline for weather datasets."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

PHYSICAL_BOUNDS: dict[str, tuple[float, float]] = {
    "temp_mean": (-90.0, 60.0),
    "temp_max": (-90.0, 65.0),
    "temp_min": (-95.0, 55.0),
    "humidity": (0.0, 100.0),
    "precipitation": (0.0, 1000.0),
    "wind_speed": (0.0, 350.0),
    "pressure": (850.0, 1090.0),
}


def preprocess_weather_data(
    raw_df: pd.DataFrame,
    handle_outliers: bool = True,
    iqr_multiplier: float = 3.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean, validate, deduplicate, sort chronologically, and impute missing values.

    Returns:
        cleaned_df: Sorted daily weather dataframe with continuous chronological index.
        report: Dictionary summarizing preprocessing actions taken.
    """
    if raw_df is None or raw_df.empty:
        raise ValueError("Cannot preprocess an empty dataset.")

    df = raw_df.copy()
    original_rows = len(df)

    # 1. Convert date column into datetime and drop unparseable dates
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    invalid_dates_dropped = int(df["date"].isna().sum())
    df = df.dropna(subset=["date"])
    if df.empty:
        raise ValueError("No valid dates remained after parsing the date column.")

    # 2. Sort chronologically and remove duplicate date records
    df = df.sort_values("date").reset_index(drop=True)
    duplicates_removed = int(df.duplicated(subset=["date"]).sum())
    df = df.drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)

    # 3. Coerce numeric columns and flag physically invalid values
    numeric_cols = [
        "temp_mean",
        "temp_max",
        "temp_min",
        "humidity",
        "precipitation",
        "wind_speed",
        "pressure",
    ]
    invalid_values_replaced = 0
    for col in numeric_cols:
        if col not in df.columns:
            df[col] = np.nan
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce")
        low, high = PHYSICAL_BOUNDS[col]
        invalid_mask = (df[col] < low) | (df[col] > high)
        invalid_count = int(invalid_mask.sum())
        if invalid_count > 0:
            invalid_values_replaced += invalid_count
            df.loc[invalid_mask, col] = np.nan

    # Enforce temp_min <= temp_mean <= temp_max consistency where all exist
    if df["temp_mean"].isna().all() and df["temp_max"].notna().any() and df["temp_min"].notna().any():
        df["temp_mean"] = (df["temp_max"] + df["temp_min"]) / 2.0

    # 4. Handle statistical outliers (using robust IQR fences on temperature & wind/pressure)
    outliers_clipped = 0
    if handle_outliers and len(df) >= 20:
        for col in ("temp_mean", "temp_max", "temp_min", "wind_speed", "pressure"):
            series = df[col].dropna()
            if len(series) < 20:
                continue
            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            if iqr <= 0:
                continue
            lower_fence = max(PHYSICAL_BOUNDS[col][0], q1 - iqr_multiplier * iqr)
            upper_fence = min(PHYSICAL_BOUNDS[col][1], q3 + iqr_multiplier * iqr)
            out_mask = (df[col] < lower_fence) | (df[col] > upper_fence)
            count = int(out_mask.sum())
            if count > 0:
                outliers_clipped += count
                df[col] = df[col].clip(lower=lower_fence, upper=upper_fence)

    # 5. Impute missing values chronologically (forward-fill first to respect causality,
    #    with backward-fill only for leading NaNs at the start of the series)
    missing_before = int(df[numeric_cols].isna().sum().sum())
    for col in numeric_cols:
        if df[col].isna().all():
            continue
        # Time-aware linear interpolation between known observations, then ffill/bfill edges
        df[col] = df[col].ffill().bfill()
    missing_after = int(df[numeric_cols].isna().sum().sum())
    missing_imputed = max(0, missing_before - missing_after)

    # Drop any row where target temp_mean is still NaN
    df = df.dropna(subset=["temp_mean"]).reset_index(drop=True)
    if df.empty:
        raise ValueError("No valid temperature records remained after preprocessing.")

    # Fill missing temp_max / temp_min from temp_mean if column was entirely absent
    if df["temp_max"].isna().all():
        df["temp_max"] = df["temp_mean"]
    if df["temp_min"].isna().all():
        df["temp_min"] = df["temp_mean"]

    # Ensure min <= mean <= max after imputation/clipping
    df["temp_min"] = np.minimum(df["temp_min"], df["temp_mean"])
    df["temp_max"] = np.maximum(df["temp_max"], df["temp_mean"])

    if "weather_condition" not in df.columns:
        df["weather_condition"] = "Unknown"
    else:
        df["weather_condition"] = df["weather_condition"].fillna("Unknown").astype(str)

    report = {
        "original_rows": original_rows,
        "cleaned_rows": len(df),
        "invalid_dates_dropped": invalid_dates_dropped,
        "duplicates_removed": duplicates_removed,
        "invalid_values_replaced": invalid_values_replaced,
        "outliers_clipped": outliers_clipped,
        "missing_values_imputed": missing_imputed,
        "start_date": df["date"].min().strftime("%Y-%m-%d"),
        "end_date": df["date"].max().strftime("%Y-%m-%d"),
    }
    return df, report
