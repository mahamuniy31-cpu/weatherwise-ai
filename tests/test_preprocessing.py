"""Automated tests for CSV loading, preprocessing, and leak-free feature engineering."""

from __future__ import annotations

from io import StringIO

import numpy as np
import pandas as pd
import pytest

from src.data_loader import (
    apply_column_mapping,
    load_csv_file,
    suggest_column_mapping,
    validate_weather_dataframe,
)
from src.feature_engineering import MODEL_FEATURES, engineer_features
from src.preprocessing import preprocess_weather_data


def test_preprocessing_dedup_missing_invalid_and_sort():
    raw = pd.DataFrame(
        {
            "date": ["2025-01-03", "2025-01-01", "2025-01-02", "2025-01-02", "invalid-date"],
            "temp_mean": [22.0, 20.0, np.nan, 21.0, 25.0],
            "temp_max": [26.0, 24.0, 25.0, 25.5, 29.0],
            "temp_min": [18.0, 16.0, 17.0, 17.5, 20.0],
            "humidity": [65.0, 150.0, 60.0, 62.0, 50.0],  # 150.0 is physically invalid (>100)
            "precipitation": [0.0, -5.0, 1.2, 1.2, 0.0],  # -5.0 is physically invalid (<0)
            "wind_speed": [10.0, 12.0, 11.0, 11.5, 9.0],
            "pressure": [1012.0, 1013.0, 1011.0, 1011.5, 1012.0],
        }
    )

    cleaned, report = preprocess_weather_data(raw, handle_outliers=False)

    assert len(cleaned) == 3
    assert cleaned["date"].is_monotonic_increasing
    assert report["invalid_dates_dropped"] == 1
    assert report["duplicates_removed"] == 1
    assert report["invalid_values_replaced"] >= 2
    assert not cleaned["temp_mean"].isna().any()
    assert not cleaned["humidity"].isna().any()
    assert (cleaned["humidity"] <= 100.0).all()
    assert (cleaned["precipitation"] >= 0.0).all()


def test_feature_engineering_has_no_data_leakage():
    dates = pd.date_range("2025-01-01", periods=100, freq="D")
    # Linear sequence: temp on day i equals i
    temps = np.arange(100, dtype=float)
    df = pd.DataFrame(
        {
            "date": dates,
            "temp_mean": temps,
            "temp_max": temps + 2.0,
            "temp_min": temps - 2.0,
        }
    )

    feat_df = engineer_features(df, target_col="temp_mean", drop_warmup=True)

    # First usable row should be index 30 (where temp_mean == 30.0)
    first_row = feat_df.iloc[0]
    assert first_row["temp_mean"] == pytest.approx(30.0)
    # Previous day's temp must strictly equal 29.0 (not 30.0 or 31.0)
    assert first_row["prev_day_temp"] == pytest.approx(29.0)
    assert first_row["prev_3d_avg_temp"] == pytest.approx(np.mean([27.0, 28.0, 29.0]))
    assert first_row["prev_7d_avg_temp"] == pytest.approx(np.mean(np.arange(23, 30)))
    assert first_row["prev_30d_avg_temp"] == pytest.approx(np.mean(np.arange(0, 30)))

    for col in MODEL_FEATURES:
        assert col in feat_df.columns
        assert not feat_df[col].isna().any()


def test_csv_load_mapping_and_validation():
    rows = [
        f"2025-01-{i:02d},{20 + i * 0.1:.1f},{25 + i * 0.1:.1f},{15 + i * 0.1:.1f},60"
        for i in range(1, 31)
    ] + [
        f"2025-02-{i:02d},{23 + i * 0.1:.1f},{28 + i * 0.1:.1f},{18 + i * 0.1:.1f},58"
        for i in range(1, 25)
    ]
    csv_text = "obs_date,TAVG,TMAX,TMIN,rh\n" + "\n".join(rows)
    df = load_csv_file(StringIO(csv_text))
    mapping = suggest_column_mapping(df)

    assert mapping["date"] == "obs_date"
    assert mapping["temp_mean"] == "TAVG"
    assert mapping["temp_max"] == "TMAX"
    assert mapping["temp_min"] == "TMIN"
    assert mapping["humidity"] == "rh"

    mapped = apply_column_mapping(df, mapping)
    is_valid, msgs = validate_weather_dataframe(mapped, min_rows_for_ml=45)
    assert is_valid, f"Expected valid dataframe, got: {msgs}"


def test_validation_rejects_too_few_rows():
    df = pd.DataFrame({"date": ["2025-01-01", "2025-01-02"], "temp_mean": [20.0, 21.0]})
    is_valid, msgs = validate_weather_dataframe(df, min_rows_for_ml=45)
    assert not is_valid
    assert any("45" in m for m in msgs)
