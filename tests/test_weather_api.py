"""Automated tests for Open-Meteo API integration, caching, and error handling."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
import pytest
import requests

from src.weather_api import (
    WeatherAPIError,
    decode_weather_code,
    fetch_forecast_weather,
    fetch_historical_weather,
    search_cities,
)


def test_decode_weather_code():
    assert decode_weather_code(0) == "Clear Sky"
    assert decode_weather_code(63) == "Moderate Rain"
    assert decode_weather_code(None) == "Unknown"


def test_search_cities_short_query():
    assert search_cities("a") == []
    assert search_cities("") == []


def test_search_cities_success_and_cache(tmp_path: Path):
    mock_resp = Mock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "results": [
            {
                "name": "Pune",
                "admin1": "Maharashtra",
                "country": "India",
                "latitude": 18.5196,
                "longitude": 73.8553,
                "timezone": "Asia/Kolkata",
                "population": 3115431,
            }
        ]
    }

    with patch("src.weather_api.requests.get", return_value=mock_resp) as mocked_get:
        cities = search_cities("Pune", cache_dir=tmp_path, use_cache=True)
        assert len(cities) == 1
        assert cities[0]["name"] == "Pune"
        assert cities[0]["latitude"] == pytest.approx(18.5196)
        assert mocked_get.call_count == 1

        # Second call should hit local disk cache without HTTP request
        cities_cached = search_cities("Pune", cache_dir=tmp_path, use_cache=True)
        assert len(cities_cached) == 1
        assert mocked_get.call_count == 1


def test_fetch_historical_weather_parses_dataframe(tmp_path: Path):
    mock_resp = Mock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "daily": {
            "time": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "temperature_2m_max": [29.5, 30.1, 28.9],
            "temperature_2m_min": [18.0, 18.5, 17.8],
            "temperature_2m_mean": [23.5, 24.0, 23.1],
            "relative_humidity_2m_mean": [62.0, 60.0, 65.0],
            "precipitation_sum": [0.0, 0.2, 1.4],
            "wind_speed_10m_max": [14.2, 12.8, 16.0],
            "surface_pressure_mean": [1013.0, 1012.5, 1011.8],
            "weather_code": [0, 2, 61],
        }
    }

    with patch("src.weather_api.requests.get", return_value=mock_resp):
        df = fetch_historical_weather(
            19.07, 72.88, "2024-01-01", "2024-01-03", cache_dir=tmp_path, use_cache=False
        )

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 3
    assert list(df["weather_condition"]) == ["Clear Sky", "Partly Cloudy", "Slight Rain"]
    assert df["temp_mean"].iloc[0] == pytest.approx(23.5)


def test_fetch_forecast_weather_parses_current_and_daily(tmp_path: Path):
    mock_resp = Mock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "timezone": "Asia/Kolkata",
        "current": {
            "time": "2026-12-12T12:00",
            "temperature_2m": 28.4,
            "relative_humidity_2m": 55,
            "precipitation": 0.0,
            "wind_speed_10m": 11.2,
            "surface_pressure": 1014.0,
            "weather_code": 1,
        },
        "daily": {
            "time": ["2026-12-12", "2026-12-13"],
            "temperature_2m_max": [31.0, 31.5],
            "temperature_2m_min": [21.0, 21.4],
            "temperature_2m_mean": [26.0, 26.4],
            "relative_humidity_2m_mean": [58.0, 57.0],
            "precipitation_sum": [0.0, 0.0],
            "wind_speed_10m_max": [14.0, 13.5],
            "surface_pressure_mean": [1014.0, 1014.2],
            "weather_code": [1, 0],
        },
    }

    with patch("src.weather_api.requests.get", return_value=mock_resp):
        fc = fetch_forecast_weather(19.07, 72.88, forecast_days=2, cache_dir=tmp_path, use_cache=False)

    assert fc["current"]["temperature"] == pytest.approx(28.4)
    assert fc["current"]["weather_condition"] == "Mainly Clear"
    assert len(fc["daily"]) == 2


def test_api_timeout_raises_weather_api_error(tmp_path: Path):
    with patch("src.weather_api.requests.get", side_effect=requests.Timeout("timed out")):
        with pytest.raises(WeatherAPIError):
            search_cities("London", cache_dir=tmp_path, use_cache=False)
