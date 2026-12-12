"""Open-Meteo API integration for geocoding, historical weather, and forecasts."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
HISTORICAL_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache"
DEFAULT_TIMEOUT = 15

DAILY_VARIABLES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_max",
    "surface_pressure_mean",
    "weather_code",
]

CURRENT_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "surface_pressure",
    "weather_code",
]

WMO_WEATHER_CODES: dict[int, tuple[str, str]] = {
    0: ("Clear Sky", "☀️"),
    1: ("Mainly Clear", "🌤️"),
    2: ("Partly Cloudy", "⛅"),
    3: ("Overcast", "☁️"),
    45: ("Fog", "🌫️"),
    48: ("Depositing Rime Fog", "🌫️"),
    51: ("Light Drizzle", "🌦️"),
    53: ("Moderate Drizzle", "🌦️"),
    55: ("Dense Drizzle", "🌧️"),
    56: ("Light Freezing Drizzle", "🌧️"),
    57: ("Dense Freezing Drizzle", "🌧️"),
    61: ("Slight Rain", "🌦️"),
    63: ("Moderate Rain", "🌧️"),
    65: ("Heavy Rain", "🌧️"),
    66: ("Light Freezing Rain", "🌧️"),
    67: ("Heavy Freezing Rain", "🌧️"),
    71: ("Slight Snowfall", "🌨️"),
    73: ("Moderate Snowfall", "❄️"),
    75: ("Heavy Snowfall", "❄️"),
    77: ("Snow Grains", "❄️"),
    80: ("Slight Rain Showers", "🌦️"),
    81: ("Moderate Rain Showers", "🌧️"),
    82: ("Violent Rain Showers", "⛈️"),
    85: ("Slight Snow Showers", "🌨️"),
    86: ("Heavy Snow Showers", "❄️"),
    95: ("Thunderstorm", "⛈️"),
    96: ("Thunderstorm with Slight Hail", "⛈️"),
    99: ("Thunderstorm with Heavy Hail", "⛈️"),
}


class WeatherAPIError(Exception):
    """Raised when an Open-Meteo API call fails or returns invalid data."""


def decode_weather_code(code: Any) -> str:
    """Convert a WMO weather code into a human-readable weather condition."""
    if code is None or pd.isna(code):
        return "Unknown"
    try:
        int_code = int(float(code))
    except (TypeError, ValueError):
        return "Unknown"
    label, _ = WMO_WEATHER_CODES.get(int_code, (f"Code {int_code}", "🌡️"))
    return label


def get_weather_icon(code: Any) -> str:
    """Return an emoji icon for a WMO weather code."""
    if code is None or pd.isna(code):
        return "🌡️"
    try:
        int_code = int(float(code))
    except (TypeError, ValueError):
        return "🌡️"
    _, icon = WMO_WEATHER_CODES.get(int_code, ("Unknown", "🌡️"))
    return icon


def _cache_key(prefix: str, params: dict[str, Any]) -> str:
    serialized = json.dumps(params, sort_keys=True, default=str)
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:20]
    return f"{prefix}_{digest}.json"


def _read_cache(
    cache_dir: Path,
    key: str,
    ttl_seconds: int,
) -> dict[str, Any] | None:
    cache_file = cache_dir / key
    if not cache_file.exists():
        return None
    try:
        age = time.time() - cache_file.stat().st_mtime
        if age > ttl_seconds:
            return None
        with cache_file.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None


def _write_cache(cache_dir: Path, key: str, payload: dict[str, Any]) -> None:
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / key
        with cache_file.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh)
    except OSError:
        # Caching failure should never break live requests
        pass


def _request_json(
    url: str,
    params: dict[str, Any],
    cache_prefix: str,
    ttl_seconds: int,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    key = _cache_key(cache_prefix, {"url": url, "params": params})
    if use_cache:
        cached = _read_cache(cache_dir, key, ttl_seconds)
        if cached is not None:
            return cached

    try:
        response = requests.get(url, params=params, timeout=timeout)
        response.raise_for_status()
        data = response.json()
    except requests.Timeout as exc:
        raise WeatherAPIError(
            f"Request to {url} timed out after {timeout}s. Please try again."
        ) from exc
    except requests.ConnectionError as exc:
        raise WeatherAPIError(
            "Unable to reach Open-Meteo servers. Check your internet connection or upload a CSV dataset."
        ) from exc
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        detail = ""
        if exc.response is not None:
            try:
                err_json = exc.response.json()
                detail = err_json.get("reason", "")
            except ValueError:
                detail = exc.response.text[:200]
        raise WeatherAPIError(
            f"Open-Meteo API returned HTTP {status}. {detail}".strip()
        ) from exc
    except ValueError as exc:
        raise WeatherAPIError("Received invalid JSON from Open-Meteo API.") from exc

    if isinstance(data, dict) and data.get("error"):
        raise WeatherAPIError(data.get("reason", "Open-Meteo API reported an error."))

    if use_cache:
        _write_cache(cache_dir, key, data)
    return data


def search_cities(
    query: str,
    count: int = 8,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
) -> list[dict[str, Any]]:
    """Search for cities using the Open-Meteo Geocoding API."""
    cleaned_query = (query or "").strip()
    if len(cleaned_query) < 2:
        return []

    params = {
        "name": cleaned_query,
        "count": max(1, min(int(count), 20)),
        "language": "en",
        "format": "json",
    }
    data = _request_json(
        GEOCODING_URL,
        params=params,
        cache_prefix="geocode",
        ttl_seconds=86400,
        cache_dir=cache_dir,
        use_cache=use_cache,
    )
    results = data.get("results") or []
    formatted: list[dict[str, Any]] = []
    for item in results:
        name = item.get("name", "Unknown")
        admin1 = item.get("admin1", "")
        country = item.get("country", "")
        parts = [p for p in (name, admin1, country) if p]
        formatted.append(
            {
                "name": name,
                "admin1": admin1,
                "country": country,
                "latitude": float(item["latitude"]),
                "longitude": float(item["longitude"]),
                "timezone": item.get("timezone", "auto"),
                "population": item.get("population", 0),
                "display_name": ", ".join(parts),
            }
        )
    return formatted


def _normalize_date(value: str | date | datetime) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return pd.to_datetime(value).date()


def _parse_daily_payload(daily: dict[str, Any]) -> pd.DataFrame:
    if not daily or "time" not in daily:
        raise WeatherAPIError("Weather API response did not contain daily time series.")

    df = pd.DataFrame(
        {
            "date": pd.to_datetime(daily["time"]),
            "temp_max": daily.get("temperature_2m_max"),
            "temp_min": daily.get("temperature_2m_min"),
            "temp_mean": daily.get("temperature_2m_mean"),
            "humidity": daily.get("relative_humidity_2m_mean"),
            "precipitation": daily.get("precipitation_sum"),
            "wind_speed": daily.get("wind_speed_10m_max"),
            "pressure": daily.get("surface_pressure_mean"),
            "weather_code": daily.get("weather_code"),
        }
    )

    if df["temp_mean"].isna().all() and not df["temp_max"].isna().all() and not df["temp_min"].isna().all():
        df["temp_mean"] = (pd.to_numeric(df["temp_max"], errors="coerce") + pd.to_numeric(df["temp_min"], errors="coerce")) / 2.0

    df["weather_condition"] = df["weather_code"].apply(decode_weather_code)
    return df


def fetch_historical_weather(
    latitude: float,
    longitude: float,
    start_date: str | date | datetime,
    end_date: str | date | datetime,
    timezone: str = "auto",
    cache_dir: Path = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch historical daily weather observations from Open-Meteo Archive API."""
    start_dt = _normalize_date(start_date)
    end_dt = _normalize_date(end_date)

    # Archive API only contains past dates (typically up to yesterday / 2-5 days ago)
    yesterday = date.today() - timedelta(days=1)
    if end_dt > yesterday:
        end_dt = yesterday
    if start_dt > end_dt:
        raise WeatherAPIError(
            "Start date must be on or before end date (and in the past for historical observations)."
        )

    params = {
        "latitude": round(float(latitude), 4),
        "longitude": round(float(longitude), 4),
        "start_date": start_dt.isoformat(),
        "end_date": end_dt.isoformat(),
        "daily": ",".join(DAILY_VARIABLES),
        "timezone": timezone or "auto",
    }
    data = _request_json(
        HISTORICAL_URL,
        params=params,
        cache_prefix="historical",
        ttl_seconds=86400,
        cache_dir=cache_dir,
        use_cache=use_cache,
    )
    df = _parse_daily_payload(data.get("daily", {}))
    df["data_source"] = "Open-Meteo Historical Archive"
    return df


def fetch_forecast_weather(
    latitude: float,
    longitude: float,
    forecast_days: int = 7,
    timezone: str = "auto",
    cache_dir: Path = DEFAULT_CACHE_DIR,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Fetch current conditions and short-term external forecast from Open-Meteo Forecast API."""
    days = max(1, min(int(forecast_days), 16))
    params = {
        "latitude": round(float(latitude), 4),
        "longitude": round(float(longitude), 4),
        "current": ",".join(CURRENT_VARIABLES),
        "daily": ",".join(DAILY_VARIABLES),
        "forecast_days": days,
        "timezone": timezone or "auto",
    }
    data = _request_json(
        FORECAST_URL,
        params=params,
        cache_prefix="forecast",
        ttl_seconds=3600,
        cache_dir=cache_dir,
        use_cache=use_cache,
    )

    daily_df = _parse_daily_payload(data.get("daily", {}))
    daily_df["data_source"] = "Open-Meteo External Forecast"

    raw_current = data.get("current", {}) or {}
    current_code = raw_current.get("weather_code")
    current = {
        "time": raw_current.get("time"),
        "temperature": raw_current.get("temperature_2m"),
        "humidity": raw_current.get("relative_humidity_2m"),
        "precipitation": raw_current.get("precipitation"),
        "wind_speed": raw_current.get("wind_speed_10m"),
        "pressure": raw_current.get("surface_pressure"),
        "weather_code": current_code,
        "weather_condition": decode_weather_code(current_code),
        "weather_icon": get_weather_icon(current_code),
    }

    return {
        "current": current,
        "daily": daily_df,
        "timezone": data.get("timezone", timezone),
        "source": "Open-Meteo Forecast API",
    }
