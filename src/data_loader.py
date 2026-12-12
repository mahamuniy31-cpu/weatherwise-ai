"""CSV dataset loading, schema mapping, validation, and sample baseline generator."""

from __future__ import annotations

from datetime import date, timedelta
from io import BytesIO, StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CANONICAL_FIELDS: list[dict[str, Any]] = [
    {"key": "date", "label": "Date Column", "required": True},
    {"key": "temp_mean", "label": "Mean Temperature (°C)", "required": False},
    {"key": "temp_max", "label": "Maximum Temperature (°C)", "required": False},
    {"key": "temp_min", "label": "Minimum Temperature (°C)", "required": False},
    {"key": "humidity", "label": "Relative Humidity (%)", "required": False},
    {"key": "precipitation", "label": "Precipitation (mm)", "required": False},
    {"key": "wind_speed", "label": "Wind Speed (km/h)", "required": False},
    {"key": "pressure", "label": "Atmospheric Pressure (hPa)", "required": False},
    {"key": "weather_condition", "label": "Weather Condition", "required": False},
]

COLUMN_ALIASES: dict[str, list[str]] = {
    "date": ["date", "datetime", "time", "timestamp", "day", "obs_date"],
    "temp_mean": [
        "temp_mean",
        "temperature_2m_mean",
        "tavg",
        "mean_temp",
        "avg_temp",
        "temperature",
        "temp",
        "meantemp",
    ],
    "temp_max": ["temp_max", "temperature_2m_max", "tmax", "max_temp", "high"],
    "temp_min": ["temp_min", "temperature_2m_min", "tmin", "min_temp", "low"],
    "humidity": [
        "humidity",
        "relative_humidity_2m_mean",
        "rh",
        "relative_humidity",
        "hum",
    ],
    "precipitation": [
        "precipitation",
        "precipitation_sum",
        "precip",
        "rainfall",
        "rain",
        "prcp",
    ],
    "wind_speed": [
        "wind_speed",
        "wind_speed_10m_max",
        "windspeed",
        "wind",
        "wspd",
    ],
    "pressure": [
        "pressure",
        "surface_pressure_mean",
        "slp",
        "atmospheric_pressure",
        "pres",
    ],
    "weather_condition": [
        "weather_condition",
        "condition",
        "weather",
        "summary",
        "description",
    ],
}


def load_csv_file(source: str | Path | BytesIO | Any) -> pd.DataFrame:
    """Load a CSV dataset from path or uploaded file-like object."""
    if hasattr(source, "seek"):
        source.seek(0)

    last_error: Exception | None = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            if hasattr(source, "seek"):
                source.seek(0)
            df = pd.read_csv(source, encoding=encoding)
            if df.empty or len(df.columns) < 2:
                raise ValueError(
                    "Uploaded CSV must contain at least 2 columns and 1 row of data."
                )
            return df
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        except pd.errors.EmptyDataError as exc:
            raise ValueError("The CSV file is empty.") from exc
        except pd.errors.ParserError as exc:
            raise ValueError(f"Could not parse CSV file: {exc}") from exc

    raise ValueError(f"Unable to decode CSV file: {last_error}")


def suggest_column_mapping(df: pd.DataFrame) -> dict[str, str | None]:
    """Heuristically map dataset column names to canonical weather schema."""
    normalized_lookup = {
        str(col).strip().lower().replace(" ", "_"): str(col) for col in df.columns
    }
    mapping: dict[str, str | None] = {}

    for canonical, aliases in COLUMN_ALIASES.items():
        matched: str | None = None
        for alias in aliases:
            if alias in normalized_lookup:
                matched = normalized_lookup[alias]
                break
        if matched is None:
            for norm_name, orig_name in normalized_lookup.items():
                if any(alias in norm_name for alias in aliases):
                    matched = orig_name
                    break
        mapping[canonical] = matched
    return mapping


def apply_column_mapping(
    df: pd.DataFrame,
    mapping: dict[str, str | None],
) -> pd.DataFrame:
    """Standardize a dataframe using the user-supplied column mapping."""
    if not mapping.get("date"):
        raise ValueError("A date column must be selected.")

    has_mean = bool(mapping.get("temp_mean"))
    has_bounds = bool(mapping.get("temp_max")) and bool(mapping.get("temp_min"))
    if not has_mean and not has_bounds:
        raise ValueError(
            "Select a Mean Temperature column, or select both Maximum and Minimum Temperature columns."
        )

    out = pd.DataFrame()
    out["date"] = df[mapping["date"]]

    optional_numeric = [
        "temp_mean",
        "temp_max",
        "temp_min",
        "humidity",
        "precipitation",
        "wind_speed",
        "pressure",
    ]
    for col in optional_numeric:
        src_col = mapping.get(col)
        if src_col and src_col in df.columns:
            out[col] = pd.to_numeric(df[src_col], errors="coerce")
        else:
            out[col] = np.nan

    if out["temp_mean"].isna().all() and has_bounds:
        out["temp_mean"] = (out["temp_max"] + out["temp_min"]) / 2.0
    if out["temp_max"].isna().all() and not out["temp_mean"].isna().all():
        out["temp_max"] = out["temp_mean"]
    if out["temp_min"].isna().all() and not out["temp_mean"].isna().all():
        out["temp_min"] = out["temp_mean"]

    cond_col = mapping.get("weather_condition")
    if cond_col and cond_col in df.columns:
        out["weather_condition"] = df[cond_col].astype(str)
    else:
        out["weather_condition"] = _infer_condition(out)

    out["data_source"] = "Uploaded CSV Dataset"
    return out


def _infer_condition(df: pd.DataFrame) -> pd.Series:
    conditions = []
    for _, row in df.iterrows():
        precip = row.get("precipitation", np.nan)
        temp = row.get("temp_mean", np.nan)
        hum = row.get("humidity", np.nan)
        if pd.notna(precip) and precip >= 10:
            conditions.append("Heavy Rain" if pd.isna(temp) or temp > 1 else "Heavy Snow")
        elif pd.notna(precip) and precip >= 0.5:
            conditions.append("Light Rain" if pd.isna(temp) or temp > 1 else "Light Snow")
        elif pd.notna(hum) and hum >= 85:
            conditions.append("Overcast / Humid")
        elif pd.notna(hum) and hum >= 65:
            conditions.append("Partly Cloudy")
        else:
            conditions.append("Clear / Fair")
    return pd.Series(conditions, index=df.index)


def validate_weather_dataframe(
    df: pd.DataFrame,
    min_rows_for_ml: int = 45,
) -> tuple[bool, list[str]]:
    """Validate mapped dataframe for completeness, parseable dates, and ML readiness."""
    messages: list[str] = []
    if df is None or df.empty:
        return False, ["Dataset is empty."]

    if "date" not in df.columns:
        messages.append("Missing required `date` column.")
    else:
        parsed_dates = pd.to_datetime(df["date"], errors="coerce")
        valid_dates = int(parsed_dates.notna().sum())
        if valid_dates == 0:
            messages.append("Date column does not contain any valid dates.")
        elif valid_dates < len(df) * 0.5:
            messages.append(
                f"Over half of the date values could not be parsed ({len(df) - valid_dates} invalid)."
            )

    if "temp_mean" not in df.columns:
        messages.append("Missing required `temp_mean` column.")
    else:
        temps = pd.to_numeric(df["temp_mean"], errors="coerce")
        if temps.notna().sum() == 0:
            messages.append("Temperature column has no valid numeric values.")

    if len(df) < min_rows_for_ml:
        messages.append(
            f"Dataset has {len(df)} rows. At least {min_rows_for_ml} rows are required for lag features and chronological train/test ML evaluation."
        )

    is_valid = len(messages) == 0
    return is_valid, messages


def generate_sample_weather_dataset(
    save_path: Path | None = None,
    years: int = 3,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a realistic multi-year daily sample weather dataset for offline fallback."""
    rng = np.random.default_rng(seed)
    end_dt = date.today() - timedelta(days=1)
    start_dt = end_dt - timedelta(days=365 * years)
    dates = pd.date_range(start=start_dt, end=end_dt, freq="D")

    day_of_year = dates.dayofyear.to_numpy()
    n = len(dates)
    # Seasonal wave + gentle multi-day autocorrelation + noise
    seasonal = 20.0 + 9.5 * np.sin(2 * np.pi * (day_of_year - 105) / 365.25)
    ar_noise = np.zeros(n)
    for i in range(1, n):
        ar_noise[i] = 0.72 * ar_noise[i - 1] + rng.normal(0, 1.35)

    temp_mean = np.round(seasonal + ar_noise, 2)
    diurnal = np.clip(rng.normal(6.5, 1.4, size=n), 2.5, 12.0)
    temp_max = np.round(temp_mean + diurnal * 0.52, 2)
    temp_min = np.round(temp_mean - diurnal * 0.48, 2)

    humidity = np.clip(
        68 - 0.8 * (temp_mean - 20) + rng.normal(0, 9.0, size=n), 20, 99
    ).round(1)
    rain_trigger = rng.random(n)
    precip = np.where(
        rain_trigger > 0.72,
        np.round(rng.exponential(scale=7.5, size=n), 1),
        0.0,
    )
    wind_speed = np.clip(rng.gamma(shape=3.0, scale=4.2, size=n), 2.0, 55.0).round(1)
    pressure = np.round(1013.2 - 0.25 * precip + rng.normal(0, 4.5, size=n), 1)

    df = pd.DataFrame(
        {
            "date": dates,
            "temp_max": temp_max,
            "temp_min": temp_min,
            "temp_mean": temp_mean,
            "humidity": humidity,
            "precipitation": precip,
            "wind_speed": wind_speed,
            "pressure": pressure,
        }
    )
    df["weather_condition"] = _infer_condition(df)
    df["data_source"] = "Sample Offline Baseline"

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)

    return df
