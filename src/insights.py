"""Statistical weather analytics and data-driven insights generator."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.feature_engineering import SEASON_LABELS, month_to_season

MONTH_NAMES: dict[int, str] = {
    1: "January",
    2: "February",
    3: "March",
    4: "April",
    5: "May",
    6: "June",
    7: "July",
    8: "August",
    9: "September",
    10: "October",
    11: "November",
    12: "December",
}


def generate_weather_insights(df: pd.DataFrame) -> dict[str, Any]:
    """Compute statistical summaries and factual insights from cleaned weather data."""
    if df is None or df.empty:
        raise ValueError("Cannot generate insights from an empty dataset.")

    data = df.copy()
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values("date").reset_index(drop=True)
    data["month"] = data["date"].dt.month
    data["year"] = data["date"].dt.year
    data["month_name"] = data["month"].map(MONTH_NAMES)
    data["season"] = data["month"].apply(month_to_season).map(SEASON_LABELS)

    # Monthly averages
    monthly_stats = (
        data.groupby(["month", "month_name"], as_index=False)
        .agg(
            avg_temp=("temp_mean", "mean"),
            max_temp=("temp_max", "max"),
            min_temp=("temp_min", "min"),
            total_precip=("precipitation", "sum"),
            avg_humidity=("humidity", "mean"),
            avg_wind=("wind_speed", "mean"),
        )
        .sort_values("month")
    )

    warmest_row = monthly_stats.loc[monthly_stats["avg_temp"].idxmax()]
    coldest_row = monthly_stats.loc[monthly_stats["avg_temp"].idxmin()]

    # Temperature variation
    temp_std = float(data["temp_mean"].std()) if len(data) > 1 else 0.0
    temp_iqr = float(data["temp_mean"].quantile(0.75) - data["temp_mean"].quantile(0.25))
    diurnal_range = float((data["temp_max"] - data["temp_min"]).mean())

    hottest_day = data.loc[data["temp_max"].idxmax()]
    coldest_day = data.loc[data["temp_min"].idxmin()]

    # Rainfall patterns
    has_precip = data["precipitation"].notna().any()
    if has_precip:
        total_precip = float(data["precipitation"].sum())
        rainy_days = int((data["precipitation"] >= 1.0).sum())
        rainy_pct = round(100.0 * rainy_days / len(data), 1)
        wettest_month_row = monthly_stats.loc[monthly_stats["total_precip"].idxmax()]
        wettest_month = str(wettest_month_row["month_name"])
        wettest_month_precip = round(float(wettest_month_row["total_precip"]), 1)
    else:
        total_precip = 0.0
        rainy_days = 0
        rainy_pct = 0.0
        wettest_month = "N/A"
        wettest_month_precip = 0.0

    # Seasonal breakdown
    seasonal_stats = (
        data.groupby("season", as_index=False)
        .agg(
            avg_temp=("temp_mean", "mean"),
            avg_max=("temp_max", "mean"),
            avg_min=("temp_min", "mean"),
            avg_humidity=("humidity", "mean"),
            total_precip=("precipitation", "sum"),
            avg_wind=("wind_speed", "mean"),
            days=("date", "count"),
        )
    )
    season_order = ["Winter", "Spring", "Summer", "Autumn"]
    seasonal_stats["season_rank"] = seasonal_stats["season"].apply(
        lambda s: season_order.index(s) if s in season_order else 99
    )
    seasonal_stats = seasonal_stats.sort_values("season_rank").drop(columns=["season_rank"]).reset_index(drop=True)

    # Long-term linear temperature trend (°C per year)
    days_elapsed = (data["date"] - data["date"].min()).dt.days.to_numpy(dtype=float)
    span_years = float(days_elapsed.max() / 365.25) if len(days_elapsed) > 1 else 0.0
    if span_years >= 0.25 and np.var(days_elapsed) > 0:
        slope_per_day, _ = np.polyfit(days_elapsed, data["temp_mean"].to_numpy(dtype=float), 1)
        slope_per_year = float(slope_per_day * 365.25)
    else:
        slope_per_year = 0.0

    if abs(slope_per_year) < 0.05:
        trend_direction = "Virtually flat / stable over the observed window"
    elif slope_per_year > 0:
        trend_direction = f"Upward linear slope of +{slope_per_year:.2f} °C/year"
    else:
        trend_direction = f"Downward linear slope of {slope_per_year:.2f} °C/year"

    trend_caveat = (
        "Note: Multi-decade records (30+ years) are required for climate-level conclusions; "
        f"this dataset spans {span_years:.1f} years."
    )

    bullet_insights = [
        f"**Warmest Month:** {warmest_row['month_name']} averaged **{warmest_row['avg_temp']:.1f} °C**.",
        f"**Coldest Month:** {coldest_row['month_name']} averaged **{coldest_row['avg_temp']:.1f} °C** (seasonal spread of **{warmest_row['avg_temp'] - coldest_row['avg_temp']:.1f} °C**).",
        f"**Temperature Variability:** Mean daily std dev is **{temp_std:.2f} °C** (IQR **{temp_iqr:.2f} °C**), with an average daily max-min swing of **{diurnal_range:.1f} °C**.",
        f"**Recorded Extremes:** Peak high of **{hottest_day['temp_max']:.1f} °C** on {hottest_day['date'].strftime('%Y-%m-%d')} and lowest min of **{coldest_day['temp_min']:.1f} °C** on {coldest_day['date'].strftime('%Y-%m-%d')}.",
    ]
    if has_precip:
        bullet_insights.append(
            f"**Rainfall Pattern:** Total recorded precipitation is **{total_precip:.1f} mm** across **{rainy_days} rainy days** ({rainy_pct}% of days ≥ 1 mm); wettest month is **{wettest_month}** ({wettest_month_precip:.1f} mm)."
        )
    bullet_insights.append(f"**Linear Trend:** {trend_direction}. {trend_caveat}")

    return {
        "monthly_stats": monthly_stats,
        "seasonal_stats": seasonal_stats,
        "warmest_month": str(warmest_row["month_name"]),
        "warmest_month_temp": round(float(warmest_row["avg_temp"]), 2),
        "coldest_month": str(coldest_row["month_name"]),
        "coldest_month_temp": round(float(coldest_row["avg_temp"]), 2),
        "temp_std": round(temp_std, 2),
        "temp_iqr": round(temp_iqr, 2),
        "avg_diurnal_range": round(diurnal_range, 2),
        "highest_temp": round(float(hottest_day["temp_max"]), 2),
        "highest_temp_date": hottest_day["date"].strftime("%Y-%m-%d"),
        "lowest_temp": round(float(coldest_day["temp_min"]), 2),
        "lowest_temp_date": coldest_day["date"].strftime("%Y-%m-%d"),
        "total_precip": round(total_precip, 1),
        "rainy_days": rainy_days,
        "rainy_pct": rainy_pct,
        "wettest_month": wettest_month,
        "slope_per_year": round(slope_per_year, 3),
        "span_years": round(span_years, 2),
        "trend_direction": trend_direction,
        "trend_caveat": trend_caveat,
        "bullet_insights": bullet_insights,
    }
