"""Page 1: Main Weather Overview Dashboard."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from src.ui_helpers import (
    ACCENT_AMBER,
    ACCENT_CYAN,
    ACCENT_EMERALD,
    ACCENT_PURPLE,
    ensure_models_trained,
    init_session_state,
    inject_custom_css,
    render_hero,
    render_metric_card,
    render_sidebar,
    style_plotly_fig,
)

st.set_page_config(page_title="Dashboard | WeatherWise AI", page_icon="📊", layout="wide")
inject_custom_css()
init_session_state()
ensure_models_trained(force=False)
render_sidebar()

city = st.session_state["selected_city"]
cleaned_df = st.session_state.get("cleaned_df")
forecast_data = st.session_state.get("forecast_data")

render_hero(
    f"📊 Main Weather Dashboard — {city['display_name']}",
    "Live conditions (when available from Open-Meteo Forecast API), historical climate summary cards, and monthly temperature patterns.",
    badges=[
        ("Actual Historical Observations", "actual"),
        ("External Open-Meteo Forecast", "forecast"),
    ],
)

if cleaned_df is None or cleaned_df.empty:
    st.warning("No dataset loaded yet. Use the sidebar to search for a city or upload a CSV on Dataset Management.")
    st.stop()

# Section 1: Current Weather Information (when available)
st.markdown("### 🌤️ Current Weather Conditions")
if forecast_data and forecast_data.get("current"):
    curr = forecast_data["current"]
    today_fc = forecast_data["daily"].iloc[0] if not forecast_data["daily"].empty else None

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        val = f"{curr['temperature']:.1f} °C" if curr.get("temperature") is not None else "N/A"
        render_metric_card("Current Temp", val, f"{curr['weather_icon']} {curr['weather_condition']}")
    with c2:
        val = f"{today_fc['temp_max']:.1f} °C" if today_fc is not None and today_fc["temp_max"] is not None else "N/A"
        render_metric_card("Today Max", val, "Forecast Peak")
    with c3:
        val = f"{today_fc['temp_min']:.1f} °C" if today_fc is not None and today_fc["temp_min"] is not None else "N/A"
        render_metric_card("Today Min", val, "Forecast Low")
    with c4:
        val = f"{curr['humidity']:.0f} %" if curr.get("humidity") is not None else "N/A"
        render_metric_card("Humidity", val, "Relative Humidity")
    with c5:
        val = f"{curr['wind_speed']:.1f} km/h" if curr.get("wind_speed") is not None else "N/A"
        render_metric_card("Wind Speed", val, "10m Wind")
    with c6:
        val = f"{curr['precipitation']:.1f} mm" if curr.get("precipitation") is not None else "N/A"
        render_metric_card("Precipitation", val, "Current Precip")
else:
    latest = cleaned_df.iloc[-1]
    st.info("Live Open-Meteo forecast is unavailable for the active dataset/offline mode. Showing most recent historical record.")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        render_metric_card("Latest Mean Temp", f"{latest['temp_mean']:.1f} °C", latest["date"].strftime("%Y-%m-%d"))
    with c2:
        render_metric_card("Latest Max Temp", f"{latest['temp_max']:.1f} °C")
    with c3:
        render_metric_card("Latest Min Temp", f"{latest['temp_min']:.1f} °C")
    with c4:
        hum = f"{latest['humidity']:.0f} %" if latest["humidity"] == latest["humidity"] else "N/A"
        render_metric_card("Humidity", hum)
    with c5:
        wnd = f"{latest['wind_speed']:.1f} km/h" if latest["wind_speed"] == latest["wind_speed"] else "N/A"
        render_metric_card("Wind Speed", wnd)
    with c6:
        prc = f"{latest['precipitation']:.1f} mm" if latest["precipitation"] == latest["precipitation"] else "N/A"
        render_metric_card("Precipitation", prc)

# Section 2: Historical KPI Summary Cards
st.markdown("### 📚 Historical Dataset Overview")
h1, h2, h3, h4 = st.columns(4)
with h1:
    render_metric_card(
        "Total Historical Records",
        f"{len(cleaned_df):,}",
        f"{cleaned_df['date'].min().strftime('%Y-%m-%d')} → {cleaned_df['date'].max().strftime('%Y-%m-%d')}",
    )
with h2:
    render_metric_card(
        "Historical Average Temp",
        f"{cleaned_df['temp_mean'].mean():.2f} °C",
        f"Std Dev: ±{cleaned_df['temp_mean'].std():.2f} °C",
    )
with h3:
    max_idx = cleaned_df["temp_max"].idxmax()
    render_metric_card(
        "Highest Recorded Temp",
        f"{cleaned_df.loc[max_idx, 'temp_max']:.1f} °C",
        f"On {cleaned_df.loc[max_idx, 'date'].strftime('%Y-%m-%d')}",
    )
with h4:
    min_idx = cleaned_df["temp_min"].idxmin()
    render_metric_card(
        "Lowest Recorded Temp",
        f"{cleaned_df.loc[min_idx, 'temp_min']:.1f} °C",
        f"On {cleaned_df.loc[min_idx, 'date'].strftime('%Y-%m-%d')}",
    )

# Section 3: Historical Temperature Trend & Monthly Overview
col_left, col_right = st.columns([3, 2])

with col_left:
    trend_df = cleaned_df.copy()
    trend_df["rolling_30"] = trend_df["temp_mean"].rolling(30, min_periods=1).mean()
    fig_trend = go.Figure()
    fig_trend.add_trace(
        go.Scatter(
            x=trend_df["date"],
            y=trend_df["temp_mean"],
            mode="lines",
            name="Daily Mean Temp",
            line=dict(color="rgba(0, 212, 255, 0.45)", width=1.4),
        )
    )
    fig_trend.add_trace(
        go.Scatter(
            x=trend_df["date"],
            y=trend_df["rolling_30"],
            mode="lines",
            name="30-Day Moving Average",
            line=dict(color=ACCENT_PURPLE, width=2.8),
        )
    )
    style_plotly_fig(fig_trend, title="Historical Temperature Trend (Observed + 30-Day Moving Avg)")
    st.plotly_chart(fig_trend, use_container_width=True)

with col_right:
    monthly = (
        cleaned_df.assign(month=cleaned_df["date"].dt.month, month_name=cleaned_df["date"].dt.strftime("%b"))
        .groupby(["month", "month_name"], as_index=False)
        .agg(avg_temp=("temp_mean", "mean"), avg_max=("temp_max", "mean"), avg_min=("temp_min", "mean"))
        .sort_values("month")
    )
    fig_month = go.Figure()
    fig_month.add_trace(
        go.Bar(
            x=monthly["month_name"],
            y=monthly["avg_temp"],
            name="Monthly Avg (°C)",
            marker=dict(
                color=monthly["avg_temp"],
                colorscale=[[0, "#38bdf8"], [0.5, "#8b5cf6"], [1, "#f43f5e"]],
            ),
        )
    )
    style_plotly_fig(fig_month, title="Monthly Average Temperature Overview")
    st.plotly_chart(fig_month, use_container_width=True)

# Section 4: Recent Weather Conditions & External 7-Day Forecast
tab_recent, tab_ext = st.tabs(["🕒 Recent Observed Conditions", "🌐 Open-Meteo External Short-Term Forecast"])

with tab_recent:
    recent_tbl = cleaned_df.tail(14).sort_values("date", ascending=False).copy()
    recent_tbl["date"] = recent_tbl["date"].dt.strftime("%Y-%m-%d")
    display_cols = [
        c
        for c in ["date", "temp_mean", "temp_max", "temp_min", "humidity", "precipitation", "wind_speed", "pressure", "weather_condition"]
        if c in recent_tbl.columns
    ]
    st.dataframe(recent_tbl[display_cols], use_container_width=True, hide_index=True)

with tab_ext:
    if forecast_data and not forecast_data["daily"].empty:
        st.caption(
            "Source: **Open-Meteo Forecast API** (external numerical weather prediction — kept strictly separate from WeatherWise ML estimates)."
        )
        fc_df = forecast_data["daily"].copy()
        fc_fig = go.Figure()
        fc_fig.add_trace(go.Scatter(x=fc_df["date"], y=fc_df["temp_max"], name="Forecast Max (°C)", line=dict(color=ACCENT_AMBER, width=2)))
        fc_fig.add_trace(go.Scatter(x=fc_df["date"], y=fc_df["temp_mean"], name="Forecast Mean (°C)", line=dict(color=ACCENT_EMERALD, width=2.8)))
        fc_fig.add_trace(go.Scatter(x=fc_df["date"], y=fc_df["temp_min"], name="Forecast Min (°C)", line=dict(color=ACCENT_CYAN, width=2)))
        style_plotly_fig(fc_fig, title="7-Day External Weather Forecast (Open-Meteo)", height=340)
        st.plotly_chart(fc_fig, use_container_width=True)

        fc_show = fc_df.copy()
        fc_show["date"] = fc_show["date"].dt.strftime("%Y-%m-%d")
        st.dataframe(
            fc_show[["date", "temp_mean", "temp_max", "temp_min", "humidity", "precipitation", "wind_speed", "weather_condition"]],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No external forecast data is currently available (offline or CSV dataset active).")
