"""Page 2: Historical Weather Analysis."""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.feature_engineering import SEASON_LABELS, month_to_season
from src.ui_helpers import (
    ACCENT_AMBER,
    ACCENT_CYAN,
    ACCENT_EMERALD,
    ACCENT_PURPLE,
    ACCENT_ROSE,
    init_session_state,
    inject_custom_css,
    render_hero,
    render_sidebar,
    style_plotly_fig,
)

st.set_page_config(page_title="Historical Analysis | WeatherWise AI", page_icon="📈", layout="wide")
inject_custom_css()
init_session_state()
render_sidebar()

city = st.session_state["selected_city"]
cleaned_df = st.session_state.get("cleaned_df")

render_hero(
    f"📈 Historical Weather Analysis — {city['display_name']}",
    "Inspect daily historical temperature dynamics, max/min ranges, yearly and seasonal comparisons, rainfall distributions, humidity, and wind patterns.",
    badges=[("Actual Historical Observations", "actual")],
)

if cleaned_df is None or cleaned_df.empty:
    st.warning("No historical weather dataset is loaded.")
    st.stop()

# Interactive filter within active dataset
min_dt = cleaned_df["date"].min().date()
max_dt = cleaned_df["date"].max().date()

fcol1, fcol2 = st.columns([2, 1])
with fcol1:
    date_range = st.date_input(
        "Filter Historical Analysis Window",
        value=(min_dt, max_dt),
        min_value=min_dt,
        max_value=max_dt,
    )
with fcol2:
    csv_bytes = cleaned_df.to_csv(index=False).encode("utf-8")
    st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
    st.download_button(
        "⬇️ Download Historical Data (CSV)",
        data=csv_bytes,
        file_name=f"{city['name'].lower().replace(' ', '_')}_historical_weather.csv",
        mime="text/csv",
        use_container_width=True,
    )

if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_f, end_f = date_range
else:
    start_f, end_f = min_dt, max_dt

view_df = cleaned_df[
    (cleaned_df["date"].dt.date >= start_f) & (cleaned_df["date"].dt.date <= end_f)
].copy()

if view_df.empty:
    st.warning("Selected filter window contains no records.")
    st.stop()

view_df["year"] = view_df["date"].dt.year
view_df["month"] = view_df["date"].dt.month
view_df["month_name"] = view_df["date"].dt.strftime("%b")
view_df["season"] = view_df["month"].apply(month_to_season).map(SEASON_LABELS)

# Chart 1: Historical Temperature Line Chart
fig1 = go.Figure()
fig1.add_trace(
    go.Scatter(
        x=view_df["date"],
        y=view_df["temp_mean"],
        mode="lines",
        name="Mean Temperature (°C)",
        line=dict(color=ACCENT_CYAN, width=1.8),
    )
)
fig1.add_trace(
    go.Scatter(
        x=view_df["date"],
        y=view_df["temp_mean"].rolling(14, min_periods=1).mean(),
        mode="lines",
        name="14-Day Rolling Mean",
        line=dict(color=ACCENT_PURPLE, width=2.5),
    )
)
style_plotly_fig(fig1, title="1. Historical Daily Mean Temperature Line Chart")
st.plotly_chart(fig1, use_container_width=True)

# Chart 2: Maximum vs Minimum Temperature Chart
fig2 = go.Figure()
fig2.add_trace(
    go.Scatter(
        x=view_df["date"],
        y=view_df["temp_max"],
        mode="lines",
        name="Max Temp (°C)",
        line=dict(color=ACCENT_ROSE, width=1.6),
    )
)
fig2.add_trace(
    go.Scatter(
        x=view_df["date"],
        y=view_df["temp_min"],
        mode="lines",
        name="Min Temp (°C)",
        line=dict(color=ACCENT_CYAN, width=1.6),
        fill="tonexty",
        fillcolor="rgba(139, 92, 246, 0.14)",
    )
)
style_plotly_fig(fig2, title="2. Maximum vs Minimum Temperature Envelope")
st.plotly_chart(fig2, use_container_width=True)

# Chart 3 & 4: Monthly Average Temperature & Rainfall Distribution
c_left, c_right = st.columns(2)
with c_left:
    monthly_df = (
        view_df.groupby(["month", "month_name"], as_index=False)
        .agg(avg_temp=("temp_mean", "mean"), total_precip=("precipitation", "sum"))
        .sort_values("month")
    )
    fig3 = go.Figure(
        go.Bar(
            x=monthly_df["month_name"],
            y=monthly_df["avg_temp"],
            marker=dict(color=ACCENT_CYAN),
            name="Monthly Avg Temp (°C)",
        )
    )
    style_plotly_fig(fig3, title="3. Monthly Average Temperature (°C)", height=380)
    st.plotly_chart(fig3, use_container_width=True)

with c_right:
    if view_df["precipitation"].notna().any():
        rain_days = view_df[view_df["precipitation"] > 0]
        if not rain_days.empty:
            fig4 = px.histogram(
                rain_days,
                x="precipitation",
                nbins=30,
                color_discrete_sequence=[ACCENT_PURPLE],
                labels={"precipitation": "Daily Precipitation (mm)"},
            )
            style_plotly_fig(fig4, title="4. Rainfall Distribution (Rainy Days > 0 mm)", height=380)
            st.plotly_chart(fig4, use_container_width=True)
        else:
            st.info("No precipitation events (> 0 mm) recorded in this date window.")
    else:
        st.info("Precipitation data is not present in the active dataset.")

# Chart 5 & 6: Humidity & Wind Speed Trends
c_h, c_w = st.columns(2)
with c_h:
    if view_df["humidity"].notna().any():
        fig5 = go.Figure()
        fig5.add_trace(
            go.Scatter(
                x=view_df["date"],
                y=view_df["humidity"],
                mode="lines",
                name="Humidity (%)",
                line=dict(color=ACCENT_EMERALD, width=1.6),
                fill="tozeroy",
                fillcolor="rgba(16, 185, 129, 0.10)",
            )
        )
        style_plotly_fig(fig5, title="5. Relative Humidity Trend (%)", height=380)
        st.plotly_chart(fig5, use_container_width=True)
    else:
        st.info("Humidity data is not present in the active dataset.")

with c_w:
    if view_df["wind_speed"].notna().any():
        fig6 = go.Figure()
        fig6.add_trace(
            go.Scatter(
                x=view_df["date"],
                y=view_df["wind_speed"],
                mode="lines",
                name="Wind Speed (km/h)",
                line=dict(color=ACCENT_AMBER, width=1.6),
            )
        )
        style_plotly_fig(fig6, title="6. Wind Speed Trend (km/h)", height=380)
        st.plotly_chart(fig6, use_container_width=True)
    else:
        st.info("Wind speed data is not present in the active dataset.")

# Yearly & Seasonal Comparison
st.markdown("### 🗓️ Yearly & Seasonal Comparisons")
y_col, s_col = st.columns(2)

with y_col:
    yearly_df = (
        view_df.groupby(["year", "month"], as_index=False)["temp_mean"]
        .mean()
        .sort_values(["year", "month"])
    )
    fig_yr = px.line(
        yearly_df,
        x="month",
        y="temp_mean",
        color="year",
        markers=True,
        labels={"month": "Month", "temp_mean": "Mean Temp (°C)", "year": "Year"},
    )
    style_plotly_fig(fig_yr, title="Yearly Monthly-Profile Temperature Comparison", height=380)
    st.plotly_chart(fig_yr, use_container_width=True)

with s_col:
    season_summary = (
        view_df.groupby("season", as_index=False)
        .agg(
            avg_temp=("temp_mean", "mean"),
            avg_humidity=("humidity", "mean"),
            total_precip=("precipitation", "sum"),
            avg_wind=("wind_speed", "mean"),
        )
    )
    fig_seas = px.bar(
        season_summary,
        x="season",
        y="avg_temp",
        color="season",
        color_discrete_sequence=[ACCENT_CYAN, ACCENT_EMERALD, ACCENT_ROSE, ACCENT_PURPLE],
        labels={"season": "Season", "avg_temp": "Average Temp (°C)"},
    )
    style_plotly_fig(fig_seas, title="Seasonal Average Temperature", height=380)
    st.plotly_chart(fig_seas, use_container_width=True)

with st.expander("📋 View Daily Historical Records Table"):
    show_df = view_df.sort_values("date", ascending=False).copy()
    show_df["date"] = show_df["date"].dt.strftime("%Y-%m-%d")
    st.dataframe(show_df, use_container_width=True, hide_index=True)
