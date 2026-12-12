"""WeatherWise AI - Main Streamlit Entrypoint."""

from __future__ import annotations

import streamlit as st

from src.ui_helpers import (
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
import plotly.graph_objects as go

st.set_page_config(
    page_title="WeatherWise AI | Weather Analytics & Prediction",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()
init_session_state()
ensure_models_trained(force=False)
render_sidebar()

render_hero(
    "WEATHERWISE AI — Intelligent Weather Analytics & ML Prediction",
    "Explore historical weather observations from Open-Meteo or custom CSVs, uncover statistical climate patterns, compare chronological ML regression models, and generate multi-step temperature estimates.",
    badges=[
        ("Actual Historical Observations", "actual"),
        ("Open-Meteo Short-Term Forecast", "forecast"),
        ("Experimental ML Temperature Estimates", "ml"),
    ],
)

cleaned_df = st.session_state.get("cleaned_df")
forecast_data = st.session_state.get("forecast_data")
city = st.session_state["selected_city"]
bundle = st.session_state.get("model_bundle")

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_metric_card("Active Location", city["name"], city.get("country", "Global"))
with c2:
    if forecast_data and forecast_data["current"].get("temperature") is not None:
        curr = forecast_data["current"]
        render_metric_card(
            "Current Live Temp",
            f"{curr['temperature']:.1f} °C",
            f"{curr['weather_icon']} {curr['weather_condition']}",
        )
    elif cleaned_df is not None:
        render_metric_card(
            "Latest Recorded Mean",
            f"{cleaned_df['temp_mean'].iloc[-1]:.1f} °C",
            cleaned_df["date"].iloc[-1].strftime("%Y-%m-%d"),
        )
with c3:
    if cleaned_df is not None:
        render_metric_card(
            "Historical Average",
            f"{cleaned_df['temp_mean'].mean():.1f} °C",
            f"{len(cleaned_df):,} daily observations",
        )
with c4:
    if bundle:
        best_name = bundle["best_model"]
        best_rmse = bundle["metrics"][best_name]["RMSE"]
        render_metric_card(
            "Top ML Model",
            best_name.replace(" Regressor", ""),
            f"Test RMSE: {best_rmse:.2f} °C",
        )

st.markdown("### 🧭 Explore Application Modules")
nav_cols = st.columns(3)
with nav_cols[0]:
    st.page_link("pages/1_Dashboard.py", label="📊 1. Main Weather Dashboard", use_container_width=True)
    st.page_link("pages/4_Model_Performance.py", label="🧪 4. Model Performance & Metrics", use_container_width=True)
with nav_cols[1]:
    st.page_link("pages/2_Historical_Analysis.py", label="📈 2. Historical Weather Analysis", use_container_width=True)
    st.page_link("pages/5_Weather_Insights.py", label="💡 5. Statistical Weather Insights", use_container_width=True)
with nav_cols[2]:
    st.page_link("pages/3_AI_Prediction.py", label="🤖 3. AI Temperature Prediction", use_container_width=True)
    st.page_link("pages/6_Dataset_Management.py", label="🗂️ 6. CSV Dataset Management", use_container_width=True)
st.page_link("pages/7_About.py", label="ℹ️ 7. About Project & Architecture", use_container_width=True)

if cleaned_df is not None:
    st.markdown("### 🌡️ Quick Historical Temperature Snapshot")
    recent = cleaned_df.tail(180)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=recent["date"],
            y=recent["temp_mean"],
            mode="lines",
            name="Historical Mean Temp (°C)",
            line=dict(color=ACCENT_CYAN, width=2.2),
            fill="tozeroy",
            fillcolor="rgba(0, 212, 255, 0.08)",
        )
    )
    if forecast_data and not forecast_data["daily"].empty:
        fc_df = forecast_data["daily"]
        fig.add_trace(
            go.Scatter(
                x=fc_df["date"],
                y=fc_df["temp_mean"],
                mode="lines+markers",
                name="Open-Meteo External Forecast (°C)",
                line=dict(color=ACCENT_EMERALD, width=2.2, dash="dot"),
            )
        )
    style_plotly_fig(fig, title=f"Recent 180-Day Observed Temperature & 7-Day External Forecast — {city['display_name']}")
    st.plotly_chart(fig, use_container_width=True)

st.caption("Developed as part of the **CodeC Technologies AI Internship** | WeatherWise AI")
