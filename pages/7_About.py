"""Page 7: About WeatherWise AI & Project Documentation."""

from __future__ import annotations

import streamlit as st

from src.ui_helpers import (
    init_session_state,
    inject_custom_css,
    render_hero,
    render_metric_card,
    render_sidebar,
)

st.set_page_config(page_title="About Project | WeatherWise AI", page_icon="ℹ️", layout="wide")
inject_custom_css()
init_session_state()
render_sidebar()

render_hero(
    "ℹ️ About WeatherWise AI",
    "End-to-end weather analytics, chronological machine learning, and interactive forecasting platform developed as part of the CodeC Technologies AI Internship.",
    badges=[
        ("CodeC Technologies AI Internship", "actual"),
        ("Open-Meteo + Scikit-Learn + Streamlit", "ml"),
    ],
)

c1, c2 = st.columns(2)
with c1:
    st.markdown(
        """
        ### 🎯 Project Overview & Objectives
        **WEATHERWISE AI** is a full-stack Python machine learning application designed to retrieve real historical and forecast weather records, clean and engineer time-series features without data leakage, train and compare multiple regression models, and communicate weather patterns through an interactive dark-mode analytics dashboard.

        **Core Objectives:**
        - Collect real-time geocoded historical and short-term forecast data via Open-Meteo APIs.
        - Provide robust CSV ingestion, validation, and automated cleaning.
        - Engineer strictly causal time-based and lagged features (`prev_day_temp`, `prev_3d_avg_temp`, `prev_7d_avg_temp`, `prev_30d_avg_temp`).
        - Compare **Linear Regression**, **Random Forest Regressor**, and **Decision Tree Regressor** on an identical chronological holdout period.
        - Generate 7-, 15-, and 30-day experimental ML temperature estimates while keeping external physics-based forecasts clearly separated.
        """
    )

with c2:
    st.markdown(
        """
        ### 🛠️ Technology Stack
        - **Programming:** Python 3
        - **Data Engineering:** Pandas, NumPy
        - **Machine Learning:** Scikit-learn (`LinearRegression`, `RandomForestRegressor`, `DecisionTreeRegressor`), Joblib
        - **Visualization:** Plotly, Matplotlib, Seaborn
        - **Frontend & UI:** Streamlit with custom glassmorphism CSS
        - **Weather Data APIs:**
          - [Open-Meteo Geocoding API](https://open-meteo.com/en/docs/geocoding-api)
          - [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)
          - [Open-Meteo Forecast API](https://open-meteo.com/en/docs/forecast-api)
        - **Quality Assurance:** Pytest automated unit & integration test suite
        """
    )

st.markdown("### 🏗️ System Architecture & ML Methodology")
a1, a2, a3, a4 = st.columns(4)
with a1:
    render_metric_card("1. Data Layer", "Open-Meteo & CSV", "Cached API client + CSV mapper")
with a2:
    render_metric_card("2. Preprocessing", "Causal Cleaning", "Dedup, bounds check, IQR, ffill")
with a3:
    render_metric_card("3. Feature Engine", "12 Causal Features", "Calendar + cyclical + shifted lags")
with a4:
    render_metric_card("4. ML & Forecast", "Chronological Split", "80/20 split + recursive multi-step")

st.markdown(
    """
    ### ⚠️ Project Limitations & Future Improvements
    **Current Limitations:**
    - Recursive multi-step temperature predictions rely solely on historical temperature momentum and calendar seasonality; they do not model atmospheric pressure fronts, cloud cover dynamics, or oceanic oscillations (ENSO).
    - Prediction uncertainty compounds over longer horizons (15–30 days), which is why WeatherWise AI labels ML outputs as experimental estimates rather than operational forecasts.
    - Historical archive observations from Open-Meteo typically trail the current date by 1–5 days.

    **Planned Future Improvements:**
    - Add probabilistic prediction intervals (quantile regression / conformal intervals) for multi-day horizons.
    - Incorporate multivariate exogenous forecasting (humidity, surface pressure, wind) and gradient-boosted trees (XGBoost / LightGBM) or temporal transformers.
    - Support multi-city side-by-side climate comparisons and scheduled automated model retraining.

    ---
    **Internship Attribution:** Developed as part of the **CodeC Technologies AI Internship**.
    """
)
