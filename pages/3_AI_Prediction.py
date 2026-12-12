"""Page 3: AI Temperature Prediction."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from src.prediction import predict_future_temperatures
from src.train_model import MODEL_EXPLANATIONS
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

st.set_page_config(page_title="AI Prediction | WeatherWise AI", page_icon="🤖", layout="wide")
inject_custom_css()
init_session_state()
bundle = ensure_models_trained(force=False)
render_sidebar()

city = st.session_state["selected_city"]
cleaned_df = st.session_state.get("cleaned_df")
forecast_data = st.session_state.get("forecast_data")

render_hero(
    f"🤖 AI Temperature Prediction — {city['display_name']}",
    "Generate multi-step recursive temperature predictions using trained scikit-learn regression models without future-data leakage.",
    badges=[
        ("Actual Historical Observations", "actual"),
        ("Experimental ML Estimates", "ml"),
        ("Open-Meteo External Forecast (Separate)", "forecast"),
    ],
)

if cleaned_df is None or bundle is None:
    st.warning("At least 45 valid daily observations are needed to train ML models and predict future temperatures.")
    st.stop()

st.info(
    "**Disclaimer:** Machine learning predictions below are **experimental statistical estimates** derived from historical temperature lags and seasonal cycles — they are **not** official meteorological forecasts."
)

# Controls
model_options = list(bundle["models"].keys())
default_model_idx = model_options.index(bundle["best_model"]) if bundle["best_model"] in model_options else 0

ctrl1, ctrl2, ctrl3 = st.columns([2, 2, 1])
with ctrl1:
    selected_model = st.selectbox(
        "Select Machine Learning Model",
        options=model_options,
        index=default_model_idx,
        help="Best-performing model on the chronological test split is pre-selected.",
    )
with ctrl2:
    horizon_label = st.selectbox(
        "Select Prediction Horizon",
        options=["Next 7 days", "Next 15 days", "Next 30 days"],
        index=0,
    )
horizon_days = int(horizon_label.split()[1])

with ctrl3:
    st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
    run_btn = st.button("🚀 Predict Temperature", use_container_width=True)

# Auto-run initial prediction or update on click
if run_btn or "latest_prediction" not in st.session_state or st.session_state.get("latest_prediction_sig") != (
    bundle["dataset_signature"],
    selected_model,
    horizon_days,
):
    with st.spinner(f"Running {horizon_days}-day recursive forecast with {selected_model}..."):
        result = predict_future_temperatures(
            cleaned_df=cleaned_df,
            model_bundle=bundle,
            model_name=selected_model,
            horizon_days=horizon_days,
        )
        st.session_state["latest_prediction"] = result
        st.session_state["latest_prediction_sig"] = (
            bundle["dataset_signature"],
            selected_model,
            horizon_days,
        )
        if run_btn:
            st.session_state["prediction_history"].insert(
                0,
                {
                    "Location": city["display_name"],
                    "Model": selected_model,
                    "Horizon": f"{horizon_days} days",
                    "Avg Predicted (°C)": result["avg_predicted_temp"],
                    "Trend": f"{result['trend_label']} ({result['net_change']:+.2f} °C)",
                    "Start Date": result["predictions"]["date"].min().strftime("%Y-%m-%d"),
                    "End Date": result["predictions"]["date"].max().strftime("%Y-%m-%d"),
                },
            )

result = st.session_state["latest_prediction"]
pred_df = result["predictions"]

# Summary Cards
s1, s2, s3, s4, s5 = st.columns(5)
with s1:
    render_metric_card("Selected Model", selected_model.replace(" Regressor", ""), f"Horizon: {horizon_days} Days")
with s2:
    render_metric_card("Avg Predicted Mean", f"{result['avg_predicted_temp']:.1f} °C", f"Last Obs: {result['last_observed_temp']:.1f} °C")
with s3:
    render_metric_card("Predicted Peak Max", f"{result['max_predicted_temp']:.1f} °C", "Upper Estimate")
with s4:
    render_metric_card("Predicted Low Min", f"{result['min_predicted_temp']:.1f} °C", "Lower Estimate")
with s5:
    render_metric_card("Projected Trend", result["trend_label"], f"Net Δ: {result['net_change']:+.2f} °C")

# Interactive Comparison Chart: Historical Observed vs ML Predicted
recent_hist = cleaned_df.tail(60).copy()
fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=recent_hist["date"],
        y=recent_hist["temp_mean"],
        mode="lines",
        name="Historical Observed Mean (°C)",
        line=dict(color=ACCENT_CYAN, width=2.4),
    )
)

# Connect last observed point visually with dashed purple ML line
fig.add_trace(
    go.Scatter(
        x=pred_df["date"],
        y=pred_df["predicted_temp_mean"],
        mode="lines+markers",
        name=f"ML Predicted Mean ({selected_model})",
        line=dict(color=ACCENT_PURPLE, width=3, dash="dash"),
        marker=dict(size=7, color="#c4b5fd"),
    )
)

fig.add_trace(
    go.Scatter(
        x=pred_df["date"],
        y=pred_df["predicted_temp_max"],
        mode="lines",
        name="ML Predicted Max (°C)",
        line=dict(color="rgba(167, 139, 250, 0.45)", width=1.2, dash="dot"),
    )
)
fig.add_trace(
    go.Scatter(
        x=pred_df["date"],
        y=pred_df["predicted_temp_min"],
        mode="lines",
        name="ML Predicted Min (°C)",
        line=dict(color="rgba(167, 139, 250, 0.45)", width=1.2, dash="dot"),
        fill="tonexty",
        fillcolor="rgba(139, 92, 246, 0.14)",
    )
)

style_plotly_fig(
    fig,
    title=f"Observed History (Last 60 Days) vs {horizon_days}-Day Experimental ML Prediction ({selected_model})",
    height=460,
)
st.plotly_chart(fig, use_container_width=True)

# Model explanation & downloadable table
exp_col, tbl_col = st.columns([1, 2])
with exp_col:
    st.markdown(f"#### 🧠 How {selected_model} Works")
    st.info(MODEL_EXPLANATIONS.get(selected_model, ""))
    st.caption(result["disclaimer"])

with tbl_col:
    st.markdown("#### 📋 Daily ML Temperature Predictions")
    display_pred = pred_df.copy()
    display_pred["date"] = display_pred["date"].dt.strftime("%Y-%m-%d")
    st.dataframe(display_pred, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download Prediction Results (CSV)",
        data=display_pred.to_csv(index=False).encode("utf-8"),
        file_name=f"weatherwise_ml_prediction_{horizon_days}d.csv",
        mime="text/csv",
    )

# Separate Open-Meteo External Short-Term Forecast Comparison
if forecast_data and not forecast_data["daily"].empty:
    with st.expander("🌐 View Separate Open-Meteo Short-Term External Forecast"):
        st.caption(
            "Shown separately from ML predictions: Open-Meteo provides physics-based numerical weather forecasts for the next 7 days."
        )
        ext_df = forecast_data["daily"].copy()
        ext_df["date"] = ext_df["date"].dt.strftime("%Y-%m-%d")
        st.dataframe(
            ext_df[["date", "temp_mean", "temp_max", "temp_min", "precipitation", "wind_speed", "weather_condition"]],
            use_container_width=True,
            hide_index=True,
        )

# Session Prediction History
if st.session_state["prediction_history"]:
    with st.expander("🕘 Session Prediction History"):
        st.dataframe(st.session_state["prediction_history"], use_container_width=True, hide_index=True)
