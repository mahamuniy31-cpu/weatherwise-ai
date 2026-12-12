"""Page 4: Machine Learning Model Performance Comparison."""

from __future__ import annotations

import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st

from src.evaluation import build_evaluation_table, compute_residuals
from src.ui_helpers import (
    ACCENT_AMBER,
    ACCENT_CYAN,
    ACCENT_EMERALD,
    ACCENT_PURPLE,
    ACCENT_ROSE,
    ensure_models_trained,
    init_session_state,
    inject_custom_css,
    render_hero,
    render_metric_card,
    render_sidebar,
    style_plotly_fig,
)

st.set_page_config(page_title="Model Performance | WeatherWise AI", page_icon="🧪", layout="wide")
inject_custom_css()
init_session_state()
bundle = ensure_models_trained(force=False)
render_sidebar()

city = st.session_state["selected_city"]
render_hero(
    f"🧪 Model Performance & Evaluation — {city['display_name']}",
    "Honest chronological train/test comparison across Linear Regression, Random Forest Regressor, and Decision Tree Regressor on the exact same unseen test period.",
    badges=[("Chronological Holdout Evaluation (No Shuffling)", "ml")],
)

if bundle is None:
    st.warning("Dataset does not have enough records to train and evaluate models.")
    st.stop()

col_info, col_btn = st.columns([4, 1])
with col_info:
    st.caption(
        f"**Train Window:** {bundle['train_period']} ({bundle['train_size']} rows)  |  "
        f"**Test Window:** {bundle['test_period']} ({bundle['test_size']} rows)  |  "
        f"**Trained At:** {bundle['trained_at']}"
    )
with col_btn:
    if st.button("🔄 Retrain Models", use_container_width=True):
        with st.spinner("Retraining all three regression models..."):
            bundle = ensure_models_trained(force=True)
        st.success("Models retrained and saved via Joblib!")
        st.rerun()

metrics_map = bundle["metrics"]
best_model = bundle["best_model"]
best_metrics = metrics_map[best_model]

st.success(
    f"🏆 **Best Performing Model (Lowest Test RMSE):** {best_model} — "
    f"RMSE: **{best_metrics['RMSE']:.3f} °C**, MAE: **{best_metrics['MAE']:.3f} °C**, R²: **{best_metrics['R2']:.3f}**"
)

# Cards for each algorithm
m_cols = st.columns(3)
for idx, model_name in enumerate(["Linear Regression", "Random Forest Regressor", "Decision Tree Regressor"]):
    m = metrics_map[model_name]
    tag = "🏆 Best Model" if model_name == best_model else "Evaluated on Same Test Set"
    with m_cols[idx]:
        render_metric_card(
            model_name,
            f"RMSE {m['RMSE']:.3f} °C",
            f"MAE: {m['MAE']:.3f} | MSE: {m['MSE']:.3f} | R²: {m['R2']:.3f} • {tag}",
        )

# Evaluation Table
st.markdown("### 📊 Model Evaluation Metrics Table")
eval_table = build_evaluation_table(metrics_map)
st.dataframe(eval_table, use_container_width=True, hide_index=True)

# Bar Chart Comparison
c_bar, c_scatter = st.columns(2)
with c_bar:
    melted = eval_table.melt(
        id_vars=["Model"],
        value_vars=["MAE (°C)", "RMSE (°C)", "R² Score"],
        var_name="Metric",
        value_name="Value",
    )
    fig_bar = px.bar(
        melted,
        x="Metric",
        y="Value",
        color="Model",
        barmode="group",
        color_discrete_sequence=[ACCENT_CYAN, ACCENT_PURPLE, ACCENT_AMBER],
    )
    style_plotly_fig(fig_bar, title="Model Comparison: MAE, RMSE & R² Score", height=400)
    st.plotly_chart(fig_bar, use_container_width=True)

# Actual vs Predicted Scatterplot
test_df = bundle["test_results"]
with c_scatter:
    inspect_model = st.selectbox(
        "Inspect Scatter & Residuals for Model",
        options=["Linear Regression", "Random Forest Regressor", "Decision Tree Regressor"],
        index=["Linear Regression", "Random Forest Regressor", "Decision Tree Regressor"].index(best_model),
    )
    y_true = test_df["actual_temp_mean"]
    y_pred = test_df[inspect_model]
    min_v = float(min(y_true.min(), y_pred.min()))
    max_v = float(max(y_true.max(), y_pred.max()))

    fig_scat = go.Figure()
    fig_scat.add_trace(
        go.Scatter(
            x=y_true,
            y=y_pred,
            mode="markers",
            name="Test Observations",
            marker=dict(color=ACCENT_CYAN, size=7, opacity=0.75),
        )
    )
    fig_scat.add_trace(
        go.Scatter(
            x=[min_v, max_v],
            y=[min_v, max_v],
            mode="lines",
            name="Ideal Fit (y = x)",
            line=dict(color=ACCENT_ROSE, dash="dash", width=2),
        )
    )
    style_plotly_fig(fig_scat, title=f"Actual vs Predicted Temperature ({inspect_model})", height=340)
    fig_scat.update_xaxes(title_text="Actual Temperature (°C)")
    fig_scat.update_yaxes(title_text="Predicted Temperature (°C)")
    st.plotly_chart(fig_scat, use_container_width=True)

# Time-series overlay on test period & Residual Distribution
r_left, r_right = st.columns(2)
with r_left:
    fig_ts = go.Figure()
    fig_ts.add_trace(go.Scatter(x=test_df["date"], y=test_df["actual_temp_mean"], name="Actual Test Temp", line=dict(color="#f8fafc", width=2.4)))
    fig_ts.add_trace(go.Scatter(x=test_df["date"], y=test_df["Linear Regression"], name="Linear Regression", line=dict(color=ACCENT_CYAN, width=1.6, dash="dot")))
    fig_ts.add_trace(go.Scatter(x=test_df["date"], y=test_df["Random Forest Regressor"], name="Random Forest", line=dict(color=ACCENT_PURPLE, width=1.8)))
    fig_ts.add_trace(go.Scatter(x=test_df["date"], y=test_df["Decision Tree Regressor"], name="Decision Tree", line=dict(color=ACCENT_AMBER, width=1.5, dash="dash")))
    style_plotly_fig(fig_ts, title="Test Period Chronological Predictions vs Actual", height=400)
    st.plotly_chart(fig_ts, use_container_width=True)

with r_right:
    residuals = compute_residuals(test_df["actual_temp_mean"], test_df[inspect_model])
    fig_res, ax = plt.subplots(figsize=(7, 4.3), facecolor="#0b132b")
    ax.set_facecolor("#0f172a")
    sns.histplot(residuals, kde=True, bins=24, color="#00d4ff", edgecolor="#1e293b", ax=ax)
    ax.axvline(0, color="#f43f5e", linestyle="--", linewidth=1.6, label="Zero Error")
    ax.set_title(f"Residual Error Distribution — {inspect_model}", color="#f8fafc", fontsize=12, fontweight="bold")
    ax.set_xlabel("Residual (Actual − Predicted) [°C]", color="#cbd5e1")
    ax.set_ylabel("Frequency", color="#cbd5e1")
    ax.tick_params(colors="#94a3b8")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")
    plt.tight_layout()
    st.pyplot(fig_res, use_container_width=True)
    plt.close(fig_res)
