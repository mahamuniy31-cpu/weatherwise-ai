"""Page 5: Statistical Weather Insights."""

from __future__ import annotations

import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st

from src.insights import generate_weather_insights
from src.ui_helpers import (
    ACCENT_CYAN,
    ACCENT_EMERALD,
    ACCENT_PURPLE,
    ACCENT_ROSE,
    init_session_state,
    inject_custom_css,
    render_hero,
    render_metric_card,
    render_sidebar,
    style_plotly_fig,
)

st.set_page_config(page_title="Weather Insights | WeatherWise AI", page_icon="💡", layout="wide")
inject_custom_css()
init_session_state()
render_sidebar()

city = st.session_state["selected_city"]
cleaned_df = st.session_state.get("cleaned_df")

render_hero(
    f"💡 Statistical Weather Insights — {city['display_name']}",
    "Data-driven statistical summaries computed directly from your active historical weather dataset.",
    badges=[("Statistical Analysis (Actual Observations)", "actual")],
)

if cleaned_df is None or cleaned_df.empty:
    st.warning("No dataset available to analyze.")
    st.stop()

insights = generate_weather_insights(cleaned_df)

# Top KPI Cards
k1, k2, k3, k4 = st.columns(4)
with k1:
    render_metric_card("Warmest Month", insights["warmest_month"], f"Mean: {insights['warmest_month_temp']:.1f} °C")
with k2:
    render_metric_card("Coldest Month", insights["coldest_month"], f"Mean: {insights['coldest_month_temp']:.1f} °C")
with k3:
    render_metric_card("Temp Variability (Std)", f"±{insights['temp_std']:.2f} °C", f"Diurnal Avg: {insights['avg_diurnal_range']:.1f} °C")
with k4:
    render_metric_card("Linear Trend Slope", f"{insights['slope_per_year']:+.2f} °C/yr", f"Span: {insights['span_years']:.1f} yrs")

# Bullet insights box
st.markdown("### 📌 Key Data-Driven Findings")
for item in insights["bullet_insights"]:
    st.markdown(f"- {item}")

# Charts: Monthly Profile & Seasonal Comparison
c_left, c_right = st.columns(2)
monthly_df = insights["monthly_stats"]
seasonal_df = insights["seasonal_stats"]

with c_left:
    fig_m = go.Figure()
    fig_m.add_trace(
        go.Bar(
            x=monthly_df["month_name"],
            y=monthly_df["avg_temp"],
            name="Avg Temp (°C)",
            marker_color=ACCENT_CYAN,
        )
    )
    fig_m.add_trace(
        go.Scatter(
            x=monthly_df["month_name"],
            y=monthly_df["max_temp"],
            name="Record Max (°C)",
            line=dict(color=ACCENT_ROSE, dash="dot"),
        )
    )
    fig_m.add_trace(
        go.Scatter(
            x=monthly_df["month_name"],
            y=monthly_df["min_temp"],
            name="Record Min (°C)",
            line=dict(color=ACCENT_PURPLE, dash="dot"),
        )
    )
    style_plotly_fig(fig_m, title="Monthly Average, Record High & Record Low Temperature", height=400)
    st.plotly_chart(fig_m, use_container_width=True)

with c_right:
    fig_s = px.bar(
        seasonal_df,
        x="season",
        y="avg_temp",
        color="season",
        text_auto=".1f",
        color_discrete_sequence=[ACCENT_CYAN, ACCENT_EMERALD, ACCENT_ROSE, ACCENT_PURPLE],
        labels={"season": "Season", "avg_temp": "Mean Temperature (°C)"},
    )
    style_plotly_fig(fig_s, title="Seasonal Mean Temperature Comparison", height=400)
    st.plotly_chart(fig_s, use_container_width=True)

# Seaborn Heatmap of Year vs Month Mean Temperature
st.markdown("### 🗺️ Year × Month Temperature Heatmap")
heat_df = cleaned_df.copy()
heat_df["year"] = heat_df["date"].dt.year
heat_df["month"] = heat_df["date"].dt.month
pivot = heat_df.pivot_table(index="year", columns="month", values="temp_mean", aggfunc="mean")

fig_h, ax = plt.subplots(figsize=(11, max(3.2, 0.75 * len(pivot))), facecolor="#0b132b")
ax.set_facecolor("#0f172a")
sns.heatmap(
    pivot,
    annot=True,
    fmt=".1f",
    cmap="coolwarm",
    linewidths=0.5,
    linecolor="#0f172a",
    cbar_kws={"label": "Mean Temp (°C)"},
    ax=ax,
)
ax.set_title("Mean Monthly Temperature (°C) Across Observed Years", color="#f8fafc", fontsize=12, fontweight="bold")
ax.set_xlabel("Month", color="#cbd5e1")
ax.set_ylabel("Year", color="#cbd5e1")
ax.tick_params(colors="#cbd5e1")
plt.tight_layout()
st.pyplot(fig_h, use_container_width=True)
plt.close(fig_h)

with st.expander("📋 Seasonal & Monthly Statistical Tables"):
    st.markdown("**Seasonal Breakdown**")
    st.dataframe(seasonal_df, use_container_width=True, hide_index=True)
    st.markdown("**Monthly Breakdown**")
    st.dataframe(monthly_df, use_container_width=True, hide_index=True)
