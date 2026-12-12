"""Shared Streamlit UI styling, session state orchestration, and Plotly theming."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import generate_sample_weather_dataset
from src.preprocessing import preprocess_weather_data
from src.train_model import (
    DEFAULT_MODELS_DIR,
    compute_dataset_signature,
    load_model_bundle,
    train_and_evaluate_models,
)
from src.weather_api import (
    WeatherAPIError,
    fetch_forecast_weather,
    fetch_historical_weather,
    search_cities,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT_DIR / "assets"
DATA_DIR = ROOT_DIR / "data"
SAMPLE_CSV_PATH = DATA_DIR / "sample_weather.csv"

DEFAULT_CITY = {
    "name": "Mumbai",
    "admin1": "Maharashtra",
    "country": "India",
    "latitude": 19.0728,
    "longitude": 72.8826,
    "timezone": "Asia/Kolkata",
    "display_name": "Mumbai, Maharashtra, India",
}

ACCENT_CYAN = "#00d4ff"
ACCENT_PURPLE = "#8b5cf6"
ACCENT_EMERALD = "#10b981"
ACCENT_AMBER = "#f59e0b"
ACCENT_ROSE = "#f43f5e"


def inject_custom_css() -> None:
    """Inject modern dark glassmorphism theme CSS with cyan/purple accents."""
    st.markdown(
        """
        <style>
        /* Global Dark Navy Gradient Canvas */
        .stApp {
            background: radial-gradient(circle at 12% 18%, rgba(0, 212, 255, 0.10), transparent 35%),
                        radial-gradient(circle at 88% 12%, rgba(139, 92, 246, 0.14), transparent 40%),
                        linear-gradient(145deg, #050914 0%, #0a1530 52%, #0e1633 100%);
            color: #e2e8f0;
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(7, 13, 30, 0.96) 0%, rgba(12, 22, 48, 0.96) 100%);
            border-right: 1px solid rgba(0, 212, 255, 0.16);
        }

        /* Typography */
        h1, h2, h3, h4 {
            letter-spacing: -0.02em;
            font-weight: 700;
            color: #f8fafc;
        }

        /* Glassmorphism Hero Banner */
        .ww-hero {
            background: linear-gradient(135deg, rgba(15, 23, 42, 0.78), rgba(30, 41, 82, 0.58));
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid rgba(0, 212, 255, 0.25);
            border-radius: 18px;
            padding: 1.4rem 1.8rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 12px 32px rgba(2, 6, 23, 0.55);
            transition: border-color 0.25s ease, transform 0.25s ease;
        }
        .ww-hero:hover {
            border-color: rgba(139, 92, 246, 0.45);
        }
        .ww-hero-title {
            font-size: 1.9rem;
            font-weight: 800;
            background: linear-gradient(90deg, #00d4ff 0%, #a78bfa 60%, #e0e7ff 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0 0 0.35rem 0;
        }
        .ww-hero-sub {
            color: #cbd5e1;
            font-size: 0.98rem;
            margin: 0;
        }

        /* Glassmorphism Metric Cards */
        .ww-card {
            background: rgba(15, 23, 42, 0.62);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 16px;
            padding: 1.05rem 1.2rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 8px 24px rgba(2, 6, 23, 0.35);
            transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
        }
        .ww-card:hover {
            transform: translateY(-2px);
            border-color: rgba(0, 212, 255, 0.42);
            box-shadow: 0 12px 28px rgba(0, 212, 255, 0.12);
        }
        .ww-card-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94a3b8;
            margin-bottom: 0.35rem;
        }
        .ww-card-value {
            font-size: 1.6rem;
            font-weight: 700;
            color: #f8fafc;
            line-height: 1.2;
        }
        .ww-card-delta {
            font-size: 0.82rem;
            color: #38bdf8;
            margin-top: 0.3rem;
        }

        /* Source Distinction Badges */
        .ww-badge {
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            margin-right: 0.4rem;
        }
        .ww-badge-actual {
            background: rgba(0, 212, 255, 0.14);
            color: #38bdf8;
            border: 1px solid rgba(0, 212, 255, 0.35);
        }
        .ww-badge-forecast {
            background: rgba(16, 185, 129, 0.14);
            color: #34d399;
            border: 1px solid rgba(16, 185, 129, 0.35);
        }
        .ww-badge-ml {
            background: rgba(139, 92, 246, 0.18);
            color: #c4b5fd;
            border: 1px solid rgba(139, 92, 246, 0.45);
        }

        /* Buttons */
        .stButton > button, .stDownloadButton > button {
            background: linear-gradient(90deg, rgba(0, 212, 255, 0.22), rgba(139, 92, 246, 0.26));
            color: #f8fafc;
            border: 1px solid rgba(0, 212, 255, 0.45);
            border-radius: 10px;
            font-weight: 600;
            transition: all 0.2s ease;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            border-color: #00d4ff;
            box-shadow: 0 0 18px rgba(0, 212, 255, 0.28);
            transform: translateY(-1px);
        }

        /* Dataframes & Expanders */
        [data-testid="stExpander"] {
            background: rgba(15, 23, 42, 0.52);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 12px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str, badges: list[tuple[str, str]] | None = None) -> None:
    """Render a glassmorphism header banner."""
    badge_html = ""
    if badges:
        spans = []
        for label, kind in badges:
            cls = {
                "actual": "ww-badge ww-badge-actual",
                "forecast": "ww-badge ww-badge-forecast",
                "ml": "ww-badge ww-badge-ml",
            }.get(kind, "ww-badge ww-badge-actual")
            spans.append(f'<span class="{cls}">{label}</span>')
        badge_html = f'<div style="margin-top:0.65rem;">{"".join(spans)}</div>'

    st.markdown(
        f"""
        <div class="ww-hero">
            <div class="ww-hero-title">{title}</div>
            <p class="ww-hero-sub">{subtitle}</p>
            {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, delta: str = "") -> None:
    """Render a sleek glassmorphism KPI card."""
    delta_html = f'<div class="ww-card-delta">{delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="ww-card">
            <div class="ww-card-label">{label}</div>
            <div class="ww-card-value">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_fig(fig: go.Figure, title: str = "", height: int = 420) -> go.Figure:
    """Apply consistent dark glass theme styling to Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#f8fafc")) if title else None,
        paper_bgcolor="rgba(15, 23, 42, 0.45)",
        plot_bgcolor="rgba(10, 17, 38, 0.45)",
        font=dict(color="#cbd5e1", family="Inter, Segoe UI, sans-serif"),
        height=height,
        margin=dict(l=40, r=24, t=54 if title else 28, b=40),
        legend=dict(
            bgcolor="rgba(15, 23, 42, 0.65)",
            bordercolor="rgba(148, 163, 184, 0.2)",
            borderwidth=1,
            font=dict(color="#e2e8f0"),
        ),
        xaxis=dict(
            gridcolor="rgba(148, 163, 184, 0.12)",
            zerolinecolor="rgba(148, 163, 184, 0.2)",
        ),
        yaxis=dict(
            gridcolor="rgba(148, 163, 184, 0.12)",
            zerolinecolor="rgba(148, 163, 184, 0.2)",
        ),
        hovermode="x unified",
    )
    return fig


def load_city_weather_into_state(
    city: dict[str, Any],
    start_dt: date,
    end_dt: date,
) -> bool:
    """Fetch Open-Meteo historical and forecast weather for `city` and update session state."""
    st.session_state["selected_city"] = city
    st.session_state["date_start"] = start_dt
    st.session_state["date_end"] = end_dt

    try:
        hist_df = fetch_historical_weather(
            latitude=city["latitude"],
            longitude=city["longitude"],
            start_date=start_dt,
            end_date=end_dt,
            timezone=city.get("timezone", "auto"),
        )
        cleaned_df, report = preprocess_weather_data(hist_df)
        st.session_state["raw_df"] = hist_df
        st.session_state["cleaned_df"] = cleaned_df
        st.session_state["preprocessing_report"] = report
        st.session_state["data_source_label"] = "Open-Meteo Historical Archive"
        st.session_state["api_error"] = None
    except WeatherAPIError as exc:
        st.session_state["api_error"] = str(exc)
        return False

    try:
        forecast = fetch_forecast_weather(
            latitude=city["latitude"],
            longitude=city["longitude"],
            forecast_days=7,
            timezone=city.get("timezone", "auto"),
        )
        st.session_state["forecast_data"] = forecast
    except WeatherAPIError:
        st.session_state["forecast_data"] = None

    return True


def load_sample_fallback_into_state() -> None:
    """Load local baseline weather CSV when offline or user requests demo data."""
    if SAMPLE_CSV_PATH.exists():
        raw_df = pd.read_csv(SAMPLE_CSV_PATH)
    else:
        raw_df = generate_sample_weather_dataset(save_path=SAMPLE_CSV_PATH, years=3)

    cleaned_df, report = preprocess_weather_data(raw_df)
    st.session_state["raw_df"] = raw_df
    st.session_state["cleaned_df"] = cleaned_df
    st.session_state["preprocessing_report"] = report
    st.session_state["selected_city"] = {
        **DEFAULT_CITY,
        "display_name": "Demo Baseline (Synthetic Sample)",
        "name": "Demo Baseline",
    }
    st.session_state["forecast_data"] = None
    st.session_state["data_source_label"] = "Sample Offline Baseline"


def init_session_state() -> None:
    """Initialize global Streamlit session state and load initial weather data."""
    defaults: dict[str, Any] = {
        "selected_city": DEFAULT_CITY,
        "date_start": date.today() - timedelta(days=365 * 3),
        "date_end": date.today() - timedelta(days=2),
        "raw_df": None,
        "cleaned_df": None,
        "preprocessing_report": None,
        "forecast_data": None,
        "model_bundle": None,
        "prediction_history": [],
        "city_search_results": [DEFAULT_CITY],
        "data_source_label": "Open-Meteo Historical Archive",
        "api_error": None,
        "initialized": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    if not st.session_state["initialized"] or st.session_state["cleaned_df"] is None:
        st.session_state["initialized"] = True
        success = load_city_weather_into_state(
            st.session_state["selected_city"],
            st.session_state["date_start"],
            st.session_state["date_end"],
        )
        if not success and st.session_state["cleaned_df"] is None:
            load_sample_fallback_into_state()


def ensure_models_trained(force: bool = False) -> dict[str, Any] | None:
    """Ensure ML models are trained for the currently active cleaned dataset."""
    cleaned_df = st.session_state.get("cleaned_df")
    if cleaned_df is None or len(cleaned_df) < 45:
        return None

    location_label = st.session_state["selected_city"]["display_name"]
    sig = compute_dataset_signature(cleaned_df, location_label)

    current_bundle = st.session_state.get("model_bundle")
    if (
        not force
        and current_bundle is not None
        and current_bundle.get("dataset_signature") == sig
    ):
        return current_bundle

    if not force:
        disk_bundle = load_model_bundle(DEFAULT_MODELS_DIR)
        if disk_bundle is not None and disk_bundle.get("dataset_signature") == sig:
            st.session_state["model_bundle"] = disk_bundle
            return disk_bundle

    bundle = train_and_evaluate_models(
        cleaned_df=cleaned_df,
        test_ratio=0.2,
        location_label=location_label,
        save_dir=DEFAULT_MODELS_DIR,
    )
    st.session_state["model_bundle"] = bundle
    return bundle


def render_sidebar() -> None:
    """Render shared WeatherWise AI sidebar with location search and active status."""
    with st.sidebar:
        logo_path = ASSETS_DIR / "logo.png"
        if logo_path.exists():
            st.image(str(logo_path), width=175)
        st.markdown("### 🌦️ WEATHERWISE AI")
        st.caption("Intelligent Weather Analytics & ML Prediction")
        st.divider()

        st.markdown("#### 📍 Location & Date Range")
        city_query = st.text_input(
            "Search City",
            value=st.session_state["selected_city"].get("name", "Mumbai"),
            placeholder="e.g., London, Tokyo, New York",
            key="sidebar_city_query",
        )
        if st.button("🔍 Find City", use_container_width=True):
            with st.spinner("Searching Open-Meteo Geocoding..."):
                try:
                    matches = search_cities(city_query, count=8)
                    if matches:
                        st.session_state["city_search_results"] = matches
                        st.success(f"Found {len(matches)} matching location(s).")
                    else:
                        st.warning("No matching cities found. Try another spelling.")
                except WeatherAPIError as exc:
                    st.error(str(exc))

        results = st.session_state.get("city_search_results") or [DEFAULT_CITY]
        labels = [c["display_name"] for c in results]
        current_label = st.session_state["selected_city"].get("display_name")
        default_idx = labels.index(current_label) if current_label in labels else 0
        chosen_label = st.selectbox("Select Location", labels, index=default_idx)
        chosen_city = results[labels.index(chosen_label)]

        col_s, col_e = st.columns(2)
        with col_s:
            start_dt = st.date_input(
                "Start Date",
                value=st.session_state["date_start"],
                max_value=date.today() - timedelta(days=3),
            )
        with col_e:
            end_dt = st.date_input(
                "End Date",
                value=st.session_state["date_end"],
                max_value=date.today() - timedelta(days=1),
            )

        if st.button("⬇️ Fetch Weather Data", use_container_width=True):
            with st.spinner(f"Fetching weather data for {chosen_city['name']}..."):
                ok = load_city_weather_into_state(chosen_city, start_dt, end_dt)
                if ok:
                    ensure_models_trained(force=True)
                    st.success("Dataset updated & ML models trained!")
                    st.rerun()
                else:
                    st.error(st.session_state.get("api_error", "Failed to fetch weather data."))

        st.divider()
        st.markdown("#### 📊 Active Dataset Status")
        cleaned = st.session_state.get("cleaned_df")
        if cleaned is not None:
            st.caption(f"**Location:** {st.session_state['selected_city']['display_name']}")
            st.caption(f"**Source:** {st.session_state['data_source_label']}")
            st.caption(f"**Records:** {len(cleaned):,} daily rows")
            st.caption(
                f"**Span:** {cleaned['date'].min().strftime('%Y-%m-%d')} → {cleaned['date'].max().strftime('%Y-%m-%d')}"
            )
        bundle = st.session_state.get("model_bundle")
        if bundle:
            st.caption(f"**Best ML Model:** {bundle['best_model']}")
        pred_count = len(st.session_state.get("prediction_history", []))
        st.caption(f"**Session Predictions:** {pred_count}")

        if st.session_state.get("api_error"):
            st.warning(f"API Notice: {st.session_state['api_error']}")
