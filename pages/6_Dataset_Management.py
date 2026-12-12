"""Page 6: CSV Dataset Upload, Validation, Cleaning, and Model Training."""

from __future__ import annotations

import streamlit as st

from src.data_loader import (
    CANONICAL_FIELDS,
    apply_column_mapping,
    load_csv_file,
    suggest_column_mapping,
    validate_weather_dataframe,
)
from src.preprocessing import preprocess_weather_data
from src.ui_helpers import (
    ensure_models_trained,
    init_session_state,
    inject_custom_css,
    load_sample_fallback_into_state,
    render_hero,
    render_metric_card,
    render_sidebar,
)

st.set_page_config(page_title="Dataset Management | WeatherWise AI", page_icon="🗂️", layout="wide")
inject_custom_css()
init_session_state()
render_sidebar()

render_hero(
    "🗂️ Dataset Management & CSV Pipeline",
    "Upload custom weather CSV files, map columns, validate records, clean missing values and outliers, download cleaned datasets, and retrain ML models.",
    badges=[("CSV Upload & Cleaning Pipeline", "actual")],
)

# Section 1: Upload or Load Sample
col_up, col_sample = st.columns([3, 1])
with col_up:
    uploaded_file = st.file_uploader(
        "Upload Weather CSV Dataset",
        type=["csv"],
        help="Upload any daily weather CSV containing a date column and temperature column(s).",
    )
with col_sample:
    st.markdown("<div style='height:1.7rem;'></div>", unsafe_allow_html=True)
    if st.button("📦 Load Offline Sample CSV", use_container_width=True):
        load_sample_fallback_into_state()
        ensure_models_trained(force=True)
        st.success("Loaded offline baseline sample dataset and trained ML models!")
        st.rerun()

if uploaded_file is not None:
    try:
        raw_upload = load_csv_file(uploaded_file)
        st.success(f"Loaded `{uploaded_file.name}` ({len(raw_upload):,} rows × {len(raw_upload.columns)} columns).")

        with st.expander("👀 Preview Uploaded Raw Data & Columns", expanded=True):
            st.write("**Detected Columns:**", list(raw_upload.columns))
            st.dataframe(raw_upload.head(15), use_container_width=True, hide_index=True)

        st.markdown("### 🔗 Map CSV Columns to WeatherWise Schema")
        suggested = suggest_column_mapping(raw_upload)
        col_options = ["(None)"] + list(raw_upload.columns)

        user_mapping: dict[str, str | None] = {}
        map_cols = st.columns(3)
        for idx, field in enumerate(CANONICAL_FIELDS):
            key = field["key"]
            label = field["label"] + (" *" if field["required"] else "")
            default_col = suggested.get(key)
            default_idx = col_options.index(default_col) if default_col in col_options else 0
            with map_cols[idx % 3]:
                chosen = st.selectbox(label, options=col_options, index=default_idx, key=f"map_{key}")
                user_mapping[key] = None if chosen == "(None)" else chosen

        handle_outliers = st.checkbox("Clip statistical outliers (3× IQR fence)", value=True)

        if st.button("🧹 Validate, Clean & Activate Uploaded Dataset", use_container_width=True):
            try:
                mapped_df = apply_column_mapping(raw_upload, user_mapping)
                is_valid, errors = validate_weather_dataframe(mapped_df, min_rows_for_ml=45)
                if not is_valid:
                    for err in errors:
                        st.error(err)
                else:
                    cleaned_df, report = preprocess_weather_data(
                        mapped_df, handle_outliers=handle_outliers
                    )
                    st.session_state["raw_df"] = raw_upload
                    st.session_state["cleaned_df"] = cleaned_df
                    st.session_state["preprocessing_report"] = report
                    st.session_state["data_source_label"] = f"Uploaded CSV ({uploaded_file.name})"
                    st.session_state["forecast_data"] = None
                    st.session_state["selected_city"] = {
                        "name": uploaded_file.name.replace(".csv", ""),
                        "country": "Custom CSV",
                        "latitude": 0.0,
                        "longitude": 0.0,
                        "timezone": "auto",
                        "display_name": f"CSV: {uploaded_file.name}",
                    }
                    with st.spinner("Training Linear Regression, Random Forest, and Decision Tree on uploaded dataset..."):
                        bundle = ensure_models_trained(force=True)
                    st.success(
                        f"Dataset cleaned ({len(cleaned_df):,} rows) and ML models trained! Best model: {bundle['best_model']}"
                    )
                    st.rerun()
            except ValueError as exc:
                st.error(f"Dataset validation error: {exc}")

    except ValueError as exc:
        st.error(f"Failed to read uploaded CSV: {exc}")

# Section 2: Active Cleaned Dataset Inspection & Download
st.markdown("### ✅ Active Cleaned Dataset & Preprocessing Audit")
cleaned = st.session_state.get("cleaned_df")
report = st.session_state.get("preprocessing_report")

if cleaned is not None and report is not None:
    r1, r2, r3, r4, r5 = st.columns(5)
    with r1:
        render_metric_card("Cleaned Rows", f"{report['cleaned_rows']:,}", f"From {report['original_rows']:,} raw")
    with r2:
        render_metric_card("Duplicates Removed", str(report["duplicates_removed"]), "Chronological Dedup")
    with r3:
        render_metric_card("Missing Imputed", str(report["missing_values_imputed"]), "Causal ffill/bfill")
    with r4:
        render_metric_card("Invalid Replaced", str(report["invalid_values_replaced"]), "Physical Bounds Check")
    with r5:
        render_metric_card("Outliers Clipped", str(report["outliers_clipped"]), "IQR Winsorization")

    act1, act2 = st.columns(2)
    with act1:
        st.download_button(
            "⬇️ Download Cleaned Dataset (CSV)",
            data=cleaned.to_csv(index=False).encode("utf-8"),
            file_name="weatherwise_cleaned_dataset.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with act2:
        if st.button("🤖 Train / Retrain ML Models on Active Dataset", use_container_width=True):
            with st.spinner("Training all 3 regression models..."):
                bundle = ensure_models_trained(force=True)
            if bundle:
                st.success(f"Training complete! Best model: {bundle['best_model']} (RMSE {bundle['metrics'][bundle['best_model']]['RMSE']:.3f} °C)")
            else:
                st.error("Active dataset needs at least 45 valid daily observations to train models.")

    with st.expander("📄 View Active Cleaned Dataset Preview"):
        st.dataframe(cleaned.head(50), use_container_width=True, hide_index=True)
else:
    st.info("No active cleaned dataset loaded.")
