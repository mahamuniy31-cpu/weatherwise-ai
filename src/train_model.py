"""Chronological model training, evaluation, and Joblib persistence."""

from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.evaluation import compute_regression_metrics, select_best_model
from src.feature_engineering import MODEL_FEATURES, engineer_features

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_BUNDLE_FILENAME = "weatherwise_models.joblib"

MODEL_EXPLANATIONS: dict[str, str] = {
    "Linear Regression": (
        "Fits a weighted linear combination of calendar seasonality (sine/cosine of day-of-year), "
        "long-term year trend, and recent lagged temperatures. Fast, interpretable, and effective "
        "at capturing smooth linear trends and seasonal baselines."
    ),
    "Random Forest Regressor": (
        "Combines an ensemble of 150 decision trees trained on bootstrapped subsets of historical "
        "observations. Captures nonlinear interactions between seasonal cycles and recent temperature "
        "momentum while reducing single-tree overfitting."
    ),
    "Decision Tree Regressor": (
        "Learns hierarchical threshold rules over seasonal indicators and lagged temperatures. "
        "Captures nonlinear regime shifts transparently, though individual trees can be more "
        "step-wise than ensembles."
    ),
}


def _create_estimator(model_name: str, random_state: int = 42):
    if model_name == "Linear Regression":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", LinearRegression()),
            ]
        )
    if model_name == "Random Forest Regressor":
        return RandomForestRegressor(
            n_estimators=150,
            max_depth=12,
            min_samples_leaf=3,
            random_state=random_state,
        )
    if model_name == "Decision Tree Regressor":
        return DecisionTreeRegressor(
            max_depth=10,
            min_samples_leaf=5,
            random_state=random_state,
        )
    raise ValueError(f"Unsupported model name: {model_name}")


def compute_dataset_signature(df: pd.DataFrame, location_label: str = "") -> str:
    """Compute a lightweight deterministic signature for the active dataset."""
    if df is None or df.empty:
        return "empty"
    date_min = str(df["date"].min())
    date_max = str(df["date"].max())
    mean_sum = round(float(df["temp_mean"].sum()), 4)
    raw = f"{location_label}|{len(df)}|{date_min}|{date_max}|{mean_sum}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def train_and_evaluate_models(
    cleaned_df: pd.DataFrame,
    test_ratio: float = 0.2,
    location_label: str = "Unknown Location",
    save_dir: Path | None = DEFAULT_MODELS_DIR,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train Linear Regression, Random Forest, and Decision Tree chronologically.

    Splits data without shuffling so all models are evaluated on the exact same future test period.
    Trains primary models for `temp_mean` and auxiliary models for `temp_max` and `temp_min`,
    then refits final forecasting models on the full historical feature set after evaluation
    or retains evaluated test artifacts alongside full-history models.
    """
    feat_df = engineer_features(cleaned_df, target_col="temp_mean", drop_warmup=True)
    if len(feat_df) < 30:
        raise ValueError(
            f"Only {len(feat_df)} usable rows remain after lag feature engineering; need at least 30 rows."
        )

    split_idx = int(len(feat_df) * (1.0 - test_ratio))
    split_idx = max(20, min(split_idx, len(feat_df) - 7))

    train_df = feat_df.iloc[:split_idx].copy()
    test_df = feat_df.iloc[split_idx:].copy()

    X_train = train_df[MODEL_FEATURES]
    y_train = train_df["temp_mean"]
    X_test = test_df[MODEL_FEATURES]
    y_test = test_df["temp_mean"]

    X_full = feat_df[MODEL_FEATURES]
    y_full = feat_df["temp_mean"]

    has_bounds = (
        "temp_max" in feat_df.columns
        and "temp_min" in feat_df.columns
        and feat_df["temp_max"].notna().all()
        and feat_df["temp_min"].notna().all()
    )

    model_names = [
        "Linear Regression",
        "Random Forest Regressor",
        "Decision Tree Regressor",
    ]

    metrics_by_model: dict[str, dict[str, float]] = {}
    test_predictions: dict[str, list[float]] = {}
    trained_models: dict[str, dict[str, Any]] = {}

    for name in model_names:
        # 1. Fit on chronological training split and evaluate on unseen chronological test period
        eval_est = _create_estimator(name, random_state=random_state)
        eval_est.fit(X_train, y_train)
        y_pred_test = eval_est.predict(X_test)

        metrics_by_model[name] = compute_regression_metrics(y_test, y_pred_test)
        test_predictions[name] = [float(v) for v in y_pred_test]

        # 2. Fit forecasting estimators on full available historical data so future predictions
        #    reflect the most recent observations while test metrics remain strictly honest
        full_mean_est = _create_estimator(name, random_state=random_state)
        full_mean_est.fit(X_full, y_full)

        full_max_est = None
        full_min_est = None
        if has_bounds:
            full_max_est = _create_estimator(name, random_state=random_state)
            full_max_est.fit(X_full, feat_df["temp_max"])

            full_min_est = _create_estimator(name, random_state=random_state)
            full_min_est.fit(X_full, feat_df["temp_min"])

        trained_models[name] = {
            "mean_model": full_mean_est,
            "max_model": full_max_est,
            "min_model": full_min_est,
            "eval_model": eval_est,
        }

    best_model = select_best_model(metrics_by_model)

    test_results_df = pd.DataFrame(
        {
            "date": test_df["date"].values,
            "actual_temp_mean": y_test.values,
        }
    )
    for name in model_names:
        test_results_df[name] = test_predictions[name]

    bundle: dict[str, Any] = {
        "models": trained_models,
        "metrics": metrics_by_model,
        "best_model": best_model,
        "feature_names": MODEL_FEATURES,
        "test_results": test_results_df,
        "train_size": len(train_df),
        "test_size": len(test_df),
        "train_period": f"{train_df['date'].min().strftime('%Y-%m-%d')} to {train_df['date'].max().strftime('%Y-%m-%d')}",
        "test_period": f"{test_df['date'].min().strftime('%Y-%m-%d')} to {test_df['date'].max().strftime('%Y-%m-%d')}",
        "location_label": location_label,
        "dataset_signature": compute_dataset_signature(cleaned_df, location_label),
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        model_path = save_dir / MODEL_BUNDLE_FILENAME
        joblib.dump(bundle, model_path)
        bundle["saved_path"] = str(model_path)

    return bundle


def load_model_bundle(save_dir: Path = DEFAULT_MODELS_DIR) -> dict[str, Any] | None:
    """Load persisted model bundle from disk if available."""
    model_path = save_dir / MODEL_BUNDLE_FILENAME
    if not model_path.exists():
        return None
    try:
        return joblib.load(model_path)
    except Exception:
        return None
