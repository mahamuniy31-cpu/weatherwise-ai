"""Automated tests for chronological ML training, evaluation, prediction, and insights."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import generate_sample_weather_dataset
from src.evaluation import build_evaluation_table, compute_regression_metrics, select_best_model
from src.insights import generate_weather_insights
from src.prediction import predict_future_temperatures
from src.preprocessing import preprocess_weather_data
from src.train_model import load_model_bundle, train_and_evaluate_models


@pytest.fixture
def sample_cleaned_df() -> pd.DataFrame:
    raw = generate_sample_weather_dataset(save_path=None, years=2, seed=123)
    cleaned, _ = preprocess_weather_data(raw)
    return cleaned


def test_train_evaluate_and_joblib_persistence(sample_cleaned_df: pd.DataFrame, tmp_path: Path):
    bundle = train_and_evaluate_models(
        cleaned_df=sample_cleaned_df,
        test_ratio=0.2,
        location_label="Test City",
        save_dir=tmp_path,
    )

    assert set(bundle["models"].keys()) == {
        "Linear Regression",
        "Random Forest Regressor",
        "Decision Tree Regressor",
    }
    assert bundle["best_model"] in bundle["models"]
    assert bundle["train_size"] > bundle["test_size"] > 0

    # Chronological check: test dates strictly follow train dates
    test_dates = pd.to_datetime(bundle["test_results"]["date"])
    assert test_dates.is_monotonic_increasing

    # Metrics check
    eval_table = build_evaluation_table(bundle["metrics"])
    assert len(eval_table) == 3
    for model_name, metrics in bundle["metrics"].items():
        assert metrics["MAE"] >= 0
        assert metrics["MSE"] >= 0
        assert metrics["RMSE"] == pytest.approx(metrics["MSE"] ** 0.5, abs=1e-2)

    loaded = load_model_bundle(tmp_path)
    assert loaded is not None
    assert loaded["best_model"] == bundle["best_model"]


@pytest.mark.parametrize("horizon", [7, 15, 30])
def test_recursive_future_predictions(sample_cleaned_df: pd.DataFrame, horizon: int):
    bundle = train_and_evaluate_models(
        cleaned_df=sample_cleaned_df,
        test_ratio=0.2,
        location_label="Test City",
        save_dir=None,
    )

    last_hist_date = pd.Timestamp(sample_cleaned_df["date"].max())
    for model_name in ("Linear Regression", "Random Forest Regressor", "Decision Tree Regressor"):
        result = predict_future_temperatures(
            cleaned_df=sample_cleaned_df,
            model_bundle=bundle,
            model_name=model_name,
            horizon_days=horizon,
        )
        pred_df = result["predictions"]
        assert len(pred_df) == horizon
        assert pred_df["date"].min() == last_hist_date + pd.Timedelta(days=1)
        assert pred_df["date"].is_monotonic_increasing
        assert (pred_df["predicted_temp_min"] <= pred_df["predicted_temp_mean"]).all()
        assert (pred_df["predicted_temp_mean"] <= pred_df["predicted_temp_max"]).all()
        assert "Experimental" in result["disclaimer"]


def test_evaluation_select_best_model():
    metrics = {
        "Linear Regression": {"MAE": 1.2, "MSE": 2.0, "RMSE": 1.414, "R2": 0.85},
        "Random Forest Regressor": {"MAE": 0.9, "MSE": 1.21, "RMSE": 1.1, "R2": 0.91},
        "Decision Tree Regressor": {"MAE": 1.5, "MSE": 3.0, "RMSE": 1.732, "R2": 0.78},
    }
    assert select_best_model(metrics) == "Random Forest Regressor"

    computed = compute_regression_metrics([10.0, 20.0, 30.0], [11.0, 19.0, 30.0])
    assert computed["MAE"] == pytest.approx(0.6667, abs=1e-3)


def test_weather_insights_generation(sample_cleaned_df: pd.DataFrame):
    insights = generate_weather_insights(sample_cleaned_df)
    assert len(insights["monthly_stats"]) == 12
    assert len(insights["seasonal_stats"]) == 4
    assert insights["highest_temp"] >= insights["lowest_temp"]
    assert len(insights["bullet_insights"]) >= 5
