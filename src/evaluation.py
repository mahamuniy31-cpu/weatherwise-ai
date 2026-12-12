"""Regression model evaluation metrics and comparison utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Compute honest MAE, MSE, RMSE, and R² regression metrics."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)

    mae = float(mean_absolute_error(y_t, y_p))
    mse = float(mean_squared_error(y_t, y_p))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_t, y_p)) if len(y_t) >= 2 and np.var(y_t) > 0 else 0.0

    return {
        "MAE": round(mae, 4),
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
    }


def build_evaluation_table(metrics_by_model: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Create a sorted comparison DataFrame ranked by lowest RMSE."""
    rows = []
    for model_name, metrics in metrics_by_model.items():
        rows.append(
            {
                "Model": model_name,
                "MAE (°C)": metrics["MAE"],
                "MSE": metrics["MSE"],
                "RMSE (°C)": metrics["RMSE"],
                "R² Score": metrics["R2"],
            }
        )
    table = pd.DataFrame(rows)
    if not table.empty:
        table = table.sort_values("RMSE (°C)", ascending=True).reset_index(drop=True)
    return table


def select_best_model(metrics_by_model: dict[str, dict[str, float]]) -> str:
    """Select the model with the lowest RMSE (tie-broken by highest R²)."""
    if not metrics_by_model:
        raise ValueError("No model evaluation metrics provided.")
    best_name = min(
        metrics_by_model.keys(),
        key=lambda name: (metrics_by_model[name]["RMSE"], -metrics_by_model[name]["R2"]),
    )
    return best_name


def compute_residuals(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> np.ndarray:
    """Return residuals (actual - predicted)."""
    return np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
