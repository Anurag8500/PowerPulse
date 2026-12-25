"""Reusable regression evaluation metrics for PowerPulse forecasting models."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute exact MAE, MSE, RMSE, R^2, MAPE (%), and sMAPE (%)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape or len(yt) == 0:
        raise ValueError("y_true and y_pred must have the same non-empty shape.")

    mae = float(mean_absolute_error(yt, yp))
    mse = float(mean_squared_error(yt, yp))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(yt, yp))

    nonzero = np.abs(yt) > 1e-9
    mape_pct = (
        float(np.mean(np.abs((yt[nonzero] - yp[nonzero]) / yt[nonzero])) * 100.0)
        if np.any(nonzero)
        else 0.0
    )

    denom = np.abs(yt) + np.abs(yp)
    safe = denom > 1e-9
    smape_pct = (
        float(np.mean(2.0 * np.abs(yp[safe] - yt[safe]) / denom[safe]) * 100.0)
        if np.any(safe)
        else 0.0
    )

    return {
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "mape_pct": round(mape_pct, 2),
        "smape_pct": round(smape_pct, 2),
    }


def pct_improvement(baseline: float, candidate: float) -> float:
    """Percentage reduction from baseline error to candidate error (positive = better)."""
    if baseline == 0:
        return 0.0
    return round((baseline - candidate) / baseline * 100.0, 2)
