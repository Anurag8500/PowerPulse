"""Offline unit tests for regression metrics and Phase 5 baseline/SLR models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from powerpulse.features.time_features import chronological_split
from powerpulse.models.baselines import evaluate_baselines_and_slr, plot_baseline_comparison
from powerpulse.models.metrics import pct_improvement, regression_metrics


def test_regression_metrics_exact_values() -> None:
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.5, 2.0, 2.5, 4.0])
    m = regression_metrics(y_true, y_pred)
    assert m["mae"] == pytest.approx(0.25)
    assert m["mse"] == pytest.approx(0.125)
    assert m["rmse"] == pytest.approx(np.sqrt(0.125), abs=1e-4)
    assert m["r2"] == pytest.approx(0.9)
    assert pct_improvement(1.0, 0.8) == pytest.approx(20.0)


def test_slr_matches_closed_form_univariate_ols(tmp_path: Path) -> None:
    rng = np.random.default_rng(12)
    n = 300
    idx = pd.date_range("2007-01-01", periods=n, freq="h", name="timestamp")
    lag1 = rng.uniform(0.2, 4.0, size=n)
    lag24 = lag1 + rng.normal(0.0, 0.8, size=n)
    y = 0.25 + 0.72 * lag1 + rng.normal(0.0, 0.2, size=n)

    df = pd.DataFrame(
        {"lag_1h": lag1, "lag_24h": lag24, "global_active_kwh": y},
        index=idx,
    )
    train, val, test = chronological_split(df)
    payload, test_preds = evaluate_baselines_and_slr(train, val, test)

    # Closed-form univariate OLS on train: beta_1 = Cov(x,y) / Var(x)
    x_tr = train["lag_1h"].to_numpy()
    y_tr = train["global_active_kwh"].to_numpy()
    expected_slope = float(np.cov(x_tr, y_tr, ddof=0)[0, 1] / np.var(x_tr, ddof=0))
    expected_intercept = float(y_tr.mean() - expected_slope * x_tr.mean())

    assert payload["slr_params"]["slope"] == pytest.approx(expected_slope, abs=1e-5)
    assert payload["slr_params"]["intercept"] == pytest.approx(expected_intercept, abs=1e-5)
    assert (
        payload["models"]["simple_linear_regression"]["test"]["rmse"]
        < payload["models"]["naive_lag1h"]["test"]["rmse"]
    )
    assert payload["vs_naive_lag1h_test"]["slr_rmse_improvement_pct"] > 0

    plot_path = plot_baseline_comparison(payload, test.index, test_preds, tmp_path / "p5.png")
    assert plot_path.is_file()
    assert plot_path.stat().st_size > 5_000
