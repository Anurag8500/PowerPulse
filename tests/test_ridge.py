"""Offline unit tests for Phase 7 Ridge Regression with TimeSeriesSplit CV."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from powerpulse.features.time_features import FEATURE_COLUMNS, TARGET_COL, chronological_split
from powerpulse.models.ridge import evaluate_ridge_vs_ols, plot_ridge_shrinkage


def test_ridge_shrinks_collinear_coefficients_and_beats_naive(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n = 450
    idx = pd.date_range("2007-01-01", periods=n, freq="h", name="timestamp")

    data = {col: rng.normal(0.0, 1.0, size=n) for col in FEATURE_COLUMNS}
    # Inject near-exact linear dependence mimicking the real energy-balance identity
    sub_sum = (
        data["sub1_wh_lag1"]
        + data["sub2_wh_lag1"]
        + data["sub3_wh_lag1"]
        + data["unmetered_wh_lag1"]
    )
    data["lag_1h"] = sub_sum + rng.normal(0.0, 1e-4, size=n)
    data[TARGET_COL] = 1.0 + 0.55 * data["lag_1h"] + 0.25 * data["hour_cos"] + rng.normal(0.0, 0.3, size=n)

    df = pd.DataFrame(data, index=idx)
    train, val, test = chronological_split(df)

    payload, _ = evaluate_ridge_vs_ols(train, val, test, n_splits=4)
    assert payload["best_alpha"] > 0
    assert payload["shrinkage_summary"]["ridge_l2_norm"] < payload["shrinkage_summary"]["ols_l2_norm"]
    assert payload["shrinkage_summary"]["l2_reduction_pct"] > 50.0
    assert payload["vs_naive_lag1h_test"]["ridge_rmse_improvement_pct"] > 0

    plot_path = plot_ridge_shrinkage(payload, tmp_path / "p7.png")
    assert plot_path.is_file()
    assert plot_path.stat().st_size > 10_000
