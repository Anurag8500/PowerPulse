"""Offline unit tests for Phase 8 daily and rolling 30-day monthly forecasters."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from powerpulse.models.daily_monthly import (
    DAILY_TARGET_COL,
    build_daily_features,
    empirical_interval_bounds,
    evaluate_daily_and_monthly,
    interval_metrics,
    plot_daily_monthly_intervals,
)


def test_build_daily_features_shifts_strictly() -> None:
    idx = pd.date_range("2007-01-01", periods=100, freq="D", name="timestamp")
    vals = np.arange(100, dtype=np.float64) + 10.0
    daily = pd.DataFrame({DAILY_TARGET_COL: vals}, index=idx)

    feats = build_daily_features(daily, dropna=False)
    t = pd.Timestamp("2007-02-10")  # day index 40
    assert feats.loc[t, "lag_1d"] == pytest.approx(daily.loc[t - pd.Timedelta(days=1), DAILY_TARGET_COL])
    assert feats.loc[t, "lag_7d"] == pytest.approx(daily.loc[t - pd.Timedelta(days=7), DAILY_TARGET_COL])
    assert (feats["dow_sin"] ** 2 + feats["dow_cos"] ** 2).min() == pytest.approx(1.0)
    assert (feats["month_sin"] ** 2 + feats["month_cos"] ** 2).min() == pytest.approx(1.0)


def test_empirical_interval_bounds_exact_coverage() -> None:
    rng = np.random.default_rng(1)
    resid = rng.normal(0.0, 2.0, size=2000)
    preds = np.full(2000, 25.0)
    lo, hi = empirical_interval_bounds(resid, preds, level=0.80)
    metrics = interval_metrics(preds + resid, lo, hi, target_level=0.80)
    assert 78.0 <= metrics["empirical_coverage_pct"] <= 82.0
    assert metrics["mean_width_kwh"] > 0


def test_evaluate_daily_and_monthly_synthetic(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n_days = 450
    idx = pd.date_range("2007-01-01", periods=n_days, freq="D", name="timestamp")
    seasonal = 25.0 + 8.0 * np.cos(2 * np.pi * (idx.dayofyear.to_numpy() - 15) / 365.25)
    vals = np.clip(seasonal + rng.normal(0.0, 2.5, size=n_days), 5.0, 80.0)
    daily = pd.DataFrame({DAILY_TARGET_COL: vals}, index=idx)

    payload, artifacts = evaluate_daily_and_monthly(daily, n_splits=4)
    assert payload["daily_model"]["ridge_test"]["rmse"] < payload["daily_model"]["naive_lag1d_test"]["rmse"]
    assert payload["monthly_30d_model"]["ridge_test"]["rmse"] < payload["monthly_30d_model"]["naive_last30d_test"]["rmse"]
    assert payload["daily_model"]["pi_95"]["mean_width_kwh"] > payload["daily_model"]["pi_80"]["mean_width_kwh"]

    plot_path = plot_daily_monthly_intervals(artifacts, tmp_path / "p8.png")
    assert plot_path.is_file()
    assert plot_path.stat().st_size > 10_000
