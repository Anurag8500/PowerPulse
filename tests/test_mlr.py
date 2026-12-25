"""Offline unit tests for Phase 6 MLR and OLS residual assumption audit."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from powerpulse.features.time_features import FEATURE_COLUMNS, TARGET_COL, chronological_split
from powerpulse.models.mlr import (
    breusch_pagan_test,
    durbin_watson_stat,
    evaluate_mlr,
    plot_mlr_diagnostics,
)


def test_durbin_watson_and_breusch_pagan_behavior() -> None:
    rng = np.random.default_rng(0)
    wn = rng.normal(0.0, 1.0, size=1000)
    assert 1.8 < durbin_watson_stat(wn) < 2.2

    # Strongly positively autocorrelated AR(1) residuals -> DW << 2
    ar = np.zeros(1000)
    for i in range(1, 1000):
        ar[i] = 0.85 * ar[i - 1] + rng.normal(0.0, 0.3)
    assert durbin_watson_stat(ar) < 0.6

    # Heteroscedastic residuals: variance grows strongly with X
    X = rng.uniform(1.0, 10.0, size=(800, 1))
    hetero = rng.normal(0.0, 1.0, size=800) * (X[:, 0] ** 2)
    bp_het = breusch_pagan_test(X, hetero)
    assert bp_het["p_value"] < 0.001

    homo = rng.normal(0.0, 1.0, size=800)
    bp_hom = breusch_pagan_test(X, homo)
    assert bp_hom["p_value"] > 0.05


def test_evaluate_mlr_and_plot(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n = 400
    idx = pd.date_range("2007-01-01", periods=n, freq="h", name="timestamp")
    data: dict[str, np.ndarray] = {}
    for col in FEATURE_COLUMNS:
        data[col] = rng.normal(0.0, 1.0, size=n)
    # Build target strongly driven by lag_1h, hour_sin, and roll_mean_24h
    data[TARGET_COL] = (
        1.5
        + 0.7 * data["lag_1h"]
        + 0.4 * data["hour_sin"]
        + 0.3 * data["roll_mean_24h"]
        + rng.normal(0.0, 0.15, size=n)
    )
    df = pd.DataFrame(data, index=idx)
    train, val, test = chronological_split(df)

    payload, artifacts, _ = evaluate_mlr(train, val, test)
    assert payload["residual_audit_train"]["mean"] == pytest.approx(0.0, abs=1e-5)
    assert payload["metrics"]["test"]["r2"] > 0.85
    assert payload["vs_naive_lag1h_test"]["rmse_improvement_pct"] > 0

    plot_path = plot_mlr_diagnostics(payload, artifacts, tmp_path / "p6.png")
    assert plot_path.is_file()
    assert plot_path.stat().st_size > 10_000
