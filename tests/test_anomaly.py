"""Offline unit tests for Phase 9 residual-based anomaly/wastage detection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from powerpulse.features.time_features import FEATURE_COLUMNS, TARGET_COL, chronological_split
from powerpulse.models.anomaly import (
    MAD_SCALE_FACTOR,
    evaluate_anomaly_detection,
    fit_residual_thresholds,
    plot_residual_anomalies,
    score_residuals,
)


def test_fit_and_score_residuals_exact_math() -> None:
    r = np.array([-2.0, -1.0, 0.0, 0.0, 1.0, 2.0, -0.5, 0.5, 0.2, -0.2])
    params = fit_residual_thresholds(r, z_threshold=3.0, mad_threshold=3.5)

    assert params.median == pytest.approx(0.0)
    assert params.mean == pytest.approx(0.0)
    expected_mad = float(np.median(np.abs(r)))
    assert params.mad == pytest.approx(expected_mad)

    scored = score_residuals(np.array([5.0, -5.0, 0.0]), params)
    assert bool(scored.loc[0, "is_wastage_mad"]) is True
    assert bool(scored.loc[1, "is_wastage_mad"]) is False  # one-sided excess only
    assert bool(scored.loc[2, "is_wastage_mad"]) is False
    assert scored.loc[0, "mad_score"] == pytest.approx(MAD_SCALE_FACTOR * 5.0 / expected_mad)


def test_anomaly_thresholds_depend_only_on_train(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    n = 400
    idx = pd.date_range("2007-01-01", periods=n, freq="h", name="timestamp")
    data = {col: rng.normal(0.0, 1.0, size=n) for col in FEATURE_COLUMNS}
    data[TARGET_COL] = 1.0 + 0.6 * data["lag_1h"] + rng.normal(0.0, 0.2, size=n)
    df = pd.DataFrame(data, index=idx)
    train, val, test = chronological_split(df)

    # Inject huge spike in test set
    test_spiked = test.copy()
    test_spiked.iloc[10, test_spiked.columns.get_loc(TARGET_COL)] += 8.0

    p_clean, _, _, params_clean = evaluate_anomaly_detection(train, val, test)
    p_spike, scored_spike, _, params_spike = evaluate_anomaly_detection(train, val, test_spiked)

    # Train-only thresholds must be strictly invariant to test mutations
    assert params_clean == params_spike
    assert bool(scored_spike["test"].iloc[10]["is_wastage_mad"]) is True
    assert p_spike["splits"]["test"]["mad_flagged_count"] >= p_clean["splits"]["test"]["mad_flagged_count"]

    plot_path = plot_residual_anomalies(p_spike, scored_spike["test"], tmp_path / "p9.png")
    assert plot_path.is_file()
    assert plot_path.stat().st_size > 10_000
