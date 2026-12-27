"""Offline unit tests for Phase 10 non-circular Logistic Regression risk classifier."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from powerpulse.features.time_features import FEATURE_COLUMNS, TARGET_COL, chronological_split
from powerpulse.models.risk_classifier import (
    classification_metrics,
    evaluate_risk_classifier,
    plot_roc_and_pr,
)


def test_classification_metrics_exact_values() -> None:
    y_true = np.array([0, 0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.6, 0.4, 0.9])
    m = classification_metrics(y_true, y_prob, threshold=0.5)
    assert m["confusion_matrix"] == {"tn": 2, "fp": 1, "fn": 1, "tp": 1}
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["f1"] == pytest.approx(0.5)
    assert m["accuracy"] == pytest.approx(0.6)
    assert 0.5 < m["roc_auc"] <= 1.0


def test_risk_classifier_non_circular_and_train_threshold_invariant(tmp_path: Path) -> None:
    rng = np.random.default_rng(19)
    n = 600
    idx = pd.date_range("2007-01-01", periods=n, freq="h", name="timestamp")
    data = {col: rng.normal(0.0, 1.0, size=n) for col in FEATURE_COLUMNS}
    data[TARGET_COL] = np.clip(
        1.0 + 0.8 * data["lag_1h"] + 0.5 * data["hour_cos"] + rng.normal(0.0, 0.25, size=n),
        0.1,
        10.0,
    )
    df = pd.DataFrame(data, index=idx)
    train, val, test = chronological_split(df)

    test_mut = test.copy()
    test_mut[TARGET_COL] = test_mut[TARGET_COL] + 5.0

    p1, art1, _, thr1 = evaluate_risk_classifier(train, val, test, n_splits=4)
    p2, _, _, thr2 = evaluate_risk_classifier(train, val, test_mut, n_splits=4)

    # High-usage threshold must depend only on training data
    assert thr1 == pytest.approx(thr2)
    assert p1["logreg_balanced"]["test_default_05"]["roc_auc"] > 0.85
    assert (
        p1["logreg_balanced"]["test_default_05"]["pr_auc"]
        > p1["baselines_test"]["majority_always_zero"]["pr_auc"]
    )
    assert p2["positive_rate_pct"]["train"] == p1["positive_rate_pct"]["train"]

    plot_path = plot_roc_and_pr(p1, art1, tmp_path / "p10.png")
    assert plot_path.is_file()
    assert plot_path.stat().st_size > 10_000
