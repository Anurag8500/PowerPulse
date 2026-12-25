"""Offline unit tests for Phase 4 chronological splits and leak-free features."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from powerpulse.features.time_features import (
    FEATURE_COLUMNS,
    TARGET_COL,
    build_hourly_features,
    chronological_split,
    run_feature_pipeline,
    verify_no_leakage,
)


def _make_hourly(n_hours: int = 240) -> pd.DataFrame:
    idx = pd.date_range("2007-01-01 00:00:00", periods=n_hours, freq="h", name="timestamp")
    vals = np.arange(n_hours, dtype=np.float64) * 0.01 + 1.0
    return pd.DataFrame(
        {
            "global_active_kwh": vals,
            "voltage_v": 240.0 + np.sin(np.arange(n_hours) / 10.0),
            "global_reactive_power_kw": 0.1 + 0.01 * (np.arange(n_hours) % 5),
            "sub_metering_1_wh": 20.0 + (np.arange(n_hours) % 3),
            "sub_metering_2_wh": 10.0,
            "sub_metering_3_wh": 100.0,
            "unmetered_wh": 500.0,
        },
        index=idx,
    )


def test_exact_lags_rolling_and_cyclical_features() -> None:
    hourly = _make_hourly(220)
    feats = build_hourly_features(hourly, dropna=False)
    assert len(FEATURE_COLUMNS) == 23

    t = pd.Timestamp("2007-01-09 12:00:00")  # hour index 204
    assert feats.loc[t, "lag_1h"] == pytest.approx(hourly.loc[t - pd.Timedelta(hours=1), TARGET_COL])
    assert feats.loc[t, "lag_24h"] == pytest.approx(
        hourly.loc[t - pd.Timedelta(hours=24), TARGET_COL]
    )
    assert feats.loc[t, "lag_168h"] == pytest.approx(
        hourly.loc[t - pd.Timedelta(hours=168), TARGET_COL]
    )

    # Rolling mean 6h at t must equal exact mean of [t-6, ..., t-1]
    expected_roll6 = hourly.loc[t - pd.Timedelta(hours=6) : t - pd.Timedelta(hours=1), TARGET_COL].mean()
    assert feats.loc[t, "roll_mean_6h"] == pytest.approx(expected_roll6)

    # Cyclical unit-circle identity
    assert (feats["hour_sin"] ** 2 + feats["hour_cos"] ** 2).min() == pytest.approx(1.0)
    assert (feats["dow_sin"] ** 2 + feats["dow_cos"] ** 2).min() == pytest.approx(1.0)
    assert (feats["month_sin"] ** 2 + feats["month_cos"] ** 2).min() == pytest.approx(1.0)


def test_lags_align_by_clock_time_across_missing_hours() -> None:
    hourly = _make_hourly(200)
    dropped_ts = pd.Timestamp("2007-01-08 05:00:00")
    hourly_with_gap = hourly.drop(index=dropped_ts)

    feats = build_hourly_features(hourly_with_gap, dropna=False)
    # One hour after gap, lag_1h must be NaN (not t-2!)
    assert pd.isna(feats.loc[dropped_ts + pd.Timedelta(hours=1), "lag_1h"])
    # 24 hours after gap, lag_24h must be NaN
    assert pd.isna(feats.loc[dropped_ts + pd.Timedelta(hours=24), "lag_24h"])


def test_verify_no_leakage_passes() -> None:
    hourly = _make_hourly(240)
    assert verify_no_leakage(hourly) is True


def test_chronological_split_strict_ordering() -> None:
    hourly = _make_hourly(300)
    feats = build_hourly_features(hourly, dropna=True)
    train, val, test = chronological_split(feats, train_frac=0.70, val_frac=0.15)

    assert len(train) + len(val) + len(test) == len(feats)
    assert train.index.max() < val.index.min() < test.index.min()

    with pytest.raises(ValueError, match="Invalid split fractions"):
        chronological_split(feats, train_frac=0.7, val_frac=0.35)


def test_run_feature_pipeline_end_to_end(tmp_path: Path) -> None:
    hourly = _make_hourly(400)
    h_path = tmp_path / "hourly.csv"
    f_out = tmp_path / "features.csv"
    s_out = tmp_path / "summary.json"
    hourly.to_csv(h_path)

    feats, summary = run_feature_pipeline(
        hourly_path=h_path,
        features_out=f_out,
        summary_out=s_out,
    )
    assert f_out.is_file()
    assert s_out.is_file()
    loaded = json.loads(s_out.read_text(encoding="utf-8"))
    assert loaded["leakage_perturbation_check_passed"] is True
    assert loaded["feature_rows_after_dropna"] == len(feats)
