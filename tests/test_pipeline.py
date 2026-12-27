"""Offline tests for Phase 12 serialized joblib pipelines and inference CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from powerpulse.cli import main as cli_main
from powerpulse.features.time_features import FEATURE_COLUMNS, TARGET_COL
from powerpulse.pipeline import PowerPulsePredictor, train_and_save_bundle


def _make_synthetic_datasets(tmp_path: Path) -> tuple[Path, Path, Path]:
    rng = np.random.default_rng(21)
    n_hours = 480
    h_idx = pd.date_range("2007-01-01", periods=n_hours, freq="h", name="timestamp")

    feat_data = {col: rng.normal(0.0, 1.0, size=n_hours) for col in FEATURE_COLUMNS}
    feat_data[TARGET_COL] = np.clip(
        1.2 + 0.5 * feat_data["lag_1h"] + 0.3 * feat_data["hour_cos"] + rng.normal(0, 0.2, n_hours),
        0.1,
        8.0,
    )
    feats_df = pd.DataFrame(feat_data, index=h_idx)

    hourly_df = pd.DataFrame(
        {
            "global_active_kwh": feat_data[TARGET_COL],
            "is_valid_hour": True,
            "sub_metering_1_wh": 60.0,
            "sub_metering_2_wh": 80.0,
            "sub_metering_3_wh": 300.0,
            "unmetered_wh": 560.0,
        },
        index=h_idx,
    )

    n_days = 400
    d_idx = pd.date_range("2007-01-01", periods=n_days, freq="D", name="timestamp")
    daily_df = pd.DataFrame(
        {
            "global_active_kwh": np.clip(
                24.0 + 6.0 * np.sin(np.arange(n_days) * 2 * np.pi / 365.0) + rng.normal(0, 2, n_days),
                5.0,
                60.0,
            )
        },
        index=d_idx,
    )

    h_path = tmp_path / "hourly.csv"
    f_path = tmp_path / "features.csv"
    d_path = tmp_path / "daily.csv"
    hourly_df.to_csv(h_path)
    feats_df.to_csv(f_path)
    daily_df.to_csv(d_path)
    return h_path, f_path, d_path


def test_train_save_reload_and_answer_all_questions(tmp_path: Path) -> None:
    h_path, f_path, d_path = _make_synthetic_datasets(tmp_path)
    models_dir = tmp_path / "models"

    meta = train_and_save_bundle(
        features_path=f_path,
        daily_path=d_path,
        models_dir=models_dir,
        manifest_out=None,
        n_splits=3,
    )
    for fname in meta["artifacts"]:
        assert (models_dir / fname).is_file()
    assert (models_dir / "bundle_metadata.json").is_file()

    predictor = PowerPulsePredictor(models_dir=models_dir)
    hourly_df = pd.read_csv(h_path, parse_dates=["timestamp"], index_col="timestamp")
    feats_df = pd.read_csv(f_path, parse_dates=["timestamp"], index_col="timestamp")
    daily_df = pd.read_csv(d_path, parse_dates=["timestamp"], index_col="timestamp")

    ans = predictor.answer_all_questions(hourly_df, feats_df, daily_df, shift_fraction=0.25)
    assert ans["q1_forecast"]["next_hour_kwh"] >= 0.0
    d_lo, d_hi = ans["q1_forecast"]["next_day"]["pi_80_kwh"]
    assert d_lo <= d_hi
    assert 0.0 <= ans["q3_high_usage_risk"]["probability"] <= 1.0
    assert sum(ans["q4_unmetered_last_7d"]["shares_pct"].values()) == pytest.approx(100.0, abs=0.1)
    assert ans["q5_tou_savings"]["energy_kwh"]["peak_share_pct"] >= 0.0

    # CLI smoke check
    rc = cli_main(
        [
            "ask",
            "--question",
            "forecast",
            "--models-dir",
            str(models_dir),
            "--hourly-path",
            str(h_path),
            "--features-path",
            str(f_path),
            "--daily-path",
            str(d_path),
        ]
    )
    assert rc == 0
