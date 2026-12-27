"""Phase 15: Offline end-to-end integration test spanning Phases 1 through 14."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.routing import APIRoute

from powerpulse import config
from powerpulse.api.app import create_app
from powerpulse.data.clean import run_cleaning_pipeline
from powerpulse.data.ingest import audit_raw_dataframe, load_raw_dataframe
from powerpulse.features.time_features import (
    build_hourly_features,
    chronological_split,
    verify_no_leakage,
)
from powerpulse.models.anomaly import evaluate_anomaly_detection
from powerpulse.models.baselines import evaluate_baselines_and_slr
from powerpulse.models.daily_monthly import evaluate_daily_and_monthly
from powerpulse.models.mlr import evaluate_mlr
from powerpulse.models.ridge import evaluate_ridge_vs_ols
from powerpulse.models.risk_classifier import evaluate_risk_classifier
from powerpulse.pipeline import train_and_save_bundle
from powerpulse.simulation.tou_simulator import TariffConfig, simulate_tou_savings


def test_raw_fixture_through_cleaning_end_to_end(tmp_path: Path) -> None:
    raw = load_raw_dataframe(config.SYNTHETIC_FIXTURE_PATH)
    audit = audit_raw_dataframe(raw, source_path=config.SYNTHETIC_FIXTURE_PATH)
    assert audit["row_count"] == 180
    assert audit["missing_timestamps_count"] == 0

    hourly, daily, summary = run_cleaning_pipeline(
        raw_path=config.SYNTHETIC_FIXTURE_PATH,
        hourly_out=tmp_path / "hourly.csv",
        daily_out=tmp_path / "daily.csv",
        summary_out=tmp_path / "cleaning_summary.json",
        min_valid_minutes=45,
        min_valid_hours=2,
    )
    assert len(hourly) == 3
    assert len(daily) == 2
    assert summary["validation"]["hourly_max_balance_diff_wh"] == pytest.approx(0.0, abs=1e-4)


def test_full_ml_serving_pipeline_end_to_end(tmp_path: Path) -> None:
    rng = np.random.default_rng(15)
    n_hours = 720  # 30 full days of hourly data
    h_idx = pd.date_range("2007-01-01", periods=n_hours, freq="h", name="timestamp")
    hours = h_idx.hour.to_numpy(dtype=np.float64)
    base = 1.0 + 0.5 * np.sin((hours - 7.0) * 2.0 * np.pi / 24.0) + rng.normal(0.0, 0.12, n_hours)
    kwh = np.clip(base, 0.2, 6.0)
    sub1 = rng.exponential(35.0, n_hours)
    sub2 = rng.exponential(30.0, n_hours)
    sub3 = rng.uniform(50.0, 180.0, n_hours)
    unm = np.clip(kwh * 1000.0 - (sub1 + sub2 + sub3), 0.0, None)

    hourly_df = pd.DataFrame(
        {
            "valid_minutes": 60,
            "missing_minutes": 0,
            "coverage_ratio": 1.0,
            "is_valid_hour": True,
            "sub_exceeds_total_mins": 0,
            "global_active_power_kw": kwh,
            "global_reactive_power_kw": 0.12,
            "voltage_v": 240.0 + rng.normal(0.0, 1.5, n_hours),
            "global_intensity_a": kwh * 1000.0 / 240.0,
            "global_active_kwh": kwh,
            "sub_metering_1_wh": sub1,
            "sub_metering_2_wh": sub2,
            "sub_metering_3_wh": sub3,
            "unmetered_wh": unm,
            "sub_total_wh": sub1 + sub2 + sub3,
        },
        index=h_idx,
    )

    assert verify_no_leakage(hourly_df) is True
    feats_df = build_hourly_features(hourly_df, dropna=True)
    train, val, test = chronological_split(feats_df, train_frac=0.70, val_frac=0.15)

    p5, _ = evaluate_baselines_and_slr(train, val, test)
    p6, _, _ = evaluate_mlr(train, val, test)
    p7, _ = evaluate_ridge_vs_ols(train, val, test, n_splits=3)
    p9, _, _, _ = evaluate_anomaly_detection(train, val, test)
    p10, _, _, _ = evaluate_risk_classifier(train, val, test, n_splits=3)

    assert p5["models"]["simple_linear_regression"]["test"]["rmse"] > 0
    assert p6["metrics"]["test"]["rmse"] > 0
    assert p7["shrinkage_summary"]["ridge_l2_norm"] <= p7["shrinkage_summary"]["ols_l2_norm"]
    assert p9["thresholds_fit_on_train_only"]["mad_cutoff_kwh"] > 0
    assert 0.0 <= p10["logreg_balanced"]["test_default_05"]["roc_auc"] <= 1.0

    # Multi-year daily series for Phase 8 daily & 30-day rolling monthly models
    n_days = 420
    d_idx = pd.date_range("2007-01-01", periods=n_days, freq="D", name="timestamp")
    daily_df = pd.DataFrame(
        {
            "global_active_kwh": np.clip(
                25.0 + 7.0 * np.cos(2.0 * np.pi * (d_idx.dayofyear.to_numpy() - 15) / 365.25)
                + rng.normal(0.0, 2.0, n_days),
                5.0,
                70.0,
            )
        },
        index=d_idx,
    )
    p8, _ = evaluate_daily_and_monthly(daily_df, n_splits=3)
    assert p8["daily_model"]["ridge_test"]["rmse"] > 0
    assert p8["monthly_30d_model"]["ridge_test"]["rmse"] > 0

    tou = simulate_tou_savings(hourly_df, TariffConfig(), shift_fraction=0.30)
    assert tou["energy_kwh"]["peak_after"] + tou["energy_kwh"]["mid_peak"] + tou["energy_kwh"][
        "off_peak_after"
    ] == pytest.approx(tou["energy_kwh"]["total"], abs=0.05)

    # Persist bundle and verify FastAPI /summary + dashboard /
    h_path = tmp_path / "hourly.csv"
    f_path = tmp_path / "features.csv"
    d_path = tmp_path / "daily.csv"
    models_dir = tmp_path / "models"
    hourly_df.to_csv(h_path)
    feats_df.to_csv(f_path)
    daily_df.to_csv(d_path)
    train_and_save_bundle(f_path, d_path, models_dir=models_dir, manifest_out=None, n_splits=3)

    app = create_app(models_dir=models_dir, hourly_path=h_path, features_path=f_path, daily_path=d_path)
    routes = {
        (m.upper(), r.path): r.endpoint
        for r in app.routes
        if isinstance(r, APIRoute)
        for m in r.methods
    }
    summary = routes[("GET", "/api/v1/summary")](shift_fraction=0.30)
    assert summary["q1_forecast"]["next_hour_kwh"] >= 0.0
    assert 0.0 <= summary["q3_high_usage_risk"]["probability"] <= 1.0
    assert routes[("GET", "/")]().media_type == "text/html"
