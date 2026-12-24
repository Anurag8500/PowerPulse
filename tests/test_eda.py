"""Offline unit tests for Phase 3 EDA statistics, VIF calculation, and plots."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from powerpulse.eda import (
    compute_eda_summary,
    compute_vif,
    generate_eda_plots,
    run_eda_pipeline,
)


def _make_synthetic_hourly_daily(n_days: int = 35) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(7)
    idx = pd.date_range("2007-01-01 00:00:00", periods=n_days * 24, freq="h", name="timestamp")
    hours = idx.hour.to_numpy()
    base = 0.8 + 0.5 * np.sin((hours - 7) * 2 * np.pi / 24.0) + rng.normal(0, 0.1, len(idx))
    active_kwh = np.clip(base, 0.2, 5.0)
    voltage = 240.0 + rng.normal(0, 2.5, len(idx))
    reactive = 0.1 + 0.05 * active_kwh + rng.normal(0, 0.02, len(idx))
    intensity = (active_kwh * 1000.0) / voltage + rng.normal(0, 0.05, len(idx))
    sub1 = rng.exponential(40.0, len(idx))
    sub2 = rng.exponential(35.0, len(idx))
    sub3 = rng.uniform(0.0, 200.0, len(idx))
    unmetered = np.clip(active_kwh * 1000.0 - (sub1 + sub2 + sub3), 0.0, None)

    hourly = pd.DataFrame(
        {
            "valid_minutes": 60,
            "missing_minutes": 0,
            "coverage_ratio": 1.0,
            "is_valid_hour": True,
            "sub_exceeds_total_mins": 0,
            "global_active_power_kw": active_kwh,
            "global_reactive_power_kw": np.clip(reactive, 0.0, None),
            "voltage_v": voltage,
            "global_intensity_a": np.clip(intensity, 0.1, None),
            "global_active_kwh": active_kwh,
            "sub_metering_1_wh": sub1,
            "sub_metering_2_wh": sub2,
            "sub_metering_3_wh": sub3,
            "unmetered_wh": unmetered,
            "sub_total_wh": sub1 + sub2 + sub3,
        },
        index=idx,
    )
    daily = pd.DataFrame(
        {
            "valid_hours": 24,
            "missing_hours": 0,
            "coverage_ratio": 1.0,
            "is_valid_day": True,
            "global_active_kwh": hourly["global_active_kwh"].resample("D").sum(),
        }
    )
    daily.index.name = "timestamp"
    return hourly, daily


def test_compute_vif_orthogonal_and_collinear() -> None:
    # Orthogonal vectors -> exact VIF == 1.0
    x1 = np.array([1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0])
    x2 = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    x3 = np.array([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0])
    df_orth = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3})
    vif_orth = compute_vif(df_orth, ["x1", "x2", "x3"])
    assert np.allclose(vif_orth["vif"].to_numpy(), 1.0, atol=1e-6)

    # Exact linear dependence -> VIF == inf
    df_col = pd.DataFrame({"a": x1, "b": x2, "c": 2.0 * x1 - 3.0 * x2})
    vif_col = compute_vif(df_col, ["a", "b", "c"])
    assert all(math.isinf(v) for v in vif_col["vif"])


def test_compute_eda_summary_and_plots(tmp_path: Path) -> None:
    hourly, daily = _make_synthetic_hourly_daily(n_days=35)
    summary = compute_eda_summary(hourly, daily)

    assert len(summary["diurnal_profile"]) == 24
    assert len(summary["weekday_profile"]) == 7
    assert sum(summary["sub_metering_shares"].values()) == pytest.approx(1.0, abs=1e-3)
    assert len(summary["peak_hours_top3"]) == 3
    assert len(summary["off_peak_hours_bottom3"]) == 3
    assert len(summary["vif_all_predictors"]) == 7
    assert len(summary["vif_without_intensity"]) == 6

    plots = generate_eda_plots(hourly, daily, summary, figures_dir=tmp_path)
    assert len(plots) == 4
    for p in plots:
        assert p.is_file()
        assert p.stat().st_size > 5_000


def test_run_eda_pipeline_end_to_end(tmp_path: Path) -> None:
    hourly, daily = _make_synthetic_hourly_daily(n_days=35)
    h_path = tmp_path / "hourly.csv"
    d_path = tmp_path / "daily.csv"
    fig_dir = tmp_path / "figs"
    sum_path = tmp_path / "eda_summary.json"
    hourly.to_csv(h_path)
    daily.to_csv(d_path)

    summary, plots = run_eda_pipeline(
        hourly_path=h_path,
        daily_path=d_path,
        figures_dir=fig_dir,
        summary_out=sum_path,
    )
    assert len(plots) == 4
    loaded = json.loads(sum_path.read_text(encoding="utf-8"))
    assert loaded["hourly_summary"]["count"] == summary["hourly_summary"]["count"]
