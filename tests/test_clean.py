"""Offline unit tests for Phase 2 cleaning, validation, and resampling."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from powerpulse import config
from powerpulse.data.clean import (
    clean_minute_data,
    resample_to_daily,
    resample_to_hourly,
    run_cleaning_pipeline,
    validate_resampled,
)
from powerpulse.data.ingest import load_raw_dataframe


def test_clean_and_resample_synthetic_fixture() -> None:
    raw = load_raw_dataframe(config.SYNTHETIC_FIXTURE_PATH)
    minute_df, stats = clean_minute_data(raw)

    assert stats["minute_rows"] == 180
    assert stats["duplicate_rows_dropped"] == 0
    assert stats["timestamp_gaps_inserted"] == 0
    # 3 full-missing + 1 partial Sub_metering_2 missing = 4 invalid for energy balance
    assert stats["valid_minute_rows"] == 176
    assert stats["missing_minute_rows"] == 4
    assert stats["sub_metering_exceeds_total_clipped"] == 0

    hourly = resample_to_hourly(minute_df, min_valid_minutes=45)
    assert len(hourly) == 3
    assert hourly["is_valid_hour"].all()
    assert list(hourly["valid_minutes"]) == [58, 60, 58]

    # Hour with 60/60 valid minutes must match exact sum of active_kwh
    second_hour = minute_df.loc["2006-12-17 00:00:00":"2006-12-17 00:59:00"]
    assert hourly.loc["2006-12-17 00:00:00", "global_active_kwh"] == pytest.approx(
        second_hour["active_kwh"].sum()
    )
    assert hourly.loc["2006-12-17 00:00:00", "unmetered_wh"] == pytest.approx(
        second_hour["unmetered_wh"].sum()
    )

    daily = resample_to_daily(hourly, min_valid_hours=2)
    assert len(daily) == 2
    assert list(daily["valid_hours"]) == [1, 2]
    assert list(daily["is_valid_day"]) == [False, True]
    assert pd.isna(daily.loc["2006-12-16", "global_active_kwh"])

    validation = validate_resampled(hourly, daily)
    assert validation["valid_hourly_rows"] == 3
    assert validation["valid_daily_rows"] == 1
    assert validation["hourly_max_balance_diff_wh"] == pytest.approx(0.0, abs=1e-4)


def test_clean_clips_negative_unmetered_and_masks_low_coverage_hour() -> None:
    timestamps = pd.date_range("2007-01-01 00:00:00", periods=120, freq="1min")
    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "Global_active_power": [0.6] * 60 + [1.2] * 30 + [float("nan")] * 30,
            "Global_reactive_power": 0.1,
            "Voltage": 240.0,
            "Global_intensity": 2.5,
            "Sub_metering_1": [12.0] * 60 + [0.0] * 60,  # exceeds 10 Wh/min in hour 0
            "Sub_metering_2": 0.0,
            "Sub_metering_3": 0.0,
        }
    )
    minute_df, stats = clean_minute_data(df)
    assert stats["sub_metering_exceeds_total_clipped"] == 60
    assert stats["min_raw_unmetered_wh_per_min"] == pytest.approx(-2.0)
    assert (
        minute_df.loc["2007-01-01 00:00:00":"2007-01-01 00:59:00", "unmetered_wh"] == 0.0
    ).all()
    assert (
        minute_df.loc["2007-01-01 01:00:00":"2007-01-01 01:29:00", "unmetered_wh"] == 20.0
    ).all()

    hourly = resample_to_hourly(minute_df, min_valid_minutes=45)
    assert bool(hourly.loc["2007-01-01 00:00:00", "is_valid_hour"]) is True
    assert bool(hourly.loc["2007-01-01 01:00:00", "is_valid_hour"]) is False
    assert pd.isna(hourly.loc["2007-01-01 01:00:00", "global_active_kwh"])

    # Because 60 minutes were clipped by +2 Wh/min (+120 Wh/h), balance diff is 120 Wh
    daily = resample_to_daily(hourly, min_valid_hours=1)
    validation = validate_resampled(hourly, daily)
    assert validation["hourly_max_balance_diff_wh"] == pytest.approx(120.0, abs=1e-4)


def test_clean_deduplicates_and_inserts_missing_minutes() -> None:
    df = pd.DataFrame(
        [
            {
                "timestamp": "2007-01-01 00:00:00",
                "Global_active_power": 1.0,
                "Global_reactive_power": 0.1,
                "Voltage": 240.0,
                "Global_intensity": 4.2,
                "Sub_metering_1": 0.0,
                "Sub_metering_2": 0.0,
                "Sub_metering_3": 0.0,
            },
            {
                "timestamp": "2007-01-01 00:00:00",  # duplicate
                "Global_active_power": 9.9,
                "Global_reactive_power": 0.1,
                "Voltage": 240.0,
                "Global_intensity": 4.2,
                "Sub_metering_1": 0.0,
                "Sub_metering_2": 0.0,
                "Sub_metering_3": 0.0,
            },
            {
                "timestamp": "2007-01-01 00:03:00",  # 2-min gap inserted
                "Global_active_power": 1.0,
                "Global_reactive_power": 0.1,
                "Voltage": 240.0,
                "Global_intensity": 4.2,
                "Sub_metering_1": 0.0,
                "Sub_metering_2": 0.0,
                "Sub_metering_3": 0.0,
            },
        ]
    )
    minute_df, stats = clean_minute_data(df)
    assert stats["duplicate_rows_dropped"] == 1
    assert stats["timestamp_gaps_inserted"] == 2
    assert stats["minute_rows"] == 4
    assert minute_df.loc["2007-01-01 00:00:00", "Global_active_power"] == pytest.approx(1.0)
    assert pd.isna(minute_df.loc["2007-01-01 00:01:00", "Global_active_power"])


def test_run_cleaning_pipeline_writes_outputs(tmp_path: Path) -> None:
    hourly_out = tmp_path / "hourly.csv"
    daily_out = tmp_path / "daily.csv"
    summary_out = tmp_path / "summary.json"

    hourly, daily, summary = run_cleaning_pipeline(
        raw_path=config.SYNTHETIC_FIXTURE_PATH,
        hourly_out=hourly_out,
        daily_out=daily_out,
        summary_out=summary_out,
        min_valid_minutes=45,
        min_valid_hours=2,
    )
    assert hourly_out.is_file()
    assert daily_out.is_file()
    assert summary_out.is_file()
    assert len(hourly) == 3
    assert len(daily) == 2
    loaded = json.loads(summary_out.read_text(encoding="utf-8"))
    assert loaded["validation"]["valid_hourly_rows"] == summary["validation"]["valid_hourly_rows"]


def test_resample_invalid_thresholds_raise() -> None:
    raw = load_raw_dataframe(config.SYNTHETIC_FIXTURE_PATH)
    minute_df, _ = clean_minute_data(raw)
    with pytest.raises(ValueError, match="min_valid_minutes"):
        resample_to_hourly(minute_df, min_valid_minutes=0)
    hourly = resample_to_hourly(minute_df)
    with pytest.raises(ValueError, match="min_valid_hours"):
        resample_to_daily(hourly, min_valid_hours=25)
