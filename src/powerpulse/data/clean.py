"""Clean, validate, and resample raw 1-min UCI power data to hourly and daily series."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from powerpulse.config import (
    KW_TO_WH_PER_MINUTE,
    MINUTES_PER_HOUR,
    NUMERIC_COLUMNS,
    PROCESSED_DATA_DIR,
    RAW_DATA_PATH,
    REPORTS_DIR,
    SUB_METERING_COLUMNS,
    WATTS_PER_KILOWATT,
)
from powerpulse.data.ingest import load_raw_dataframe

DEFAULT_HOURLY_PATH = PROCESSED_DATA_DIR / "hourly_power.csv"
DEFAULT_DAILY_PATH = PROCESSED_DATA_DIR / "daily_power.csv"
DEFAULT_CLEANING_SUMMARY_PATH = REPORTS_DIR / "cleaning_summary.json"

DEFAULT_MIN_VALID_MINUTES_PER_HOUR = 45  # 75% of 60 minutes
DEFAULT_MIN_VALID_HOURS_PER_DAY = 18  # 75% of 24 hours
HOURS_PER_DAY = 24


def clean_minute_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Standardize 1-minute readings and compute physical energy balance columns.

    No cross-time imputation is performed here so future values never leak into
    past missing timestamps. Invalid/outage rows remain NaN and are tracked by
    coverage ratios during resampling.
    """
    df = raw_df.copy()
    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"])
    else:
        ts = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")

    df = df.assign(timestamp=ts).sort_values("timestamp")
    duplicate_rows_dropped = int(df["timestamp"].duplicated(keep="first").sum())
    if duplicate_rows_dropped > 0:
        df = df.drop_duplicates(subset=["timestamp"], keep="first")

    df = df.set_index("timestamp")
    keep_cols = list(NUMERIC_COLUMNS)
    df = df[keep_cols].apply(pd.to_numeric, errors="coerce")

    # Ensure strictly regular 1-minute index so coverage counts are exact
    if len(df) > 0:
        full_idx = pd.date_range(df.index.min(), df.index.max(), freq="1min", name="timestamp")
        gaps_inserted = int(len(full_idx) - len(df))
        if gaps_inserted > 0:
            df = df.reindex(full_idx)
    else:
        gaps_inserted = 0

    df["is_valid"] = df["Global_active_power"].notna() & df[list(SUB_METERING_COLUMNS)].notna().all(
        axis=1
    )

    # Energy balance in Wh/min on valid rows
    total_wh_per_min = df["Global_active_power"] * KW_TO_WH_PER_MINUTE
    sub_total_wh_per_min = df[list(SUB_METERING_COLUMNS)].sum(axis=1, min_count=3)
    raw_unmetered_wh_per_min = total_wh_per_min - sub_total_wh_per_min

    sub_exceeds_mask = raw_unmetered_wh_per_min < -1e-6
    clipped_rows = int(sub_exceeds_mask.sum())
    min_raw_unmetered = (
        round(float(raw_unmetered_wh_per_min.min()), 4)
        if raw_unmetered_wh_per_min.notna().any()
        else None
    )

    df["active_kwh"] = df["Global_active_power"] / MINUTES_PER_HOUR
    df["total_wh"] = total_wh_per_min
    df["sub_total_wh"] = sub_total_wh_per_min
    df["unmetered_wh"] = raw_unmetered_wh_per_min.clip(lower=0.0)
    df["sub_exceeds_total"] = sub_exceeds_mask.fillna(False).astype(bool)

    stats = {
        "minute_rows": int(len(df)),
        "duplicate_rows_dropped": duplicate_rows_dropped,
        "timestamp_gaps_inserted": gaps_inserted,
        "valid_minute_rows": int(df["is_valid"].sum()),
        "missing_minute_rows": int((~df["is_valid"]).sum()),
        "sub_metering_exceeds_total_clipped": clipped_rows,
        "min_raw_unmetered_wh_per_min": min_raw_unmetered,
    }
    return df, stats


def resample_to_hourly(
    minute_df: pd.DataFrame,
    min_valid_minutes: int = DEFAULT_MIN_VALID_MINUTES_PER_HOUR,
) -> pd.DataFrame:
    """Resample cleaned 1-minute data to hourly energy/power series with coverage gating.

    Using mean power/energy-per-minute scaled to 60 minutes avoids undercounting
    hours that have minor missing intervals (e.g., 55/60 valid minutes). Hours
    with fewer than `min_valid_minutes` valid readings are masked to NaN.
    """
    if not 1 <= min_valid_minutes <= MINUTES_PER_HOUR:
        raise ValueError(f"min_valid_minutes must be in [1, 60], got {min_valid_minutes}")

    grouped = minute_df.resample("h")
    valid_minutes = grouped["is_valid"].sum().astype(int)
    coverage_ratio = (valid_minutes / MINUTES_PER_HOUR).clip(0.0, 1.0)
    is_valid_hour = valid_minutes >= min_valid_minutes

    # Filter to rows where main power and all three sub-meters are present so
    # every energy-balance column shares the exact same valid-minute denominator.
    valid_grouped = minute_df[minute_df["is_valid"]].resample("h")

    hourly = pd.DataFrame(index=valid_minutes.index)
    hourly.index.name = "timestamp"
    hourly["valid_minutes"] = valid_minutes
    hourly["missing_minutes"] = (MINUTES_PER_HOUR - valid_minutes).clip(lower=0)
    hourly["coverage_ratio"] = coverage_ratio
    hourly["is_valid_hour"] = is_valid_hour
    hourly["sub_exceeds_total_mins"] = grouped["sub_exceeds_total"].sum().astype(int)

    # Hourly mean kW == hourly kWh over a 1-hour interval
    hourly["global_active_power_kw"] = valid_grouped["Global_active_power"].mean().reindex(hourly.index)
    hourly["global_reactive_power_kw"] = valid_grouped["Global_reactive_power"].mean().reindex(hourly.index)
    hourly["voltage_v"] = valid_grouped["Voltage"].mean().reindex(hourly.index)
    hourly["global_intensity_a"] = valid_grouped["Global_intensity"].mean().reindex(hourly.index)
    hourly["global_active_kwh"] = hourly["global_active_power_kw"] * 1.0

    # Energy per hour (Wh) = mean(Wh/min) * 60 min/h
    hourly["sub_metering_1_wh"] = (
        valid_grouped["Sub_metering_1"].mean().reindex(hourly.index) * MINUTES_PER_HOUR
    )
    hourly["sub_metering_2_wh"] = (
        valid_grouped["Sub_metering_2"].mean().reindex(hourly.index) * MINUTES_PER_HOUR
    )
    hourly["sub_metering_3_wh"] = (
        valid_grouped["Sub_metering_3"].mean().reindex(hourly.index) * MINUTES_PER_HOUR
    )
    hourly["unmetered_wh"] = (
        valid_grouped["unmetered_wh"].mean().reindex(hourly.index) * MINUTES_PER_HOUR
    )
    hourly["sub_total_wh"] = (
        hourly["sub_metering_1_wh"]
        + hourly["sub_metering_2_wh"]
        + hourly["sub_metering_3_wh"]
    )
    hourly["unmetered_share"] = (
        hourly["unmetered_wh"] / (hourly["global_active_kwh"] * WATTS_PER_KILOWATT)
    ).where(hourly["global_active_kwh"] > 0)

    # Mask insufficient-coverage hours to NaN so models never see truncated sums
    value_cols = [
        "global_active_power_kw",
        "global_reactive_power_kw",
        "voltage_v",
        "global_intensity_a",
        "global_active_kwh",
        "sub_metering_1_wh",
        "sub_metering_2_wh",
        "sub_metering_3_wh",
        "sub_total_wh",
        "unmetered_wh",
        "unmetered_share",
    ]
    hourly.loc[~hourly["is_valid_hour"], value_cols] = np.nan
    return hourly


def resample_to_daily(
    hourly_df: pd.DataFrame,
    min_valid_hours: int = DEFAULT_MIN_VALID_HOURS_PER_DAY,
) -> pd.DataFrame:
    """Aggregate validated hourly energy/power series to daily totals with coverage gating."""
    if not 1 <= min_valid_hours <= HOURS_PER_DAY:
        raise ValueError(f"min_valid_hours must be in [1, 24], got {min_valid_hours}")

    grouped = hourly_df.resample("D")
    valid_hours = grouped["is_valid_hour"].sum().astype(int)
    coverage_ratio = (valid_hours / HOURS_PER_DAY).clip(0.0, 1.0)
    is_valid_day = valid_hours >= min_valid_hours

    daily = pd.DataFrame(index=valid_hours.index)
    daily.index.name = "timestamp"
    daily["valid_hours"] = valid_hours
    daily["missing_hours"] = (HOURS_PER_DAY - valid_hours).clip(lower=0)
    daily["coverage_ratio"] = coverage_ratio
    daily["is_valid_day"] = is_valid_day

    # Daily total kWh = mean(hourly kWh) * 24h (identical to sum when 24/24 valid)
    daily["global_active_kwh"] = grouped["global_active_kwh"].mean() * HOURS_PER_DAY
    daily["mean_active_power_kw"] = grouped["global_active_power_kw"].mean()
    daily["peak_hour_kwh"] = grouped["global_active_kwh"].max()
    daily["min_hour_kwh"] = grouped["global_active_kwh"].min()
    daily["voltage_v"] = grouped["voltage_v"].mean()
    daily["global_reactive_power_kw"] = grouped["global_reactive_power_kw"].mean()

    daily["sub_metering_1_kwh"] = (grouped["sub_metering_1_wh"].mean() * HOURS_PER_DAY) / 1000.0
    daily["sub_metering_2_kwh"] = (grouped["sub_metering_2_wh"].mean() * HOURS_PER_DAY) / 1000.0
    daily["sub_metering_3_kwh"] = (grouped["sub_metering_3_wh"].mean() * HOURS_PER_DAY) / 1000.0
    daily["unmetered_kwh"] = (grouped["unmetered_wh"].mean() * HOURS_PER_DAY) / 1000.0
    daily["unmetered_share"] = (
        daily["unmetered_kwh"] / daily["global_active_kwh"]
    ).where(daily["global_active_kwh"] > 0)

    value_cols = [
        "global_active_kwh",
        "mean_active_power_kw",
        "peak_hour_kwh",
        "min_hour_kwh",
        "voltage_v",
        "global_reactive_power_kw",
        "sub_metering_1_kwh",
        "sub_metering_2_kwh",
        "sub_metering_3_kwh",
        "unmetered_kwh",
        "unmetered_share",
    ]
    daily.loc[~daily["is_valid_day"], value_cols] = np.nan
    return daily


def validate_resampled(
    hourly_df: pd.DataFrame,
    daily_df: pd.DataFrame,
) -> dict[str, Any]:
    """Run physical, indexing, and balance invariants on hourly and daily outputs."""
    for name, frame in (("hourly", hourly_df), ("daily", daily_df)):
        if not isinstance(frame.index, pd.DatetimeIndex):
            raise ValueError(f"{name} index must be a DatetimeIndex")
        if not frame.index.is_monotonic_increasing:
            raise ValueError(f"{name} index must be monotonic increasing")
        if frame.index.has_duplicates:
            raise ValueError(f"{name} index must not contain duplicate timestamps")
        if not frame["coverage_ratio"].between(0.0, 1.0).all():
            raise ValueError(f"{name} coverage_ratio must be within [0, 1]")

    h_valid = hourly_df[hourly_df["is_valid_hour"]]
    if len(h_valid) > 0:
        if (h_valid["global_active_kwh"] < 0).any():
            raise ValueError("Negative global_active_kwh detected in valid hourly data")
        if (h_valid["unmetered_wh"] < -1e-6).any():
            raise ValueError("Negative unmetered_wh detected in valid hourly data")
        balance_diff_wh = (
            h_valid["sub_total_wh"]
            + h_valid["unmetered_wh"]
            - h_valid["global_active_kwh"] * WATTS_PER_KILOWATT
        ).abs()
        max_balance_diff_wh = round(float(balance_diff_wh.max()), 4)
    else:
        max_balance_diff_wh = 0.0

    d_valid = daily_df[daily_df["is_valid_day"]]
    if len(d_valid) > 0:
        if (d_valid["global_active_kwh"] < 0).any():
            raise ValueError("Negative global_active_kwh detected in valid daily data")
        if (d_valid["unmetered_kwh"] < -1e-6).any():
            raise ValueError("Negative unmetered_kwh detected in valid daily data")

    return {
        "hourly_rows": int(len(hourly_df)),
        "valid_hourly_rows": int(hourly_df["is_valid_hour"].sum()),
        "invalid_hourly_rows": int((~hourly_df["is_valid_hour"]).sum()),
        "hourly_valid_pct": round(float(hourly_df["is_valid_hour"].mean() * 100.0), 4)
        if len(hourly_df)
        else 0.0,
        "hourly_mean_kwh": round(float(h_valid["global_active_kwh"].mean()), 4)
        if len(h_valid)
        else None,
        "hourly_max_kwh": round(float(h_valid["global_active_kwh"].max()), 4)
        if len(h_valid)
        else None,
        "hourly_mean_unmetered_wh": round(float(h_valid["unmetered_wh"].mean()), 4)
        if len(h_valid)
        else None,
        "hourly_mean_unmetered_share": round(float(h_valid["unmetered_share"].mean()), 4)
        if len(h_valid)
        else None,
        "hourly_max_balance_diff_wh": max_balance_diff_wh,
        "daily_rows": int(len(daily_df)),
        "valid_daily_rows": int(daily_df["is_valid_day"].sum()),
        "invalid_daily_rows": int((~daily_df["is_valid_day"]).sum()),
        "daily_valid_pct": round(float(daily_df["is_valid_day"].mean() * 100.0), 4)
        if len(daily_df)
        else 0.0,
        "daily_mean_kwh": round(float(d_valid["global_active_kwh"].mean()), 4)
        if len(d_valid)
        else None,
        "daily_max_kwh": round(float(d_valid["global_active_kwh"].max()), 4)
        if len(d_valid)
        else None,
        "daily_min_kwh": round(float(d_valid["global_active_kwh"].min()), 4)
        if len(d_valid)
        else None,
    }


def save_dataframe(df: pd.DataFrame, path: Path) -> Path:
    """Save a DataFrame to CSV (or Parquet when requested and supported)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".parquet":
        df.to_parquet(path)
    else:
        df.to_csv(path, index=True)
    return path


def run_cleaning_pipeline(
    raw_path: Path = RAW_DATA_PATH,
    hourly_out: Path = DEFAULT_HOURLY_PATH,
    daily_out: Path = DEFAULT_DAILY_PATH,
    summary_out: Path | None = DEFAULT_CLEANING_SUMMARY_PATH,
    min_valid_minutes: int = DEFAULT_MIN_VALID_MINUTES_PER_HOUR,
    min_valid_hours: int = DEFAULT_MIN_VALID_HOURS_PER_DAY,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Execute end-to-end Phase 2 cleaning, validation, resampling, and persistence."""
    raw_df = load_raw_dataframe(path=raw_path)
    minute_df, minute_stats = clean_minute_data(raw_df)
    hourly_df = resample_to_hourly(minute_df, min_valid_minutes=min_valid_minutes)
    daily_df = resample_to_daily(hourly_df, min_valid_hours=min_valid_hours)
    validation = validate_resampled(hourly_df, daily_df)

    save_dataframe(hourly_df, hourly_out)
    save_dataframe(daily_df, daily_out)

    summary = {
        "raw_path": str(raw_path),
        "hourly_path": str(hourly_out),
        "daily_path": str(daily_out),
        "min_valid_minutes_per_hour": min_valid_minutes,
        "min_valid_hours_per_day": min_valid_hours,
        "minute_cleaning": minute_stats,
        "validation": validation,
    }
    if summary_out is not None:
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return hourly_df, daily_df, summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Clean, validate, and resample UCI household power data to hourly/daily."
    )
    parser.add_argument("--path", type=Path, default=RAW_DATA_PATH, help="Raw UCI file path.")
    parser.add_argument("--hourly-out", type=Path, default=DEFAULT_HOURLY_PATH)
    parser.add_argument("--daily-out", type=Path, default=DEFAULT_DAILY_PATH)
    parser.add_argument("--save-summary", type=Path, default=DEFAULT_CLEANING_SUMMARY_PATH)
    parser.add_argument(
        "--min-valid-minutes", type=int, default=DEFAULT_MIN_VALID_MINUTES_PER_HOUR
    )
    parser.add_argument("--min-valid-hours", type=int, default=DEFAULT_MIN_VALID_HOURS_PER_DAY)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    _, _, summary = run_cleaning_pipeline(
        raw_path=args.path,
        hourly_out=args.hourly_out,
        daily_out=args.daily_out,
        summary_out=args.save_summary,
        min_valid_minutes=args.min_valid_minutes,
        min_valid_hours=args.min_valid_hours,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
