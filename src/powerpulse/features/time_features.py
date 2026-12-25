"""Chronological splitting and leak-free lag, rolling, and cyclical feature engineering."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from powerpulse.config import PROCESSED_DATA_DIR, REPORTS_DIR

DEFAULT_HOURLY_PATH = PROCESSED_DATA_DIR / "hourly_power.csv"
DEFAULT_FEATURES_PATH = PROCESSED_DATA_DIR / "hourly_features.csv"
DEFAULT_FEATURE_SUMMARY_PATH = REPORTS_DIR / "feature_summary.json"

TARGET_COL = "global_active_kwh"
LAG_HOURS: tuple[int, ...] = (1, 2, 3, 24, 168)
ROLLING_WINDOWS: tuple[int, ...] = (6, 24, 168)

ELECTRICAL_LAG1_MAP: dict[str, str] = {
    "voltage_v": "voltage_v_lag1",
    "global_reactive_power_kw": "reactive_power_kw_lag1",
    "sub_metering_1_wh": "sub1_wh_lag1",
    "sub_metering_2_wh": "sub2_wh_lag1",
    "sub_metering_3_wh": "sub3_wh_lag1",
    "unmetered_wh": "unmetered_wh_lag1",
}

FEATURE_COLUMNS: tuple[str, ...] = (
    "lag_1h",
    "lag_2h",
    "lag_3h",
    "lag_24h",
    "lag_168h",
    "roll_mean_6h",
    "roll_std_6h",
    "roll_mean_24h",
    "roll_std_24h",
    "roll_mean_168h",
    "voltage_v_lag1",
    "reactive_power_kw_lag1",
    "sub1_wh_lag1",
    "sub2_wh_lag1",
    "sub3_wh_lag1",
    "unmetered_wh_lag1",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "is_weekend",
)


def build_hourly_features(
    hourly_df: pd.DataFrame,
    target_col: str = TARGET_COL,
    dropna: bool = True,
) -> pd.DataFrame:
    """Build strictly leak-free hourly features where row t only sees timestamps < t.

    All lags and rolling statistics are computed on a regular 1-hour grid so that
    `lag_24h` always means exactly 24 clock hours earlier even around outage hours.
    Calendar features are deterministic functions of timestamp t.
    """
    if not isinstance(hourly_df.index, pd.DatetimeIndex):
        raise ValueError("hourly_df must have a DatetimeIndex.")
    if hourly_df.index.has_duplicates:
        raise ValueError("hourly_df index must not contain duplicate timestamps.")
    if target_col not in hourly_df.columns:
        raise ValueError(f"Target column {target_col!r} not found in hourly_df.")

    df = hourly_df.sort_index().copy()
    if len(df) > 0:
        full_idx = pd.date_range(df.index.min(), df.index.max(), freq="h", name="timestamp")
        if len(full_idx) != len(df):
            df = df.reindex(full_idx)

    y = df[target_col].astype(float)
    feats = pd.DataFrame(index=df.index)

    # Target lags (strictly past timestamps)
    for lag in LAG_HOURS:
        feats[f"lag_{lag}h"] = y.shift(lag)

    # Rolling stats on shifted target so row t's window ends at t - 1
    y_past = y.shift(1)
    feats["roll_mean_6h"] = y_past.rolling(window=6, min_periods=4).mean()
    feats["roll_std_6h"] = y_past.rolling(window=6, min_periods=4).std(ddof=1)
    feats["roll_mean_24h"] = y_past.rolling(window=24, min_periods=18).mean()
    feats["roll_std_24h"] = y_past.rolling(window=24, min_periods=18).std(ddof=1)
    feats["roll_mean_168h"] = y_past.rolling(window=168, min_periods=120).mean()

    # Previous-hour electrical context (strictly t - 1)
    for src_col, dst_col in ELECTRICAL_LAG1_MAP.items():
        if src_col not in df.columns:
            raise ValueError(f"Required electrical column {src_col!r} not found in hourly_df.")
        feats[dst_col] = df[src_col].astype(float).shift(1)

    # Cyclical calendar encodings (deterministic from timestamp t)
    hour = feats.index.hour.to_numpy(dtype=np.float64)
    dow = feats.index.dayofweek.to_numpy(dtype=np.float64)
    month = feats.index.month.to_numpy(dtype=np.float64) - 1.0

    feats["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    feats["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    feats["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    feats["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    feats["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    feats["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)
    feats["is_weekend"] = (dow >= 5).astype(np.float64)

    feats[target_col] = y

    ordered = feats[list(FEATURE_COLUMNS) + [target_col]]
    if dropna:
        ordered = ordered.dropna()
    return ordered


def chronological_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a time-ordered DataFrame into non-overlapping train/val/test partitions."""
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError(
            f"Invalid split fractions: train_frac={train_frac}, val_frac={val_frac}. "
            "Must satisfy 0 < train, val and train + val < 1."
        )
    if not df.index.is_monotonic_increasing:
        raise ValueError("DataFrame index must be monotonic increasing before chronological split.")

    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    if train_end == 0 or val_end <= train_end or val_end >= n:
        raise ValueError(f"DataFrame with {n} rows is too small for requested split fractions.")

    train = df.iloc[:train_end].copy()
    val = df.iloc[train_end:val_end].copy()
    test = df.iloc[val_end:].copy()

    if not (train.index.max() < val.index.min() < test.index.min()):
        raise AssertionError("Chronological split ordering invariant violated.")
    return train, val, test


def verify_no_leakage(
    hourly_df: pd.DataFrame,
    target_col: str = TARGET_COL,
) -> bool:
    """Perturbation test proving features at row <= t_cut do not depend on values >= t_cut."""
    base = build_hourly_features(hourly_df, target_col=target_col, dropna=False)
    if len(base) < 10:
        raise ValueError("Need at least 10 rows for leakage perturbation test.")

    cut_pos = len(base) // 2
    t_cut = base.index[cut_pos]

    perturbed = hourly_df.sort_index().copy()
    sensor_cols = [target_col] + [c for c in ELECTRICAL_LAG1_MAP if c in perturbed.columns]
    perturbed.loc[perturbed.index >= t_cut, sensor_cols] = 999.0

    rebuilt = build_hourly_features(perturbed, target_col=target_col, dropna=False)
    feature_cols = list(FEATURE_COLUMNS)

    left = base.loc[base.index <= t_cut, feature_cols]
    right = rebuilt.loc[rebuilt.index <= t_cut, feature_cols]
    pd.testing.assert_frame_equal(left, right, check_exact=False, rtol=1e-12, atol=1e-12)
    return True


def _split_meta(df: pd.DataFrame, target_col: str) -> dict[str, Any]:
    return {
        "rows": int(len(df)),
        "start": df.index.min().isoformat(),
        "end": df.index.max().isoformat(),
        "target_mean": round(float(df[target_col].mean()), 4),
        "target_std": round(float(df[target_col].std(ddof=1)), 4),
    }


def run_feature_pipeline(
    hourly_path: Path = DEFAULT_HOURLY_PATH,
    features_out: Path = DEFAULT_FEATURES_PATH,
    summary_out: Path | None = DEFAULT_FEATURE_SUMMARY_PATH,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build leak-free hourly features, verify zero leakage, split, and persist summary."""
    hourly_df = pd.read_csv(hourly_path, parse_dates=["timestamp"], index_col="timestamp")
    total_hourly_rows = int(len(hourly_df))

    leakage_passed = verify_no_leakage(hourly_df, target_col=TARGET_COL)
    features_df = build_hourly_features(hourly_df, target_col=TARGET_COL, dropna=True)
    train, val, test = chronological_split(features_df, train_frac=train_frac, val_frac=val_frac)

    features_out.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_csv(features_out, index=True)

    summary = {
        "hourly_input_rows": total_hourly_rows,
        "feature_rows_after_dropna": int(len(features_df)),
        "rows_dropped_warmup_or_gaps": int(total_hourly_rows - len(features_df)),
        "num_features": len(FEATURE_COLUMNS),
        "feature_columns": list(FEATURE_COLUMNS),
        "target_col": TARGET_COL,
        "leakage_perturbation_check_passed": leakage_passed,
        "splits": {
            "train": _split_meta(train, TARGET_COL),
            "val": _split_meta(val, TARGET_COL),
            "test": _split_meta(test, TARGET_COL),
        },
        "train_frac": train_frac,
        "val_frac": val_frac,
        "test_frac": round(1.0 - train_frac - val_frac, 4),
    }
    if summary_out is not None:
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return features_df, summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build leak-free hourly features and verify chronological splits."
    )
    parser.add_argument("--hourly-path", type=Path, default=DEFAULT_HOURLY_PATH)
    parser.add_argument("--features-out", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument("--save-summary", type=Path, default=DEFAULT_FEATURE_SUMMARY_PATH)
    parser.add_argument("--train-frac", type=float, default=0.70)
    parser.add_argument("--val-frac", type=float, default=0.15)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    _, summary = run_feature_pipeline(
        hourly_path=args.hourly_path,
        features_out=args.features_out,
        summary_out=args.save_summary,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
