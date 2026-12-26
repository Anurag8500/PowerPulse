"""Phase 8: Daily and rolling 30-day monthly forecasters with prediction intervals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from powerpulse.config import FIGURES_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from powerpulse.features.time_features import chronological_split
from powerpulse.models.metrics import pct_improvement, regression_metrics

DEFAULT_DAILY_PATH = PROCESSED_DATA_DIR / "daily_power.csv"
DEFAULT_OUTPUT_JSON = REPORTS_DIR / "phase08_daily_monthly.json"
DEFAULT_PLOT_PATH = FIGURES_DIR / "08_daily_monthly_intervals.png"

DAILY_TARGET_COL = "global_active_kwh"
MONTHLY_TARGET_COL = "next_30d_kwh"
MONTHLY_HORIZON_DAYS = 30

DAILY_FEATURE_COLUMNS: tuple[str, ...] = (
    "lag_1d",
    "lag_2d",
    "lag_7d",
    "lag_14d",
    "lag_30d",
    "roll_mean_7d",
    "roll_std_7d",
    "roll_mean_30d",
    "roll_std_30d",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "is_weekend",
)

MONTHLY_FEATURE_COLUMNS: tuple[str, ...] = (
    "roll_mean_7d",
    "roll_std_7d",
    "roll_mean_30d",
    "roll_std_30d",
    "lag_1d",
    "lag_7d",
    "month_sin",
    "month_cos",
)

DEFAULT_ALPHAS = np.logspace(-2, 4, 25)


def build_daily_features(
    daily_df: pd.DataFrame,
    target_col: str = DAILY_TARGET_COL,
    dropna: bool = True,
) -> pd.DataFrame:
    """Build strictly leak-free daily features on a regular 1-day calendar grid."""
    if not isinstance(daily_df.index, pd.DatetimeIndex):
        raise ValueError("daily_df must have a DatetimeIndex.")
    if daily_df.index.has_duplicates:
        raise ValueError("daily_df index must not contain duplicate dates.")

    df = daily_df.sort_index().copy()
    if len(df) > 0:
        full_idx = pd.date_range(df.index.min(), df.index.max(), freq="D", name="timestamp")
        if len(full_idx) != len(df):
            df = df.reindex(full_idx)

    y = df[target_col].astype(float)
    feats = pd.DataFrame(index=df.index)

    for lag in (1, 2, 7, 14, 30):
        feats[f"lag_{lag}d"] = y.shift(lag)

    y_past = y.shift(1)
    feats["roll_mean_7d"] = y_past.rolling(window=7, min_periods=5).mean()
    feats["roll_std_7d"] = y_past.rolling(window=7, min_periods=5).std(ddof=1)
    feats["roll_mean_30d"] = y_past.rolling(window=30, min_periods=22).mean()
    feats["roll_std_30d"] = y_past.rolling(window=30, min_periods=22).std(ddof=1)

    dow = feats.index.dayofweek.to_numpy(dtype=np.float64)
    month = feats.index.month.to_numpy(dtype=np.float64) - 1.0
    feats["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    feats["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    feats["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    feats["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)
    feats["is_weekend"] = (dow >= 5).astype(np.float64)

    feats[target_col] = y

    # Forward-looking 30-day sum [d, d+29] for rolling monthly prediction (mean*30 when >=24 valid)
    fwd_sum = (
        y.rolling(window=MONTHLY_HORIZON_DAYS, min_periods=24)
        .mean()
        .shift(-(MONTHLY_HORIZON_DAYS - 1))
        * MONTHLY_HORIZON_DAYS
    )
    feats[MONTHLY_TARGET_COL] = fwd_sum

    if dropna:
        return feats.dropna()
    return feats


def empirical_interval_bounds(
    cal_residuals: np.ndarray,
    y_pred: np.ndarray,
    level: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute distribution-free empirical quantile prediction intervals from calibration residuals."""
    if not 0.0 < level < 1.0:
        raise ValueError(f"Interval level must be in (0, 1), got {level}")
    alpha = 1.0 - level
    q_low = float(np.quantile(cal_residuals, alpha / 2.0))
    q_high = float(np.quantile(cal_residuals, 1.0 - alpha / 2.0))
    yp = np.asarray(y_pred, dtype=np.float64)
    return np.maximum(0.0, yp + q_low), np.maximum(0.0, yp + q_high)


def interval_metrics(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    target_level: float,
) -> dict[str, float]:
    """Evaluate empirical coverage (%) and mean width of prediction intervals."""
    yt = np.asarray(y_true, dtype=np.float64)
    covered = (yt >= lower) & (yt <= upper)
    return {
        "target_coverage_pct": round(target_level * 100.0, 1),
        "empirical_coverage_pct": round(float(np.mean(covered) * 100.0), 2),
        "mean_width_kwh": round(float(np.mean(upper - lower)), 4),
    }


def _fit_ridge_tscv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    alphas: np.ndarray = DEFAULT_ALPHAS,
    n_splits: int = 5,
) -> tuple[Pipeline, float]:
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(fit_intercept=True)),
        ]
    )
    search = GridSearchCV(
        estimator=pipe,
        param_grid={"ridge__alpha": alphas},
        cv=TimeSeriesSplit(n_splits=n_splits),
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
        refit=True,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, float(search.best_params_["ridge__alpha"])


def evaluate_daily_and_monthly(
    daily_df: pd.DataFrame,
    n_splits: int = 5,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train and evaluate daily and rolling 30-day Ridge forecasters with empirical PIs."""
    feat_df = build_daily_features(daily_df, dropna=True)
    train, val, test = chronological_split(feat_df, train_frac=0.70, val_frac=0.15)

    # --- 1. Daily forecaster ---
    d_cols = list(DAILY_FEATURE_COLUMNS)
    d_pipe, d_alpha = _fit_ridge_tscv(
        train[d_cols].to_numpy(dtype=np.float64),
        train[DAILY_TARGET_COL].to_numpy(dtype=np.float64),
        n_splits=n_splits,
    )
    d_val_resid = (
        val[DAILY_TARGET_COL].to_numpy(dtype=np.float64)
        - d_pipe.predict(val[d_cols].to_numpy(dtype=np.float64))
    )
    d_test_true = test[DAILY_TARGET_COL].to_numpy(dtype=np.float64)
    d_test_pred = d_pipe.predict(test[d_cols].to_numpy(dtype=np.float64))
    d_lo80, d_hi80 = empirical_interval_bounds(d_val_resid, d_test_pred, 0.80)
    d_lo95, d_hi95 = empirical_interval_bounds(d_val_resid, d_test_pred, 0.95)

    d_naive1_test = regression_metrics(d_test_true, test["lag_1d"].to_numpy(dtype=np.float64))
    d_naive7_test = regression_metrics(d_test_true, test["lag_7d"].to_numpy(dtype=np.float64))
    d_ridge_test = regression_metrics(d_test_true, d_test_pred)

    # --- 2. Rolling 30-day monthly forecaster ---
    # Use a 30-day purge gap conceptually? Keep same chronological split boundaries for transparency.
    m_cols = list(MONTHLY_FEATURE_COLUMNS)
    m_pipe, m_alpha = _fit_ridge_tscv(
        train[m_cols].to_numpy(dtype=np.float64),
        train[MONTHLY_TARGET_COL].to_numpy(dtype=np.float64),
        n_splits=n_splits,
    )
    m_val_resid = (
        val[MONTHLY_TARGET_COL].to_numpy(dtype=np.float64)
        - m_pipe.predict(val[m_cols].to_numpy(dtype=np.float64))
    )
    m_test_true = test[MONTHLY_TARGET_COL].to_numpy(dtype=np.float64)
    m_test_pred = m_pipe.predict(test[m_cols].to_numpy(dtype=np.float64))
    m_lo80, m_hi80 = empirical_interval_bounds(m_val_resid, m_test_pred, 0.80)
    m_lo95, m_hi95 = empirical_interval_bounds(m_val_resid, m_test_pred, 0.95)

    m_naive_pred = test["roll_mean_30d"].to_numpy(dtype=np.float64) * MONTHLY_HORIZON_DAYS
    m_naive_test = regression_metrics(m_test_true, m_naive_pred)
    m_ridge_test = regression_metrics(m_test_true, m_test_pred)

    payload: dict[str, Any] = {
        "split_sizes": {
            "train": int(len(train)),
            "val_calibration": int(len(val)),
            "test": int(len(test)),
        },
        "daily_model": {
            "best_alpha": float(f"{d_alpha:.6g}"),
            "naive_lag1d_test": d_naive1_test,
            "seasonal_naive_lag7d_test": d_naive7_test,
            "ridge_test": d_ridge_test,
            "vs_naive_lag1d_rmse_pct": pct_improvement(d_naive1_test["rmse"], d_ridge_test["rmse"]),
            "vs_naive_lag7d_rmse_pct": pct_improvement(d_naive7_test["rmse"], d_ridge_test["rmse"]),
            "pi_80": interval_metrics(d_test_true, d_lo80, d_hi80, 0.80),
            "pi_95": interval_metrics(d_test_true, d_lo95, d_hi95, 0.95),
        },
        "monthly_30d_model": {
            "best_alpha": float(f"{m_alpha:.6g}"),
            "naive_last30d_test": m_naive_test,
            "ridge_test": m_ridge_test,
            "vs_naive_last30d_rmse_pct": pct_improvement(m_naive_test["rmse"], m_ridge_test["rmse"]),
            "pi_80": interval_metrics(m_test_true, m_lo80, m_hi80, 0.80),
            "pi_95": interval_metrics(m_test_true, m_lo95, m_hi95, 0.95),
        },
    }

    artifacts = {
        "test_index": test.index,
        "d_true": d_test_true,
        "d_pred": d_test_pred,
        "d_lo80": d_lo80,
        "d_hi80": d_hi80,
        "d_lo95": d_lo95,
        "d_hi95": d_hi95,
        "m_true": m_test_true,
        "m_pred": m_test_pred,
        "m_naive": m_naive_pred,
        "m_lo80": m_lo80,
        "m_hi80": m_hi80,
    }
    return payload, artifacts


def plot_daily_monthly_intervals(
    artifacts: dict[str, Any],
    output_path: Path = DEFAULT_PLOT_PATH,
    daily_window: int = 90,
) -> Path:
    """Save 2-panel forecast plot with empirical prediction interval bands."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    idx = artifacts["test_index"]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))

    n = min(daily_window, len(idx))
    t_d = idx[:n]
    axes[0].fill_between(
        t_d, artifacts["d_lo95"][:n], artifacts["d_hi95"][:n],
        color="#4C78A8", alpha=0.15, label="95% PI",
    )
    axes[0].fill_between(
        t_d, artifacts["d_lo80"][:n], artifacts["d_hi80"][:n],
        color="#4C78A8", alpha=0.28, label="80% PI",
    )
    axes[0].plot(t_d, artifacts["d_true"][:n], color="#111111", linewidth=1.2, label="Actual")
    axes[0].plot(t_d, artifacts["d_pred"][:n], color="#E45756", linewidth=1.2, label="Ridge Pred")
    axes[0].set_title(f"Daily Forecast with Empirical PIs (First {n} Test Days)")
    axes[0].set_xlabel("Date")
    axes[0].set_ylabel("Daily kWh")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].legend(loc="upper right", fontsize=8)

    axes[1].fill_between(
        idx, artifacts["m_lo80"], artifacts["m_hi80"],
        color="#54A24B", alpha=0.22, label="80% PI",
    )
    axes[1].plot(idx, artifacts["m_true"], color="#111111", linewidth=1.5, label="Actual 30d")
    axes[1].plot(idx, artifacts["m_pred"], color="#E45756", linewidth=1.4, label="Ridge 30d")
    axes[1].plot(
        idx, artifacts["m_naive"], color="#F58518", linestyle="--", linewidth=1.2,
        label="Naive (last 30d)",
    )
    axes[1].set_title("Rolling 30-Day Monthly Forecast (Test Set)")
    axes[1].set_xlabel("Forecast Start Date")
    axes[1].set_ylabel("Next-30-Day Total (kWh)")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def run_phase8(
    daily_path: Path = DEFAULT_DAILY_PATH,
    output_json: Path | None = DEFAULT_OUTPUT_JSON,
    plot_path: Path | None = DEFAULT_PLOT_PATH,
) -> dict[str, Any]:
    """Load processed daily CSV, fit daily/monthly forecasters, and save outputs."""
    daily_df = pd.read_csv(daily_path, parse_dates=["timestamp"], index_col="timestamp")
    payload, artifacts = evaluate_daily_and_monthly(daily_df)

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if plot_path is not None:
        plot_daily_monthly_intervals(artifacts, output_path=plot_path)
    return payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Phase 8 daily and rolling 30-day monthly forecasters with PIs."
    )
    parser.add_argument("--daily-path", type=Path, default=DEFAULT_DAILY_PATH)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--plot-path", type=Path, default=DEFAULT_PLOT_PATH)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    payload = run_phase8(
        daily_path=args.daily_path,
        output_json=args.output_json,
        plot_path=args.plot_path,
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
