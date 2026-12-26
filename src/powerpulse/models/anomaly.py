"""Phase 9: Residual-based wastage/anomaly detection with training-only thresholds."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from powerpulse.config import FIGURES_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from powerpulse.features.time_features import FEATURE_COLUMNS, TARGET_COL, chronological_split

DEFAULT_FEATURES_PATH = PROCESSED_DATA_DIR / "hourly_features.csv"
DEFAULT_OUTPUT_JSON = REPORTS_DIR / "phase09_anomaly.json"
DEFAULT_PLOT_PATH = FIGURES_DIR / "09_residual_anomalies.png"

MAD_SCALE_FACTOR = 0.6744897501960817  # Phi^{-1}(0.75) for consistency with Normal std
DEFAULT_Z_THRESHOLD = 3.0
DEFAULT_MAD_THRESHOLD = 3.5
DEFAULT_RIDGE_ALPHA = 100.0  # selected in Phase 7 via TimeSeriesSplit CV


@dataclass(frozen=True)
class ResidualThresholdParams:
    """Training-only residual distribution parameters and wastage cutoffs."""

    mean: float
    std: float
    median: float
    mad: float
    z_threshold: float
    mad_threshold: float
    z_cutoff_kwh: float
    mad_cutoff_kwh: float

    def to_dict(self) -> dict[str, float]:
        return {
            "mean": round(self.mean, 6),
            "std": round(self.std, 4),
            "median": round(self.median, 4),
            "mad": round(self.mad, 4),
            "z_threshold": self.z_threshold,
            "mad_threshold": self.mad_threshold,
            "z_cutoff_kwh": round(self.z_cutoff_kwh, 4),
            "mad_cutoff_kwh": round(self.mad_cutoff_kwh, 4),
        }


def fit_residual_thresholds(
    train_residuals: np.ndarray,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
    mad_threshold: float = DEFAULT_MAD_THRESHOLD,
) -> ResidualThresholdParams:
    """Fit Z-score and robust MAD modified Z-score thresholds on training residuals only."""
    r = np.asarray(train_residuals, dtype=np.float64)
    if len(r) < 10:
        raise ValueError("Need at least 10 training residuals to fit thresholds.")

    mean = float(np.mean(r))
    std = float(np.std(r, ddof=1))
    median = float(np.median(r))
    mad = float(np.median(np.abs(r - median)))
    if std <= 1e-12 or mad <= 1e-12:
        raise ValueError("Training residuals have near-zero spread; cannot fit z/MAD thresholds.")

    z_cutoff_kwh = mean + z_threshold * std
    mad_cutoff_kwh = median + (mad_threshold * mad / MAD_SCALE_FACTOR)

    return ResidualThresholdParams(
        mean=mean,
        std=std,
        median=median,
        mad=mad,
        z_threshold=z_threshold,
        mad_threshold=mad_threshold,
        z_cutoff_kwh=z_cutoff_kwh,
        mad_cutoff_kwh=mad_cutoff_kwh,
    )


def score_residuals(
    residuals: np.ndarray,
    params: ResidualThresholdParams,
) -> pd.DataFrame:
    """Compute one-sided positive wastage Z-score, MAD modified Z-score, and flags."""
    r = np.asarray(residuals, dtype=np.float64)
    z_score = (r - params.mean) / params.std
    mad_score = MAD_SCALE_FACTOR * (r - params.median) / params.mad
    return pd.DataFrame(
        {
            "residual_kwh": r,
            "z_score": z_score,
            "mad_score": mad_score,
            "is_wastage_z": z_score > params.z_threshold,
            "is_wastage_mad": mad_score > params.mad_threshold,
        }
    )


def _summarize_flags(scored: pd.DataFrame) -> dict[str, Any]:
    n = int(len(scored))
    n_z = int(scored["is_wastage_z"].sum())
    n_mad = int(scored["is_wastage_mad"].sum())
    n_both = int((scored["is_wastage_z"] & scored["is_wastage_mad"]).sum())
    excess_kwh_mad = float(scored.loc[scored["is_wastage_mad"], "residual_kwh"].sum())
    return {
        "rows": n,
        "z_flagged_count": n_z,
        "z_flagged_pct": round(n_z / n * 100.0, 3) if n else 0.0,
        "mad_flagged_count": n_mad,
        "mad_flagged_pct": round(n_mad / n * 100.0, 3) if n else 0.0,
        "both_flagged_count": n_both,
        "mad_total_excess_kwh": round(excess_kwh_mad, 2),
    }


def evaluate_anomaly_detection(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: tuple[str, ...] = FEATURE_COLUMNS,
    target_col: str = TARGET_COL,
    ridge_alpha: float = DEFAULT_RIDGE_ALPHA,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
    mad_threshold: float = DEFAULT_MAD_THRESHOLD,
) -> tuple[dict[str, Any], dict[str, pd.DataFrame], Pipeline, ResidualThresholdParams]:
    """Fit Ridge + residual thresholds strictly on train, then score train/val/test."""
    cols = list(feature_cols)
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=ridge_alpha, fit_intercept=True)),
        ]
    )
    pipe.fit(
        train[cols].to_numpy(dtype=np.float64),
        train[target_col].to_numpy(dtype=np.float64),
    )

    train_pred = pipe.predict(train[cols].to_numpy(dtype=np.float64))
    train_resid = train[target_col].to_numpy(dtype=np.float64) - train_pred
    params = fit_residual_thresholds(
        train_resid, z_threshold=z_threshold, mad_threshold=mad_threshold
    )

    scored_splits: dict[str, pd.DataFrame] = {}
    summary_splits: dict[str, dict[str, Any]] = {}
    for split_name, frame in (("train", train), ("val", val), ("test", test)):
        y_true = frame[target_col].to_numpy(dtype=np.float64)
        y_pred = pipe.predict(frame[cols].to_numpy(dtype=np.float64))
        scored = score_residuals(y_true - y_pred, params)
        scored.index = frame.index
        scored["actual_kwh"] = y_true
        scored["predicted_kwh"] = y_pred
        scored_splits[split_name] = scored
        summary_splits[split_name] = _summarize_flags(scored)

    test_scored = scored_splits["test"]
    test_mad_by_hour = (
        test_scored.groupby(test_scored.index.hour)["is_wastage_mad"].mean() * 100.0
    ).round(2)
    top_anomalies = (
        test_scored.sort_values("residual_kwh", ascending=False)
        .head(10)[["actual_kwh", "predicted_kwh", "residual_kwh", "z_score", "mad_score"]]
    )
    top_records = [
        {
            "timestamp": ts.isoformat(),
            "actual_kwh": round(float(row["actual_kwh"]), 3),
            "predicted_kwh": round(float(row["predicted_kwh"]), 3),
            "residual_kwh": round(float(row["residual_kwh"]), 3),
            "z_score": round(float(row["z_score"]), 2),
            "mad_score": round(float(row["mad_score"]), 2),
        }
        for ts, row in top_anomalies.iterrows()
    ]

    payload: dict[str, Any] = {
        "model": f"Ridge(alpha={ridge_alpha})",
        "thresholds_fit_on_train_only": params.to_dict(),
        "splits": summary_splits,
        "test_mad_flag_rate_by_hour_pct": {int(h): float(v) for h, v in test_mad_by_hour.items()},
        "top_10_test_wastage_hours": top_records,
    }
    return payload, scored_splits, pipe, params


def plot_residual_anomalies(
    payload: dict[str, Any],
    test_scored: pd.DataFrame,
    output_path: Path = DEFAULT_PLOT_PATH,
    window_hours: int = 336,  # 14 days
) -> Path:
    """Save 2-panel anomaly plot: residual distribution + cutoffs, and 14-day trace."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    p = payload["thresholds_fit_on_train_only"]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.7))

    # (a) Test residual histogram with train-only Z and MAD cutoffs
    r = test_scored["residual_kwh"].to_numpy(dtype=np.float64)
    axes[0].hist(r, bins=60, color="#4C78A8", alpha=0.78, edgecolor="white")
    axes[0].axvline(
        p["z_cutoff_kwh"], color="#E45756", linestyle="--", linewidth=2,
        label=f"Z > {p['z_threshold']} ({p['z_cutoff_kwh']:.2f} kWh)",
    )
    axes[0].axvline(
        p["mad_cutoff_kwh"], color="#F58518", linestyle="-", linewidth=2,
        label=f"MAD > {p['mad_threshold']} ({p['mad_cutoff_kwh']:.2f} kWh)",
    )
    axes[0].set_title("Test Residuals with Train-Only Wastage Cutoffs")
    axes[0].set_xlabel("Residual (Actual - Predicted, kWh)")
    axes[0].set_ylabel("Hour count")
    axes[0].legend(loc="upper right", fontsize=8.5)

    # (b) 14-day test window with flagged MAD anomalies
    sub = test_scored.iloc[: min(window_hours, len(test_scored))]
    axes[1].plot(sub.index, sub["actual_kwh"], color="#111111", linewidth=1.0, label="Actual kWh")
    axes[1].plot(
        sub.index, sub["predicted_kwh"], color="#4C78A8", linewidth=1.0, alpha=0.85,
        label="Predicted kWh",
    )
    flagged = sub[sub["is_wastage_mad"]]
    axes[1].scatter(
        flagged.index, flagged["actual_kwh"], color="#E45756", s=28, zorder=5,
        label=f"MAD Wastage (n={len(flagged)})",
    )
    axes[1].set_title(f"Flagged Wastage Hours (First {len(sub)} Test Hours)")
    axes[1].set_xlabel("Timestamp")
    axes[1].set_ylabel("Hourly kWh")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def run_phase9(
    features_path: Path = DEFAULT_FEATURES_PATH,
    output_json: Path | None = DEFAULT_OUTPUT_JSON,
    plot_path: Path | None = DEFAULT_PLOT_PATH,
) -> dict[str, Any]:
    """Load Phase 4 features, fit train-only anomaly detector, and save summary/plot."""
    df = pd.read_csv(features_path, parse_dates=["timestamp"], index_col="timestamp")
    train, val, test = chronological_split(df, train_frac=0.70, val_frac=0.15)
    payload, scored_splits, _, _ = evaluate_anomaly_detection(train, val, test)

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if plot_path is not None:
        plot_residual_anomalies(payload, scored_splits["test"], output_path=plot_path)
    return payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Phase 9 residual-based wastage/anomaly detection."
    )
    parser.add_argument("--features-path", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--plot-path", type=Path, default=DEFAULT_PLOT_PATH)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    payload = run_phase9(
        features_path=args.features_path,
        output_json=args.output_json,
        plot_path=args.plot_path,
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
