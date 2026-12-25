"""Phase 5: Naive persistence baselines and Simple Linear Regression (lag_1h)."""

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
from sklearn.linear_model import LinearRegression

from powerpulse.config import FIGURES_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from powerpulse.features.time_features import TARGET_COL, chronological_split
from powerpulse.models.metrics import pct_improvement, regression_metrics

DEFAULT_FEATURES_PATH = PROCESSED_DATA_DIR / "hourly_features.csv"
DEFAULT_OUTPUT_JSON = REPORTS_DIR / "phase05_baselines.json"
DEFAULT_PLOT_PATH = FIGURES_DIR / "05_baseline_vs_slr.png"


def evaluate_baselines_and_slr(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    target_col: str = TARGET_COL,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Fit Simple Linear Regression on train only and compare against naive baselines."""
    X_train = train[["lag_1h"]].to_numpy(dtype=np.float64)
    y_train = train[target_col].to_numpy(dtype=np.float64)

    slr = LinearRegression(fit_intercept=True)
    slr.fit(X_train, y_train)

    results: dict[str, dict[str, dict[str, float]]] = {
        "naive_lag1h": {},
        "seasonal_naive_lag24h": {},
        "simple_linear_regression": {},
    }
    test_preds: dict[str, np.ndarray] = {}

    for split_name, frame in (("train", train), ("val", val), ("test", test)):
        y_true = frame[target_col].to_numpy(dtype=np.float64)
        pred_naive = frame["lag_1h"].to_numpy(dtype=np.float64)
        pred_snaive = frame["lag_24h"].to_numpy(dtype=np.float64)
        pred_slr = slr.predict(frame[["lag_1h"]].to_numpy(dtype=np.float64))

        results["naive_lag1h"][split_name] = regression_metrics(y_true, pred_naive)
        results["seasonal_naive_lag24h"][split_name] = regression_metrics(y_true, pred_snaive)
        results["simple_linear_regression"][split_name] = regression_metrics(y_true, pred_slr)

        if split_name == "test":
            test_preds["actual"] = y_true
            test_preds["naive_lag1h"] = pred_naive
            test_preds["seasonal_naive_lag24h"] = pred_snaive
            test_preds["simple_linear_regression"] = pred_slr

    base_test = results["naive_lag1h"]["test"]
    slr_test = results["simple_linear_regression"]["test"]
    snaive_test = results["seasonal_naive_lag24h"]["test"]

    payload: dict[str, Any] = {
        "split_sizes": {
            "train": int(len(train)),
            "val": int(len(val)),
            "test": int(len(test)),
        },
        "slr_params": {
            "feature": "lag_1h",
            "intercept": round(float(slr.intercept_), 6),
            "slope": round(float(slr.coef_[0]), 6),
        },
        "models": results,
        "vs_naive_lag1h_test": {
            "slr_rmse_improvement_pct": pct_improvement(base_test["rmse"], slr_test["rmse"]),
            "slr_mae_improvement_pct": pct_improvement(base_test["mae"], slr_test["mae"]),
            "seasonal_naive_rmse_improvement_pct": pct_improvement(
                base_test["rmse"], snaive_test["rmse"]
            ),
            "seasonal_naive_mae_improvement_pct": pct_improvement(
                base_test["mae"], snaive_test["mae"]
            ),
        },
    }
    return payload, test_preds


def plot_baseline_comparison(
    payload: dict[str, Any],
    test_index: pd.DatetimeIndex,
    test_preds: dict[str, np.ndarray],
    output_path: Path = DEFAULT_PLOT_PATH,
    window_hours: int = 168,
) -> Path:
    """Save side-by-side test metric comparison and 1-week forecast trace."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))

    labels = ["Naive\n(lag 1h)", "Seasonal Naive\n(lag 24h)", "Simple Linear\n(lag 1h)"]
    keys = ["naive_lag1h", "seasonal_naive_lag24h", "simple_linear_regression"]
    maes = [payload["models"][k]["test"]["mae"] for k in keys]
    rmses = [payload["models"][k]["test"]["rmse"] for k in keys]

    x = np.arange(len(labels))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, maes, width=w, label="MAE (kWh)", color="#4C78A8")
    b2 = axes[0].bar(x + w / 2, rmses, width=w, label="RMSE (kWh)", color="#E45756")
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("Error (kWh)")
    axes[0].set_title("Test-Set Error: Baselines vs. Simple Linear Regression")
    axes[0].legend(loc="upper right")
    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.015,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    n = min(window_hours, len(test_index))
    t_slice = test_index[:n]
    axes[1].plot(t_slice, test_preds["actual"][:n], label="Actual", color="#111111", linewidth=1.3)
    axes[1].plot(
        t_slice,
        test_preds["naive_lag1h"][:n],
        label="Naive (lag 1h)",
        color="#F58518",
        alpha=0.7,
        linewidth=1.0,
    )
    axes[1].plot(
        t_slice,
        test_preds["simple_linear_regression"][:n],
        label="SLR (lag 1h)",
        color="#4C78A8",
        linestyle="--",
        linewidth=1.2,
    )
    axes[1].set_title(f"First {n} Hours of Test Set")
    axes[1].set_xlabel("Timestamp")
    axes[1].set_ylabel("Hourly kWh")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def run_phase5(
    features_path: Path = DEFAULT_FEATURES_PATH,
    output_json: Path | None = DEFAULT_OUTPUT_JSON,
    plot_path: Path | None = DEFAULT_PLOT_PATH,
) -> dict[str, Any]:
    """Load Phase 4 features, split chronologically, evaluate models, and save outputs."""
    df = pd.read_csv(features_path, parse_dates=["timestamp"], index_col="timestamp")
    train, val, test = chronological_split(df, train_frac=0.70, val_frac=0.15)
    payload, test_preds = evaluate_baselines_and_slr(train, val, test)

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if plot_path is not None:
        plot_baseline_comparison(payload, test.index, test_preds, output_path=plot_path)
    return payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate naive persistence baselines and Simple Linear Regression."
    )
    parser.add_argument("--features-path", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--plot-path", type=Path, default=DEFAULT_PLOT_PATH)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    payload = run_phase5(
        features_path=args.features_path,
        output_json=args.output_json,
        plot_path=args.plot_path,
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
