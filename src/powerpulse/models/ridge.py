"""Phase 7: Ridge Regression with TimeSeriesSplit CV and OLS shrinkage comparison."""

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
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from powerpulse.config import FIGURES_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from powerpulse.features.time_features import FEATURE_COLUMNS, TARGET_COL, chronological_split
from powerpulse.models.metrics import pct_improvement, regression_metrics

DEFAULT_FEATURES_PATH = PROCESSED_DATA_DIR / "hourly_features.csv"
DEFAULT_OUTPUT_JSON = REPORTS_DIR / "phase07_ridge.json"
DEFAULT_PLOT_PATH = FIGURES_DIR / "07_ridge_shrinkage.png"
DEFAULT_ALPHAS = np.logspace(-3, 5, 33)


def evaluate_ridge_vs_ols(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: tuple[str, ...] = FEATURE_COLUMNS,
    target_col: str = TARGET_COL,
    alphas: np.ndarray = DEFAULT_ALPHAS,
    n_splits: int = 5,
) -> tuple[dict[str, Any], Pipeline]:
    """Tune Ridge with leak-free TimeSeriesSplit CV and compare shrinkage against OLS."""
    cols = list(feature_cols)
    X_train = train[cols].to_numpy(dtype=np.float64)
    y_train = train[target_col].to_numpy(dtype=np.float64)

    tscv = TimeSeriesSplit(n_splits=n_splits)
    ridge_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(fit_intercept=True)),
        ]
    )
    search = GridSearchCV(
        estimator=ridge_pipe,
        param_grid={"ridge__alpha": alphas},
        cv=tscv,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
        refit=True,
    )
    search.fit(X_train, y_train)
    best_pipe: Pipeline = search.best_estimator_
    best_alpha = float(search.best_params_["ridge__alpha"])
    best_cv_rmse = float(-search.best_score_)

    # Reference OLS fit on the exact same training split
    ols_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ols", LinearRegression(fit_intercept=True)),
        ]
    )
    ols_pipe.fit(X_train, y_train)

    ridge_metrics: dict[str, dict[str, float]] = {}
    ols_metrics: dict[str, dict[str, float]] = {}
    for split_name, frame in (("train", train), ("val", val), ("test", test)):
        X_s = frame[cols].to_numpy(dtype=np.float64)
        y_s = frame[target_col].to_numpy(dtype=np.float64)
        ridge_metrics[split_name] = regression_metrics(y_s, best_pipe.predict(X_s))
        ols_metrics[split_name] = regression_metrics(y_s, ols_pipe.predict(X_s))

    naive_test = regression_metrics(
        test[target_col].to_numpy(dtype=np.float64),
        test["lag_1h"].to_numpy(dtype=np.float64),
    )

    ridge_coefs = best_pipe.named_steps["ridge"].coef_
    ols_coefs = ols_pipe.named_steps["ols"].coef_

    ols_l2 = float(np.linalg.norm(ols_coefs))
    ridge_l2 = float(np.linalg.norm(ridge_coefs))
    ols_max_abs = float(np.max(np.abs(ols_coefs)))
    ridge_max_abs = float(np.max(np.abs(ridge_coefs)))

    coef_comparison = sorted(
        [
            {
                "feature": col,
                "ols_std_coef": round(float(oc), 4),
                "ridge_std_coef": round(float(rc), 4),
                "abs_diff": round(float(abs(oc - rc)), 4),
            }
            for col, oc, rc in zip(cols, ols_coefs, ridge_coefs, strict=True)
        ],
        key=lambda r: abs(r["ols_std_coef"]),
        reverse=True,
    )

    cv_curve = [
        {
            "alpha": float(f"{a:.6g}"),
            "cv_rmse_mean": round(float(-score), 5),
            "cv_rmse_std": round(float(std), 5),
        }
        for a, score, std in zip(
            alphas,
            search.cv_results_["mean_test_score"],
            search.cv_results_["std_test_score"],
            strict=True,
        )
    ]

    payload: dict[str, Any] = {
        "cv_scheme": f"TimeSeriesSplit(n_splits={n_splits})",
        "n_features": len(cols),
        "best_alpha": float(f"{best_alpha:.6g}"),
        "best_cv_rmse": round(best_cv_rmse, 4),
        "ridge_metrics": ridge_metrics,
        "ols_metrics": ols_metrics,
        "vs_naive_lag1h_test": {
            "naive_rmse": naive_test["rmse"],
            "naive_mae": naive_test["mae"],
            "ridge_rmse_improvement_pct": pct_improvement(
                naive_test["rmse"], ridge_metrics["test"]["rmse"]
            ),
            "ridge_mae_improvement_pct": pct_improvement(
                naive_test["mae"], ridge_metrics["test"]["mae"]
            ),
        },
        "vs_ols_test": {
            "rmse_diff": round(ridge_metrics["test"]["rmse"] - ols_metrics["test"]["rmse"], 5),
            "mae_diff": round(ridge_metrics["test"]["mae"] - ols_metrics["test"]["mae"], 5),
            "r2_diff": round(ridge_metrics["test"]["r2"] - ols_metrics["test"]["r2"], 5),
        },
        "shrinkage_summary": {
            "ols_l2_norm": round(ols_l2, 4),
            "ridge_l2_norm": round(ridge_l2, 4),
            "l2_reduction_pct": pct_improvement(ols_l2, ridge_l2),
            "ols_max_abs_coef": round(ols_max_abs, 4),
            "ridge_max_abs_coef": round(ridge_max_abs, 4),
            "max_abs_reduction_pct": pct_improvement(ols_max_abs, ridge_max_abs),
        },
        "coefficient_comparison": coef_comparison,
        "cv_curve": cv_curve,
    }
    return payload, best_pipe


def plot_ridge_shrinkage(
    payload: dict[str, Any],
    output_path: Path = DEFAULT_PLOT_PATH,
) -> Path:
    """Save 2-panel plot: TimeSeriesSplit CV curve and OLS vs Ridge coefficient shrinkage."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))

    # (a) CV RMSE vs alpha
    alphas = np.array([r["alpha"] for r in payload["cv_curve"]], dtype=np.float64)
    means = np.array([r["cv_rmse_mean"] for r in payload["cv_curve"]], dtype=np.float64)
    stds = np.array([r["cv_rmse_std"] for r in payload["cv_curve"]], dtype=np.float64)
    best_a = payload["best_alpha"]
    best_rmse = payload["best_cv_rmse"]

    axes[0].plot(alphas, means, color="#4C78A8", linewidth=2, label="Mean CV RMSE (5-fold)")
    axes[0].fill_between(alphas, means - stds, means + stds, color="#4C78A8", alpha=0.18)
    axes[0].axvline(
        best_a, color="#E45756", linestyle="--", linewidth=1.5,
        label=f"Best alpha = {best_a:g} (RMSE={best_rmse:.4f})",
    )
    axes[0].set_xscale("log")
    axes[0].set_title("Ridge TimeSeriesSplit CV Curve")
    axes[0].set_xlabel("Regularization Penalty alpha (log scale)")
    axes[0].set_ylabel("Validation RMSE (kWh)")
    axes[0].legend(loc="upper left", fontsize=8.5)

    # (b) Ridge standardized coefficients (top 10 by |ridge_std_coef|)
    top_ridge = sorted(
        payload["coefficient_comparison"],
        key=lambda r: abs(r["ridge_std_coef"]),
        reverse=True,
    )[:10]
    names = [r["feature"] for r in top_ridge]
    vals = [r["ridge_std_coef"] for r in top_ridge]
    colors = ["#4C78A8" if v >= 0 else "#E45756" for v in vals]
    y_pos = np.arange(len(names))
    axes[1].barh(y_pos, vals, color=colors)
    axes[1].set_yticks(y_pos, names)
    axes[1].invert_yaxis()
    axes[1].axvline(0.0, color="#333333", linewidth=0.9)
    axes[1].set_title(
        f"Top 10 Ridge Std Coefficients (L2 norm: "
        f"{payload['shrinkage_summary']['ols_l2_norm']:.1f} -> "
        f"{payload['shrinkage_summary']['ridge_l2_norm']:.3f})"
    )
    axes[1].set_xlabel("Standardized Slope (kWh per 1 SD)")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def run_phase7(
    features_path: Path = DEFAULT_FEATURES_PATH,
    output_json: Path | None = DEFAULT_OUTPUT_JSON,
    plot_path: Path | None = DEFAULT_PLOT_PATH,
) -> dict[str, Any]:
    """Load Phase 4 features, tune Ridge via TimeSeriesSplit CV, and save outputs."""
    df = pd.read_csv(features_path, parse_dates=["timestamp"], index_col="timestamp")
    train, val, test = chronological_split(df, train_frac=0.70, val_frac=0.15)
    payload, _ = evaluate_ridge_vs_ols(train, val, test)

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if plot_path is not None:
        plot_ridge_shrinkage(payload, output_path=plot_path)
    return payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Tune Ridge Regression with TimeSeriesSplit CV and compare against OLS."
    )
    parser.add_argument("--features-path", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--plot-path", type=Path, default=DEFAULT_PLOT_PATH)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    payload = run_phase7(
        features_path=args.features_path,
        output_json=args.output_json,
        plot_path=args.plot_path,
    )
    summary = {k: v for k, v in payload.items() if k not in ("cv_curve", "coefficient_comparison")}
    print(json.dumps(summary, indent=2))
    print("\nTop 8 coefficient comparisons (OLS vs Ridge):")
    for rec in payload["coefficient_comparison"][:8]:
        print(
            f"  - {rec['feature']}: OLS={rec['ols_std_coef']} -> Ridge={rec['ridge_std_coef']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
