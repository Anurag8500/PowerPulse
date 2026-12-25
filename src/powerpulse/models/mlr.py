"""Phase 6: Multiple Linear Regression (OLS) and residual assumption audit."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from powerpulse.config import FIGURES_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from powerpulse.eda import compute_vif
from powerpulse.features.time_features import FEATURE_COLUMNS, TARGET_COL, chronological_split
from powerpulse.models.metrics import pct_improvement, regression_metrics

DEFAULT_FEATURES_PATH = PROCESSED_DATA_DIR / "hourly_features.csv"
DEFAULT_OUTPUT_JSON = REPORTS_DIR / "phase06_mlr.json"
DEFAULT_PLOT_PATH = FIGURES_DIR / "06_mlr_diagnostics.png"


def durbin_watson_stat(residuals: np.ndarray) -> float:
    """Compute Durbin-Watson statistic: sum((e_t - e_{t-1})^2) / sum(e_t^2)."""
    e = np.asarray(residuals, dtype=np.float64)
    denom = float(np.sum(e**2))
    if denom <= 1e-18 or len(e) < 2:
        return 2.0
    diff_sq = float(np.sum(np.diff(e) ** 2))
    return diff_sq / denom


def breusch_pagan_test(X: np.ndarray, residuals: np.ndarray) -> dict[str, float]:
    """Compute Breusch-Pagan LM test for heteroscedasticity (e^2 regressed on X)."""
    e2 = np.asarray(residuals, dtype=np.float64) ** 2
    n, k = X.shape
    design = np.column_stack([np.ones(n), X])
    coef, _, _, _ = np.linalg.lstsq(design, e2, rcond=None)
    pred = design @ coef
    ss_res = float(np.sum((e2 - pred) ** 2))
    ss_tot = float(np.sum((e2 - e2.mean()) ** 2))
    r2_aux = max(0.0, 1.0 - (ss_res / ss_tot)) if ss_tot > 0 else 0.0
    lm_stat = float(n * r2_aux)
    p_val = float(stats.chi2.sf(lm_stat, df=k))
    return {
        "lm_stat": round(lm_stat, 2),
        "df": int(k),
        "r2_aux": round(r2_aux, 6),
        "p_value": float(f"{p_val:.4e}"),
    }


def residual_assumption_audit(
    X_scaled: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Audit OLS assumptions: bias, normality, homoscedasticity, and autocorrelation."""
    resid = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)

    jb_stat, jb_p = stats.jarque_bera(resid)
    bp = breusch_pagan_test(X_scaled, resid)
    dw = durbin_watson_stat(resid)

    # Residual std across top vs bottom fitted quartile (intuitive heteroscedasticity ratio)
    q25, q75 = np.quantile(yp, [0.25, 0.75])
    std_low = float(np.std(resid[yp <= q25], ddof=1)) if np.sum(yp <= q25) > 1 else 0.0
    std_high = float(np.std(resid[yp >= q75], ddof=1)) if np.sum(yp >= q75) > 1 else 0.0
    std_ratio = (std_high / std_low) if std_low > 1e-12 else math.inf

    acf_lag1 = float(np.corrcoef(resid[:-1], resid[1:])[0, 1]) if len(resid) > 2 else 0.0
    acf_lag24 = float(np.corrcoef(resid[:-24], resid[24:])[0, 1]) if len(resid) > 25 else 0.0
    corr_fitted = float(np.corrcoef(yp, resid)[0, 1]) if np.std(yp) > 0 and np.std(resid) > 0 else 0.0

    return {
        "n_residuals": int(len(resid)),
        "mean": round(float(resid.mean()), 6),
        "std": round(float(resid.std(ddof=1)), 4),
        "corr_with_fitted": round(corr_fitted, 6),
        "skewness": round(float(stats.skew(resid)), 4),
        "excess_kurtosis": round(float(stats.kurtosis(resid, fisher=True)), 4),
        "jarque_bera_stat": round(float(jb_stat), 2),
        "jarque_bera_p_value": float(f"{jb_p:.4e}"),
        "breusch_pagan": bp,
        "std_q4_over_q1_fitted": round(std_ratio, 3) if math.isfinite(std_ratio) else "inf",
        "durbin_watson": round(dw, 4),
        "resid_acf_lag1": round(acf_lag1, 4),
        "resid_acf_lag24": round(acf_lag24, 4),
    }


def evaluate_mlr(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: tuple[str, ...] = FEATURE_COLUMNS,
    target_col: str = TARGET_COL,
) -> tuple[dict[str, Any], dict[str, np.ndarray], Pipeline]:
    """Fit standardized OLS on train, evaluate all splits, and run assumption audit."""
    cols = list(feature_cols)
    X_train = train[cols].to_numpy(dtype=np.float64)
    y_train = train[target_col].to_numpy(dtype=np.float64)

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ols", LinearRegression(fit_intercept=True)),
        ]
    )
    pipe.fit(X_train, y_train)

    metrics_by_split: dict[str, dict[str, float]] = {}
    artifacts: dict[str, np.ndarray] = {}

    for split_name, frame in (("train", train), ("val", val), ("test", test)):
        X_s = frame[cols].to_numpy(dtype=np.float64)
        y_s = frame[target_col].to_numpy(dtype=np.float64)
        pred_s = pipe.predict(X_s)
        metrics_by_split[split_name] = regression_metrics(y_s, pred_s)
        if split_name == "train":
            artifacts["train_pred"] = pred_s
            artifacts["train_resid"] = y_s - pred_s
            artifacts["X_train_scaled"] = pipe.named_steps["scaler"].transform(X_s)
        elif split_name == "test":
            artifacts["test_actual"] = y_s
            artifacts["test_pred"] = pred_s

    ols_coefs = pipe.named_steps["ols"].coef_
    coef_table = sorted(
        [
            {"feature": col, "std_coef": round(float(c), 4)}
            for col, c in zip(cols, ols_coefs, strict=True)
        ],
        key=lambda r: abs(r["std_coef"]),
        reverse=True,
    )

    audit = residual_assumption_audit(
        artifacts["X_train_scaled"], y_train, artifacts["train_pred"]
    )

    # Check multicollinearity across the Phase 4 feature set on train only
    vif_df = compute_vif(train, cols)
    top_vif = vif_df.head(8).to_dict(orient="records")
    for rec in top_vif:
        if not math.isfinite(rec["vif"]):
            rec["vif"] = "inf"

    # Naive lag_1h test reference for direct comparison
    naive_test = regression_metrics(
        test[target_col].to_numpy(dtype=np.float64),
        test["lag_1h"].to_numpy(dtype=np.float64),
    )
    mlr_test = metrics_by_split["test"]

    payload: dict[str, Any] = {
        "n_features": len(cols),
        "intercept_standardized": round(float(pipe.named_steps["ols"].intercept_), 6),
        "metrics": metrics_by_split,
        "vs_naive_lag1h_test": {
            "naive_rmse": naive_test["rmse"],
            "naive_mae": naive_test["mae"],
            "naive_r2": naive_test["r2"],
            "rmse_improvement_pct": pct_improvement(naive_test["rmse"], mlr_test["rmse"]),
            "mae_improvement_pct": pct_improvement(naive_test["mae"], mlr_test["mae"]),
        },
        "residual_audit_train": audit,
        "coefficients_standardized": coef_table,
        "top_vif_train": top_vif,
    }
    return payload, artifacts, pipe


def plot_mlr_diagnostics(
    payload: dict[str, Any],
    artifacts: dict[str, np.ndarray],
    output_path: Path = DEFAULT_PLOT_PATH,
) -> Path:
    """Save a 2x2 OLS residual diagnostic plot (residuals vs fitted, hist, Q-Q, coefs)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    pred = artifacts["train_pred"]
    resid = artifacts["train_resid"]

    # Subsample scatter points if huge so PNG stays crisp and fast
    rng = np.random.default_rng(42)
    if len(resid) > 4000:
        idx = rng.choice(len(resid), size=4000, replace=False)
        pred_plot, resid_plot = pred[idx], resid[idx]
    else:
        pred_plot, resid_plot = pred, resid

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))

    # (a) Residuals vs Fitted
    axes[0, 0].scatter(pred_plot, resid_plot, s=8, alpha=0.25, color="#4C78A8", edgecolors="none")
    axes[0, 0].axhline(0.0, color="#E45756", linestyle="--", linewidth=1.5)
    axes[0, 0].set_title("Residuals vs. Fitted (Train Sample)")
    axes[0, 0].set_xlabel("Fitted Hourly kWh")
    axes[0, 0].set_ylabel("Residual (Actual - Fitted, kWh)")

    # (b) Residual Histogram + Normal overlay
    r_mean, r_std = float(resid.mean()), float(resid.std(ddof=1))
    axes[0, 1].hist(resid, bins=60, density=True, color="#4C78A8", alpha=0.75, edgecolor="white")
    xs = np.linspace(r_mean - 4 * r_std, r_mean + 4 * r_std, 200)
    axes[0, 1].plot(xs, stats.norm.pdf(xs, r_mean, r_std), color="#E45756", linewidth=2, label="Normal PDF")
    axes[0, 1].set_title(
        f"Residual Distribution (skew={payload['residual_audit_train']['skewness']}, "
        f"kurt={payload['residual_audit_train']['excess_kurtosis']})"
    )
    axes[0, 1].set_xlabel("Residual (kWh)")
    axes[0, 1].set_ylabel("Density")
    axes[0, 1].legend(loc="upper right")

    # (c) Normal Q-Q Plot
    stats.probplot(resid_plot, dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title("Normal Q-Q Plot (Train Residuals)")
    axes[1, 0].get_lines()[0].set_markersize(3)
    axes[1, 0].get_lines()[0].set_alpha(0.5)

    # (d) Top 12 standardized coefficients
    top_coefs = payload["coefficients_standardized"][:12]
    names = [r["feature"] for r in top_coefs]
    vals = [r["std_coef"] for r in top_coefs]
    colors = ["#4C78A8" if v >= 0 else "#E45756" for v in vals]
    y_pos = np.arange(len(names))
    axes[1, 1].barh(y_pos, vals, color=colors)
    axes[1, 1].set_yticks(y_pos, names)
    axes[1, 1].invert_yaxis()
    axes[1, 1].axvline(0.0, color="#333333", linewidth=0.9)
    axes[1, 1].set_title("Top 12 Standardized OLS Coefficients")
    axes[1, 1].set_xlabel("Standardized Slope (kWh per 1 SD)")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def run_phase6(
    features_path: Path = DEFAULT_FEATURES_PATH,
    output_json: Path | None = DEFAULT_OUTPUT_JSON,
    plot_path: Path | None = DEFAULT_PLOT_PATH,
) -> dict[str, Any]:
    """Load Phase 4 features, fit OLS on train, audit residuals, and save outputs."""
    df = pd.read_csv(features_path, parse_dates=["timestamp"], index_col="timestamp")
    train, val, test = chronological_split(df, train_frac=0.70, val_frac=0.15)
    payload, artifacts, _ = evaluate_mlr(train, val, test)

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if plot_path is not None:
        plot_mlr_diagnostics(payload, artifacts, output_path=plot_path)
    return payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Phase 6 MLR and OLS residual audit.")
    parser.add_argument("--features-path", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--plot-path", type=Path, default=DEFAULT_PLOT_PATH)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    payload = run_phase6(
        features_path=args.features_path,
        output_json=args.output_json,
        plot_path=args.plot_path,
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
