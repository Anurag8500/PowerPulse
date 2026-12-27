"""Phase 10: Logistic Regression for non-circular next-hour high-usage risk."""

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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from powerpulse.config import FIGURES_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from powerpulse.features.time_features import FEATURE_COLUMNS, TARGET_COL, chronological_split

DEFAULT_FEATURES_PATH = PROCESSED_DATA_DIR / "hourly_features.csv"
DEFAULT_OUTPUT_JSON = REPORTS_DIR / "phase10_risk.json"
DEFAULT_PLOT_PATH = FIGURES_DIR / "10_risk_roc_pr.png"
DEFAULT_QUANTILE = 0.90
DEFAULT_C_GRID = np.logspace(-3, 2, 11)


def classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute imbalance-aware binary classification metrics."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=np.float64)
    y_hat = (yp >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(yt, y_hat, labels=[0, 1]).ravel()
    has_both = len(np.unique(yt)) == 2
    return {
        "threshold": round(float(threshold), 4),
        "positive_rate_pct": round(float(yt.mean() * 100.0), 2),
        "roc_auc": round(float(roc_auc_score(yt, yp)), 4) if has_both else 0.5,
        "pr_auc": round(float(average_precision_score(yt, yp)), 4) if has_both else 0.0,
        "precision": round(float(precision_score(yt, y_hat, zero_division=0)), 4),
        "recall": round(float(recall_score(yt, y_hat, zero_division=0)), 4),
        "f1": round(float(f1_score(yt, y_hat, zero_division=0)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(yt, y_hat)), 4),
        "accuracy": round(float(accuracy_score(yt, y_hat)), 4),
        "brier_score": round(float(brier_score_loss(yt, yp)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def tune_f1_threshold(y_val: np.ndarray, y_prob_val: np.ndarray) -> float:
    """Pick probability threshold maximizing F1 strictly on validation data."""
    prec, rec, thresholds = precision_recall_curve(y_val, y_prob_val)
    if len(thresholds) == 0:
        return 0.5
    f1_scores = np.where(
        (prec[:-1] + rec[:-1]) > 0,
        2.0 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1]),
        0.0,
    )
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx])


def _fit_logreg_tscv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    class_weight: str | None,
    c_grid: np.ndarray = DEFAULT_C_GRID,
    n_splits: int = 5,
) -> tuple[Pipeline, float, float]:
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "logreg",
                LogisticRegression(
                    class_weight=class_weight,
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )
    search = GridSearchCV(
        estimator=pipe,
        param_grid={"logreg__C": c_grid},
        cv=TimeSeriesSplit(n_splits=n_splits),
        scoring="average_precision",
        n_jobs=1,
        refit=True,
    )
    search.fit(X_train, y_train)
    return (
        search.best_estimator_,
        float(search.best_params_["logreg__C"]),
        float(search.best_score_),
    )


def evaluate_risk_classifier(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: tuple[str, ...] = FEATURE_COLUMNS,
    target_col: str = TARGET_COL,
    quantile: float = DEFAULT_QUANTILE,
    n_splits: int = 5,
) -> tuple[dict[str, Any], dict[str, np.ndarray], Pipeline, float]:
    """Train non-circular Logistic Regression classifiers to predict next-hour high usage.

    Each row's features strictly reflect timestamps < t (Phase 4 guarantee), so
    predicting `y[t] > p90_train` uses zero contemporaneous sensor information.
    """
    cols = list(feature_cols)
    # Threshold fit strictly on training target distribution
    high_threshold_kwh = float(train[target_col].quantile(quantile))

    y_train = (train[target_col].to_numpy(dtype=np.float64) > high_threshold_kwh).astype(int)
    y_val = (val[target_col].to_numpy(dtype=np.float64) > high_threshold_kwh).astype(int)
    y_test = (test[target_col].to_numpy(dtype=np.float64) > high_threshold_kwh).astype(int)

    X_train = train[cols].to_numpy(dtype=np.float64)
    X_val = val[cols].to_numpy(dtype=np.float64)
    X_test = test[cols].to_numpy(dtype=np.float64)

    # Baselines on test
    majority_prob = np.zeros_like(y_test, dtype=np.float64)
    persistence_prob = (test["lag_1h"].to_numpy(dtype=np.float64) > high_threshold_kwh).astype(
        np.float64
    )

    # Balanced Logistic Regression (tuned via PR-AUC on TimeSeriesSplit)
    bal_pipe, bal_c, bal_cv_ap = _fit_logreg_tscv(
        X_train, y_train, class_weight="balanced", n_splits=n_splits
    )
    bal_val_prob = bal_pipe.predict_proba(X_val)[:, 1]
    bal_test_prob = bal_pipe.predict_proba(X_test)[:, 1]
    bal_opt_thr = tune_f1_threshold(y_val, bal_val_prob)

    # Unweighted Logistic Regression (for calibration / Brier score comparison)
    unw_pipe, unw_c, unw_cv_ap = _fit_logreg_tscv(
        X_train, y_train, class_weight=None, n_splits=n_splits
    )
    unw_val_prob = unw_pipe.predict_proba(X_val)[:, 1]
    unw_test_prob = unw_pipe.predict_proba(X_test)[:, 1]
    unw_opt_thr = tune_f1_threshold(y_val, unw_val_prob)

    coefs = bal_pipe.named_steps["logreg"].coef_[0]
    top_drivers = sorted(
        [
            {"feature": col, "log_odds_coef": round(float(c), 4)}
            for col, c in zip(cols, coefs, strict=True)
        ],
        key=lambda r: abs(r["log_odds_coef"]),
        reverse=True,
    )

    payload: dict[str, Any] = {
        "target_definition": f"{target_col} > train_p{int(quantile * 100)}",
        "high_usage_threshold_kwh": round(high_threshold_kwh, 4),
        "positive_rate_pct": {
            "train": round(float(y_train.mean() * 100.0), 2),
            "val": round(float(y_val.mean() * 100.0), 2),
            "test": round(float(y_test.mean() * 100.0), 2),
        },
        "baselines_test": {
            "majority_always_zero": classification_metrics(y_test, majority_prob, threshold=0.5),
            "persistence_lag1h_above_thr": classification_metrics(
                y_test, persistence_prob, threshold=0.5
            ),
        },
        "logreg_balanced": {
            "best_C": float(f"{bal_c:.6g}"),
            "best_cv_pr_auc": round(bal_cv_ap, 4),
            "val_default_05": classification_metrics(y_val, bal_val_prob, threshold=0.5),
            "test_default_05": classification_metrics(y_test, bal_test_prob, threshold=0.5),
            "val_tuned_f1_threshold": round(bal_opt_thr, 4),
            "test_tuned_f1": classification_metrics(y_test, bal_test_prob, threshold=bal_opt_thr),
        },
        "logreg_unweighted": {
            "best_C": float(f"{unw_c:.6g}"),
            "best_cv_pr_auc": round(unw_cv_ap, 4),
            "val_default_05": classification_metrics(y_val, unw_val_prob, threshold=0.5),
            "test_default_05": classification_metrics(y_test, unw_test_prob, threshold=0.5),
            "val_tuned_f1_threshold": round(unw_opt_thr, 4),
            "test_tuned_f1": classification_metrics(y_test, unw_test_prob, threshold=unw_opt_thr),
        },
        "top_log_odds_drivers_balanced": top_drivers[:10],
    }

    artifacts = {
        "y_test": y_test,
        "bal_test_prob": bal_test_prob,
        "unw_test_prob": unw_test_prob,
    }
    return payload, artifacts, unw_pipe, high_threshold_kwh


def plot_roc_and_pr(
    payload: dict[str, Any],
    artifacts: dict[str, np.ndarray],
    output_path: Path = DEFAULT_PLOT_PATH,
) -> Path:
    """Save 2-panel ROC and Precision-Recall curve plot on the test split."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    yt = artifacts["y_test"]
    bal_p = artifacts["bal_test_prob"]
    unw_p = artifacts["unw_test_prob"]
    prevalence = float(yt.mean())

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # (a) ROC curve
    fpr_b, tpr_b, _ = roc_curve(yt, bal_p)
    fpr_u, tpr_u, _ = roc_curve(yt, unw_p)
    auc_b = payload["logreg_balanced"]["test_default_05"]["roc_auc"]
    auc_u = payload["logreg_unweighted"]["test_default_05"]["roc_auc"]
    axes[0].plot(fpr_b, tpr_b, color="#4C78A8", linewidth=2, label=f"Balanced (AUC={auc_b:.3f})")
    axes[0].plot(
        fpr_u, tpr_u, color="#54A24B", linestyle="--", linewidth=1.8,
        label=f"Unweighted (AUC={auc_u:.3f})",
    )
    axes[0].plot([0, 1], [0, 1], color="#999999", linestyle=":", linewidth=1.2, label="Random (0.500)")
    axes[0].set_title("Test ROC Curve (Next-Hour High-Usage Risk)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right", fontsize=8.5)

    # (b) Precision-Recall curve
    prec_b, rec_b, _ = precision_recall_curve(yt, bal_p)
    prec_u, rec_u, _ = precision_recall_curve(yt, unw_p)
    ap_b = payload["logreg_balanced"]["test_default_05"]["pr_auc"]
    ap_u = payload["logreg_unweighted"]["test_default_05"]["pr_auc"]
    axes[1].plot(rec_b, prec_b, color="#4C78A8", linewidth=2, label=f"Balanced (AP={ap_b:.3f})")
    axes[1].plot(
        rec_u, prec_u, color="#54A24B", linestyle="--", linewidth=1.8,
        label=f"Unweighted (AP={ap_u:.3f})",
    )
    axes[1].axhline(
        prevalence, color="#E45756", linestyle=":", linewidth=1.2,
        label=f"Prevalence ({prevalence:.3f})",
    )
    axes[1].set_title("Test Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def run_phase10(
    features_path: Path = DEFAULT_FEATURES_PATH,
    output_json: Path | None = DEFAULT_OUTPUT_JSON,
    plot_path: Path | None = DEFAULT_PLOT_PATH,
) -> dict[str, Any]:
    """Load Phase 4 features, fit non-circular risk classifiers, and save outputs."""
    df = pd.read_csv(features_path, parse_dates=["timestamp"], index_col="timestamp")
    train, val, test = chronological_split(df, train_frac=0.70, val_frac=0.15)
    payload, artifacts, _, _ = evaluate_risk_classifier(train, val, test)

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if plot_path is not None:
        plot_roc_and_pr(payload, artifacts, output_path=plot_path)
    return payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Phase 10 Logistic Regression next-hour high-usage risk classifier."
    )
    parser.add_argument("--features-path", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--plot-path", type=Path, default=DEFAULT_PLOT_PATH)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    payload = run_phase10(
        features_path=args.features_path,
        output_json=args.output_json,
        plot_path=args.plot_path,
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
