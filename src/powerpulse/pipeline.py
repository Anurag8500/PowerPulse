"""Phase 12: Serialized sklearn pipelines (joblib) and inference engine for all 5 user questions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from powerpulse.config import MODELS_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from powerpulse.features.time_features import FEATURE_COLUMNS, TARGET_COL, chronological_split
from powerpulse.models.anomaly import (
    DEFAULT_MAD_THRESHOLD,
    DEFAULT_RIDGE_ALPHA,
    DEFAULT_Z_THRESHOLD,
    ResidualThresholdParams,
    fit_residual_thresholds,
    score_residuals,
)
from powerpulse.models.daily_monthly import (
    DAILY_FEATURE_COLUMNS,
    DAILY_TARGET_COL,
    MONTHLY_FEATURE_COLUMNS,
    MONTHLY_TARGET_COL,
    build_daily_features,
)
from powerpulse.simulation.tou_simulator import TariffConfig, simulate_tou_savings

DEFAULT_HOURLY_PATH = PROCESSED_DATA_DIR / "hourly_power.csv"
DEFAULT_FEATURES_PATH = PROCESSED_DATA_DIR / "hourly_features.csv"
DEFAULT_DAILY_PATH = PROCESSED_DATA_DIR / "daily_power.csv"
DEFAULT_MANIFEST_PATH = REPORTS_DIR / "phase12_bundle_manifest.json"


def _pi_quantiles(cal_residuals: np.ndarray) -> dict[str, dict[str, float]]:
    return {
        "pi_80": {
            "q_low": round(float(np.quantile(cal_residuals, 0.10)), 4),
            "q_high": round(float(np.quantile(cal_residuals, 0.90)), 4),
        },
        "pi_95": {
            "q_low": round(float(np.quantile(cal_residuals, 0.025)), 4),
            "q_high": round(float(np.quantile(cal_residuals, 0.975)), 4),
        },
    }


def _tune_ridge(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_splits: int = 5,
) -> tuple[Pipeline, float]:
    pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(fit_intercept=True))])
    search = GridSearchCV(
        pipe,
        {"ridge__alpha": np.logspace(-2, 4, 25)},
        cv=TimeSeriesSplit(n_splits=n_splits),
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
        refit=True,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, float(search.best_params_["ridge__alpha"])


def _tune_logreg_unweighted(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_splits: int = 5,
) -> tuple[Pipeline, float]:
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("logreg", LogisticRegression(class_weight=None, max_iter=1000, random_state=42)),
        ]
    )
    search = GridSearchCV(
        pipe,
        {"logreg__C": np.logspace(-3, 2, 11)},
        cv=TimeSeriesSplit(n_splits=n_splits),
        scoring="average_precision",
        n_jobs=1,
        refit=True,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, float(search.best_params_["logreg__C"])


def train_and_save_bundle(
    features_path: Path = DEFAULT_FEATURES_PATH,
    daily_path: Path = DEFAULT_DAILY_PATH,
    models_dir: Path = MODELS_DIR,
    manifest_out: Path | None = DEFAULT_MANIFEST_PATH,
    hourly_ridge_alpha: float = DEFAULT_RIDGE_ALPHA,
    n_splits: int = 5,
) -> dict[str, Any]:
    """Fit all PowerPulse sklearn pipelines strictly on train and persist via joblib."""
    models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Hourly Ridge + train-only anomaly thresholds + calibrated unweighted Logistic risk
    hourly_feats = pd.read_csv(features_path, parse_dates=["timestamp"], index_col="timestamp")
    h_train, _, _ = chronological_split(hourly_feats, train_frac=0.70, val_frac=0.15)
    h_cols = list(FEATURE_COLUMNS)
    X_ht = h_train[h_cols].to_numpy(dtype=np.float64)
    y_ht = h_train[TARGET_COL].to_numpy(dtype=np.float64)

    hourly_ridge = Pipeline(
        [("scaler", StandardScaler()), ("ridge", Ridge(alpha=hourly_ridge_alpha, fit_intercept=True))]
    )
    hourly_ridge.fit(X_ht, y_ht)

    h_train_resid = y_ht - hourly_ridge.predict(X_ht)
    anomaly_params = fit_residual_thresholds(
        h_train_resid,
        z_threshold=DEFAULT_Z_THRESHOLD,
        mad_threshold=DEFAULT_MAD_THRESHOLD,
    )

    high_thr_kwh = float(h_train[TARGET_COL].quantile(0.90))
    y_risk_train = (y_ht > high_thr_kwh).astype(int)
    risk_logreg, risk_c = _tune_logreg_unweighted(X_ht, y_risk_train, n_splits=n_splits)

    # 2. Daily & Rolling 30-Day Ridge + validation-calibrated empirical PI quantiles
    daily_df = pd.read_csv(daily_path, parse_dates=["timestamp"], index_col="timestamp")
    d_feats = build_daily_features(daily_df, dropna=True)
    d_train, d_val, _ = chronological_split(d_feats, train_frac=0.70, val_frac=0.15)

    d_cols = list(DAILY_FEATURE_COLUMNS)
    daily_ridge, daily_alpha = _tune_ridge(
        d_train[d_cols].to_numpy(dtype=np.float64),
        d_train[DAILY_TARGET_COL].to_numpy(dtype=np.float64),
        n_splits=n_splits,
    )
    d_val_resid = (
        d_val[DAILY_TARGET_COL].to_numpy(dtype=np.float64)
        - daily_ridge.predict(d_val[d_cols].to_numpy(dtype=np.float64))
    )

    m_cols = list(MONTHLY_FEATURE_COLUMNS)
    monthly_ridge, monthly_alpha = _tune_ridge(
        d_train[m_cols].to_numpy(dtype=np.float64),
        d_train[MONTHLY_TARGET_COL].to_numpy(dtype=np.float64),
        n_splits=n_splits,
    )
    m_val_resid = (
        d_val[MONTHLY_TARGET_COL].to_numpy(dtype=np.float64)
        - monthly_ridge.predict(d_val[m_cols].to_numpy(dtype=np.float64))
    )

    # Save joblib pipelines
    joblib.dump(hourly_ridge, models_dir / "hourly_ridge.joblib")
    joblib.dump(daily_ridge, models_dir / "daily_ridge.joblib")
    joblib.dump(monthly_ridge, models_dir / "monthly_ridge.joblib")
    joblib.dump(risk_logreg, models_dir / "risk_logreg.joblib")

    metadata: dict[str, Any] = {
        "bundle_version": "1.0.0",
        "artifacts": [
            "hourly_ridge.joblib",
            "daily_ridge.joblib",
            "monthly_ridge.joblib",
            "risk_logreg.joblib",
        ],
        "hourly_features": h_cols,
        "daily_features": d_cols,
        "monthly_features": m_cols,
        "hyperparams": {
            "hourly_ridge_alpha": hourly_ridge_alpha,
            "daily_ridge_alpha": float(f"{daily_alpha:.6g}"),
            "monthly_ridge_alpha": float(f"{monthly_alpha:.6g}"),
            "risk_logreg_C": float(f"{risk_c:.6g}"),
        },
        "train_ranges": {
            "hourly_start": h_train.index.min().isoformat(),
            "hourly_end": h_train.index.max().isoformat(),
            "hourly_rows": int(len(h_train)),
            "daily_start": d_train.index.min().isoformat(),
            "daily_end": d_train.index.max().isoformat(),
            "daily_rows": int(len(d_train)),
        },
        "anomaly_thresholds": anomaly_params.to_dict(),
        "high_usage_threshold_kwh": round(high_thr_kwh, 4),
        "daily_pi_quantiles": _pi_quantiles(d_val_resid),
        "monthly_pi_quantiles": _pi_quantiles(m_val_resid),
    }
    meta_path = models_dir / "bundle_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    if manifest_out is not None:
        manifest_out.parent.mkdir(parents=True, exist_ok=True)
        manifest_out.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


class PowerPulsePredictor:
    """Loaded joblib bundle answering all 5 PowerPulse user questions."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = models_dir
        meta_path = models_dir / "bundle_metadata.json"
        if not meta_path.is_file():
            raise FileNotFoundError(
                f"Model bundle not found at {models_dir}. Run `python -m powerpulse.cli train`."
            )
        self.metadata: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        self.hourly_ridge: Pipeline = joblib.load(models_dir / "hourly_ridge.joblib")
        self.daily_ridge: Pipeline = joblib.load(models_dir / "daily_ridge.joblib")
        self.monthly_ridge: Pipeline = joblib.load(models_dir / "monthly_ridge.joblib")
        self.risk_logreg: Pipeline = joblib.load(models_dir / "risk_logreg.joblib")

        t = self.metadata["anomaly_thresholds"]
        self.anomaly_params = ResidualThresholdParams(
            mean=t["mean"],
            std=t["std"],
            median=t["median"],
            mad=t["mad"],
            z_threshold=t["z_threshold"],
            mad_threshold=t["mad_threshold"],
            z_cutoff_kwh=t["z_cutoff_kwh"],
            mad_cutoff_kwh=t["mad_cutoff_kwh"],
        )

    def forecast_next(
        self,
        hourly_row: pd.Series,
        daily_row: pd.Series,
    ) -> dict[str, Any]:
        """Q1: Forecast next-hour, next-day, and next-30-day kWh with prediction intervals."""
        X_h = np.array([[float(hourly_row[c]) for c in self.metadata["hourly_features"]]])
        X_d = np.array([[float(daily_row[c]) for c in self.metadata["daily_features"]]])
        X_m = np.array([[float(daily_row[c]) for c in self.metadata["monthly_features"]]])

        h_pred = float(max(0.0, self.hourly_ridge.predict(X_h)[0]))
        d_pred = float(max(0.0, self.daily_ridge.predict(X_d)[0]))
        m_pred = float(max(0.0, self.monthly_ridge.predict(X_m)[0]))

        dq = self.metadata["daily_pi_quantiles"]
        mq = self.metadata["monthly_pi_quantiles"]

        return {
            "next_hour_kwh": round(h_pred, 4),
            "next_day": {
                "point_kwh": round(d_pred, 3),
                "pi_80_kwh": [
                    round(max(0.0, d_pred + dq["pi_80"]["q_low"]), 3),
                    round(max(0.0, d_pred + dq["pi_80"]["q_high"]), 3),
                ],
                "pi_95_kwh": [
                    round(max(0.0, d_pred + dq["pi_95"]["q_low"]), 3),
                    round(max(0.0, d_pred + dq["pi_95"]["q_high"]), 3),
                ],
            },
            "next_30_days": {
                "point_kwh": round(m_pred, 2),
                "pi_80_kwh": [
                    round(max(0.0, m_pred + mq["pi_80"]["q_low"]), 2),
                    round(max(0.0, m_pred + mq["pi_80"]["q_high"]), 2),
                ],
                "pi_95_kwh": [
                    round(max(0.0, m_pred + mq["pi_95"]["q_low"]), 2),
                    round(max(0.0, m_pred + mq["pi_95"]["q_high"]), 2),
                ],
            },
        }

    def check_wastage(self, hourly_row: pd.Series, actual_kwh: float | None = None) -> dict[str, Any]:
        """Q2: Check whether an hour exhibits abnormal excess usage relative to expectation."""
        X_h = np.array([[float(hourly_row[c]) for c in self.metadata["hourly_features"]]])
        expected_kwh = float(max(0.0, self.hourly_ridge.predict(X_h)[0]))
        actual = float(hourly_row[TARGET_COL]) if actual_kwh is None else float(actual_kwh)
        residual = actual - expected_kwh
        scored = score_residuals(np.array([residual]), self.anomaly_params).iloc[0]
        return {
            "actual_kwh": round(actual, 4),
            "expected_kwh": round(expected_kwh, 4),
            "residual_kwh": round(residual, 4),
            "z_score": round(float(scored["z_score"]), 3),
            "mad_score": round(float(scored["mad_score"]), 3),
            "is_wastage_z": bool(scored["is_wastage_z"]),
            "is_wastage_mad": bool(scored["is_wastage_mad"]),
            "mad_cutoff_kwh": self.anomaly_params.mad_cutoff_kwh,
        }

    def predict_high_usage_risk(self, hourly_row: pd.Series) -> dict[str, Any]:
        """Q3: Non-circular probability of next-hour high usage (> train_p90)."""
        X_h = np.array([[float(hourly_row[c]) for c in self.metadata["hourly_features"]]])
        prob = float(self.risk_logreg.predict_proba(X_h)[0, 1])
        thr = float(self.metadata["high_usage_threshold_kwh"])
        level = "high" if prob >= 0.5 else ("elevated" if prob >= 0.25 else "low")
        return {
            "high_usage_threshold_kwh": thr,
            "probability": round(prob, 4),
            "risk_level": level,
        }

    def summarize_unmetered(self, hourly_df: pd.DataFrame, last_n_hours: int = 168) -> dict[str, Any]:
        """Q4: Energy breakdown between the 3 sub-meters and unmetered load."""
        cols = ["sub_metering_1_wh", "sub_metering_2_wh", "sub_metering_3_wh", "unmetered_wh"]
        valid = hourly_df[cols].dropna()
        window = valid.tail(last_n_hours) if last_n_hours > 0 else valid
        totals = {c: float(window[c].sum()) for c in cols}
        grand = sum(totals.values())
        return {
            "hours_analyzed": int(len(window)),
            "total_kwh": round(grand / 1000.0, 2),
            "shares_pct": {
                c: round(totals[c] / grand * 100.0, 2) if grand > 0 else 0.0 for c in cols
            },
        }

    def simulate_tou(
        self,
        hourly_df: pd.DataFrame,
        tariff: TariffConfig | None = None,
        shift_fraction: float = 0.30,
    ) -> dict[str, Any]:
        """Q5: Flat vs Time-of-Use peak-shaving savings simulation."""
        return simulate_tou_savings(hourly_df, tariff=tariff, shift_fraction=shift_fraction)

    def answer_all_questions(
        self,
        hourly_df: pd.DataFrame,
        hourly_features_df: pd.DataFrame,
        daily_df: pd.DataFrame,
        shift_fraction: float = 0.30,
        tariff: TariffConfig | None = None,
    ) -> dict[str, Any]:
        """Return structured answers to all 5 PowerPulse user questions."""
        d_feats = build_daily_features(daily_df, dropna=False)
        req_daily_cols = list(
            dict.fromkeys(list(DAILY_FEATURE_COLUMNS) + list(MONTHLY_FEATURE_COLUMNS))
        )
        d_valid = d_feats[req_daily_cols].dropna()

        latest_h_ts = hourly_features_df.index[-1]
        latest_h_row = hourly_features_df.iloc[-1]
        latest_d_ts = d_valid.index[-1]
        latest_d_row = d_valid.iloc[-1]

        return {
            "as_of": {
                "latest_hourly_timestamp": latest_h_ts.isoformat(),
                "latest_daily_timestamp": latest_d_ts.isoformat(),
            },
            "q1_forecast": self.forecast_next(latest_h_row, latest_d_row),
            "q2_wastage": self.check_wastage(latest_h_row),
            "q3_high_usage_risk": self.predict_high_usage_risk(latest_h_row),
            "q4_unmetered_last_7d": self.summarize_unmetered(hourly_df, last_n_hours=168),
            "q5_tou_savings": self.simulate_tou(
                hourly_df, tariff=tariff, shift_fraction=shift_fraction
            ),
        }
