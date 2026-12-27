"""Phase 13: FastAPI REST backend serving the PowerPulse joblib pipelines."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from powerpulse.config import MODELS_DIR
from powerpulse.models.daily_monthly import (
    DAILY_FEATURE_COLUMNS,
    MONTHLY_FEATURE_COLUMNS,
    build_daily_features,
)
from powerpulse.pipeline import (
    DEFAULT_DAILY_PATH,
    DEFAULT_FEATURES_PATH,
    DEFAULT_HOURLY_PATH,
    PowerPulsePredictor,
)
from powerpulse.simulation.tou_simulator import TariffConfig, run_shift_sweep


class WastageCheckRequest(BaseModel):
    """Optional override to test a hypothetical latest-hour consumption value."""

    actual_kwh: float | None = Field(default=None, ge=0.0, le=50.0)


class TouSimulationRequest(BaseModel):
    """Configurable flat and Time-of-Use tariff simulation request."""

    currency: str = Field(default="USD", min_length=1, max_length=8)
    flat_rate_per_kwh: float = Field(default=0.18, ge=0.0)
    off_peak_rate_per_kwh: float = Field(default=0.12, ge=0.0)
    mid_peak_rate_per_kwh: float = Field(default=0.18, ge=0.0)
    peak_rate_per_kwh: float = Field(default=0.32, ge=0.0)
    peak_hours: list[int] = Field(default_factory=lambda: [17, 18, 19, 20, 21])
    off_peak_hours: list[int] = Field(
        default_factory=lambda: [0, 1, 2, 3, 4, 5, 6, 22, 23]
    )
    shift_fraction: float = Field(default=0.30, ge=0.0, le=1.0)


class _AppRuntime:
    """Lazy cache for serialized model bundle and processed DataFrames."""

    def __init__(
        self,
        models_dir: Path,
        hourly_path: Path,
        features_path: Path,
        daily_path: Path,
    ) -> None:
        self.models_dir = models_dir
        self.hourly_path = hourly_path
        self.features_path = features_path
        self.daily_path = daily_path
        self._predictor: PowerPulsePredictor | None = None
        self._hourly_df: pd.DataFrame | None = None
        self._features_df: pd.DataFrame | None = None
        self._daily_df: pd.DataFrame | None = None

    def load(
        self,
    ) -> tuple[PowerPulsePredictor, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        try:
            if self._predictor is None:
                self._predictor = PowerPulsePredictor(models_dir=self.models_dir)
            if self._hourly_df is None:
                if not self.hourly_path.is_file():
                    raise FileNotFoundError(f"Missing processed hourly CSV: {self.hourly_path}")
                self._hourly_df = pd.read_csv(
                    self.hourly_path, parse_dates=["timestamp"], index_col="timestamp"
                )
            if self._features_df is None:
                if not self.features_path.is_file():
                    raise FileNotFoundError(f"Missing features CSV: {self.features_path}")
                self._features_df = pd.read_csv(
                    self.features_path, parse_dates=["timestamp"], index_col="timestamp"
                )
            if self._daily_df is None:
                if not self.daily_path.is_file():
                    raise FileNotFoundError(f"Missing daily CSV: {self.daily_path}")
                self._daily_df = pd.read_csv(
                    self.daily_path, parse_dates=["timestamp"], index_col="timestamp"
                )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return self._predictor, self._hourly_df, self._features_df, self._daily_df


DEFAULT_DASHBOARD_PATH = Path(__file__).resolve().parent / "static" / "index.html"


def create_app(
    models_dir: Path = MODELS_DIR,
    hourly_path: Path = DEFAULT_HOURLY_PATH,
    features_path: Path = DEFAULT_FEATURES_PATH,
    daily_path: Path = DEFAULT_DAILY_PATH,
) -> FastAPI:
    """Create a configured PowerPulse FastAPI application."""
    runtime = _AppRuntime(models_dir, hourly_path, features_path, daily_path)

    app = FastAPI(
        title="PowerPulse API",
        version="0.1.0",
        description=(
            "Electricity consumption forecasting, residual wastage detection, "
            "next-hour high-usage risk, and Time-of-Use savings analysis."
        ),
    )

    # Local dev CORS for Phase 14 dashboard
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        if not DEFAULT_DASHBOARD_PATH.is_file():
            raise HTTPException(status_code=404, detail="Dashboard UI file not found.")
        return FileResponse(DEFAULT_DASHBOARD_PATH, media_type="text/html")

    @app.get("/health")
    def health() -> dict[str, Any]:
        predictor, _, features_df, daily_df = runtime.load()
        return {
            "status": "ok",
            "bundle_version": predictor.metadata["bundle_version"],
            "artifacts": predictor.metadata["artifacts"],
            "latest_hourly_timestamp": features_df.index[-1].isoformat(),
            "latest_daily_timestamp": daily_df.index[-1].isoformat(),
        }

    @app.get("/api/v1/metadata")
    def get_metadata() -> dict[str, Any]:
        predictor, _, _, _ = runtime.load()
        return predictor.metadata

    @app.get("/api/v1/summary")
    def get_summary(
        shift_fraction: float = Query(default=0.30, ge=0.0, le=1.0),
    ) -> dict[str, Any]:
        predictor, hourly_df, features_df, daily_df = runtime.load()
        return predictor.answer_all_questions(
            hourly_df=hourly_df,
            hourly_features_df=features_df,
            daily_df=daily_df,
            shift_fraction=shift_fraction,
        )

    @app.get("/api/v1/forecast")
    def get_forecast() -> dict[str, Any]:
        predictor, _, features_df, daily_df = runtime.load()
        d_feats = build_daily_features(daily_df, dropna=False)
        req_daily_cols = list(
            dict.fromkeys(list(DAILY_FEATURE_COLUMNS) + list(MONTHLY_FEATURE_COLUMNS))
        )
        d_valid = d_feats[req_daily_cols].dropna()
        return {
            "as_of_hourly": features_df.index[-1].isoformat(),
            "as_of_daily": d_valid.index[-1].isoformat(),
            **predictor.forecast_next(features_df.iloc[-1], d_valid.iloc[-1]),
        }

    @app.post("/api/v1/wastage")
    def check_wastage(req: WastageCheckRequest) -> dict[str, Any]:
        predictor, _, features_df, _ = runtime.load()
        return {
            "as_of": features_df.index[-1].isoformat(),
            **predictor.check_wastage(features_df.iloc[-1], actual_kwh=req.actual_kwh),
        }

    @app.get("/api/v1/risk")
    def get_risk() -> dict[str, Any]:
        predictor, _, features_df, _ = runtime.load()
        return {
            "as_of": features_df.index[-1].isoformat(),
            **predictor.predict_high_usage_risk(features_df.iloc[-1]),
        }

    @app.get("/api/v1/unmetered")
    def get_unmetered(
        last_n_hours: int = Query(default=168, ge=1, le=50000),
    ) -> dict[str, Any]:
        predictor, hourly_df, _, _ = runtime.load()
        return predictor.summarize_unmetered(hourly_df, last_n_hours=last_n_hours)

    @app.post("/api/v1/simulate/tou")
    def simulate_tou(req: TouSimulationRequest) -> dict[str, Any]:
        predictor, hourly_df, _, _ = runtime.load()
        tariff = TariffConfig(
            currency=req.currency,
            flat_rate_per_kwh=req.flat_rate_per_kwh,
            off_peak_rate_per_kwh=req.off_peak_rate_per_kwh,
            mid_peak_rate_per_kwh=req.mid_peak_rate_per_kwh,
            peak_rate_per_kwh=req.peak_rate_per_kwh,
            peak_hours=tuple(req.peak_hours),
            off_peak_hours=tuple(req.off_peak_hours),
        )
        try:
            tariff.validate()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        selected = predictor.simulate_tou(
            hourly_df, tariff=tariff, shift_fraction=req.shift_fraction
        )
        sweep = run_shift_sweep(hourly_df, tariff=tariff)
        return {"selected": selected, "sweep": sweep["sweep"]}

    @app.get("/api/v1/timeseries")
    def get_timeseries(
        limit: int = Query(default=168, ge=1, le=2000),
    ) -> dict[str, Any]:
        _, hourly_df, _, _ = runtime.load()
        cols = [
            "global_active_kwh",
            "sub_metering_1_wh",
            "sub_metering_2_wh",
            "sub_metering_3_wh",
            "unmetered_wh",
        ]
        sub = hourly_df[[c for c in cols if c in hourly_df.columns]].dropna().tail(limit)
        records = [
            {
                "timestamp": ts.isoformat(),
                **{c: round(float(row[c]), 4) for c in sub.columns},
            }
            for ts, row in sub.iterrows()
        ]
        return {"count": len(records), "points": records}

    return app


app = create_app()
