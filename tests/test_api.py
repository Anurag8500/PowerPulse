"""Offline unit tests for Phase 13 FastAPI routes, Pydantic schemas, and error handling.

Calls FastAPI's registered route handlers and Pydantic models directly (synchronous,
no loopback socketpair required), so tests pass deterministically in restricted sandboxes
and offline CI without requiring `httpx`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException
from fastapi.routing import APIRoute
from pydantic import ValidationError

from powerpulse.api.app import TouSimulationRequest, WastageCheckRequest, create_app
from powerpulse.features.time_features import FEATURE_COLUMNS, TARGET_COL
from powerpulse.pipeline import train_and_save_bundle


def _route_map(app: Any) -> dict[tuple[str, str], Any]:
    mapping: dict[tuple[str, str], Any] = {}
    for route in app.routes:
        if isinstance(route, APIRoute):
            for method in route.methods:
                mapping[(method.upper(), route.path)] = route.endpoint
    return mapping


def _build_offline_app(tmp_path: Path) -> Any:
    rng = np.random.default_rng(13)
    n_hours = 480
    h_idx = pd.date_range("2007-01-01", periods=n_hours, freq="h", name="timestamp")
    feat_data = {col: rng.normal(0.0, 1.0, size=n_hours) for col in FEATURE_COLUMNS}
    feat_data[TARGET_COL] = np.clip(
        1.1 + 0.6 * feat_data["lag_1h"] + rng.normal(0, 0.2, n_hours), 0.1, 8.0
    )
    feats_df = pd.DataFrame(feat_data, index=h_idx)
    hourly_df = pd.DataFrame(
        {
            "global_active_kwh": feat_data[TARGET_COL],
            "is_valid_hour": True,
            "sub_metering_1_wh": 60.0,
            "sub_metering_2_wh": 80.0,
            "sub_metering_3_wh": 300.0,
            "unmetered_wh": 560.0,
        },
        index=h_idx,
    )
    n_days = 400
    d_idx = pd.date_range("2007-01-01", periods=n_days, freq="D", name="timestamp")
    daily_df = pd.DataFrame(
        {"global_active_kwh": np.clip(25.0 + rng.normal(0, 3.0, n_days), 5.0, 60.0)},
        index=d_idx,
    )

    h_path = tmp_path / "hourly.csv"
    f_path = tmp_path / "features.csv"
    d_path = tmp_path / "daily.csv"
    models_dir = tmp_path / "models"
    hourly_df.to_csv(h_path)
    feats_df.to_csv(f_path)
    daily_df.to_csv(d_path)
    train_and_save_bundle(f_path, d_path, models_dir=models_dir, manifest_out=None, n_splits=3)
    return create_app(
        models_dir=models_dir, hourly_path=h_path, features_path=f_path, daily_path=d_path
    )


def test_all_api_routes_registered_and_happy_path(tmp_path: Path) -> None:
    app = _build_offline_app(tmp_path)
    routes = _route_map(app)

    expected = {
        ("GET", "/"),
        ("GET", "/health"),
        ("GET", "/api/v1/metadata"),
        ("GET", "/api/v1/summary"),
        ("GET", "/api/v1/forecast"),
        ("POST", "/api/v1/wastage"),
        ("GET", "/api/v1/risk"),
        ("GET", "/api/v1/unmetered"),
        ("POST", "/api/v1/simulate/tou"),
        ("GET", "/api/v1/timeseries"),
    }
    assert expected.issubset(routes.keys())

    ui = routes[("GET", "/")]()
    assert ui.media_type == "text/html"
    assert Path(ui.path).is_file()
    assert "PowerPulse" in Path(ui.path).read_text(encoding="utf-8")

    health = routes[("GET", "/health")]()
    assert health["status"] == "ok"
    assert len(health["artifacts"]) == 4

    meta = routes[("GET", "/api/v1/metadata")]()
    assert "anomaly_thresholds" in meta

    summary = routes[("GET", "/api/v1/summary")](shift_fraction=0.25)
    for key in (
        "q1_forecast",
        "q2_wastage",
        "q3_high_usage_risk",
        "q4_unmetered_last_7d",
        "q5_tou_savings",
    ):
        assert key in summary

    forecast = routes[("GET", "/api/v1/forecast")]()
    assert forecast["next_hour_kwh"] >= 0.0

    wastage = routes[("POST", "/api/v1/wastage")](WastageCheckRequest(actual_kwh=9.5))
    assert wastage["is_wastage_mad"] is True

    risk = routes[("GET", "/api/v1/risk")]()
    assert 0.0 <= risk["probability"] <= 1.0

    unm = routes[("GET", "/api/v1/unmetered")](last_n_hours=48)
    assert unm["hours_analyzed"] == 48
    assert sum(unm["shares_pct"].values()) == pytest.approx(100.0, abs=0.1)

    tou = routes[("POST", "/api/v1/simulate/tou")](TouSimulationRequest(shift_fraction=0.4))
    assert tou["selected"]["shift_pct"] == pytest.approx(40.0)
    assert len(tou["sweep"]) == 6

    ts = routes[("GET", "/api/v1/timeseries")](limit=24)
    assert ts["count"] == 24


def test_api_validation_and_missing_bundle(tmp_path: Path) -> None:
    app = _build_offline_app(tmp_path)
    routes = _route_map(app)

    # Overlapping peak & off-peak hours -> HTTP 400
    with pytest.raises(HTTPException) as exc_info:
        routes[("POST", "/api/v1/simulate/tou")](
            TouSimulationRequest(peak_hours=[18, 19], off_peak_hours=[19, 20])
        )
    assert exc_info.value.status_code == 400
    assert "overlap" in exc_info.value.detail

    # Negative rate -> Pydantic ValidationError (HTTP 422 in FastAPI)
    with pytest.raises(ValidationError):
        TouSimulationRequest(flat_rate_per_kwh=-0.1)

    # Missing model bundle -> HTTP 503
    missing_app = create_app(models_dir=tmp_path / "nope")
    missing_routes = _route_map(missing_app)
    with pytest.raises(HTTPException) as exc_503:
        missing_routes[("GET", "/health")]()
    assert exc_503.value.status_code == 503
    assert "Model bundle not found" in exc_503.value.detail
