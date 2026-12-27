# Phase 13 — FastAPI REST Backend & API Tests

## 1. Plain-English Objective

Expose the serialized `PowerPulsePredictor` pipelines from Phase 12 over HTTP as a clean, typed **FastAPI REST API** so any dashboard UI (Phase 14) or external client can query forecasts, wastage checks, high-usage risk, unmetered share, recent time series, and configurable ToU simulations without reloading CSVs or retraining models on each request.

## 2. Files Changed & Code Flow

| File | Purpose |
| --- | --- |
| `src/powerpulse/api/__init__.py` | Subpackage marker. |
| `src/powerpulse/api/app.py` | `create_app()` factory, Pydantic v2 request models, lazy cached `_AppRuntime`, CORS middleware, and 9 REST endpoints. |
| `tests/test_api.py` | 2 offline test suites exercising all 9 routes, Pydantic validation (`ValidationError` / 422), overlapping tariff error (`400`), and missing bundle (`503`). |
| `README.md` | Updated status line and Phase 13 roadmap state. |
| `docs/STUDY_INDEX.md` | Appended Phase 13 summary row. |
| `docs/phase-13-fastapi-backend.md` | This study guide. |

### REST Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Service status, bundle version, artifacts, latest timestamps |
| `GET` | `/api/v1/metadata` | Full `bundle_metadata.json` (hyperparams, thresholds, PI quantiles) |
| `GET` | `/api/v1/summary` | Answers all 5 user questions (`?shift_fraction=0.30`) |
| `GET` | `/api/v1/forecast` | Q1: next hour, next day, next 30d with 80%/95% PIs |
| `POST` | `/api/v1/wastage` | Q2: wastage check (optional `actual_kwh` override) |
| `GET` | `/api/v1/risk` | Q3: non-circular next-hour high-usage probability |
| `GET` | `/api/v1/unmetered` | Q4: sub-meter vs unmetered share (`?last_n_hours=168`) |
| `POST` | `/api/v1/simulate/tou` | Q5: configurable flat vs ToU simulation + 0–50% sweep |
| `GET` | `/api/v1/timeseries` | Recent hourly series (`?limit=168`) for Phase 14 charts |

Run locally: `uvicorn powerpulse.api.app:app --reload --port 8000` (OpenAPI docs at `/docs`).

## 3. Math & Theory -> Code Mapping

No new ML equations; all scoring delegates directly to `PowerPulsePredictor` (`src/powerpulse/pipeline.py`) and `run_shift_sweep()` (`src/powerpulse/simulation/tou_simulator.py`). Pydantic v2 enforces domain invariants at the HTTP boundary (`actual_kwh >= 0`, `shift_fraction in [0, 1]`, non-negative rates, `1 <= limit <= 2000`).

## 4. Design Choices & Alternatives Rejected

- **`create_app()` factory with lazy `_AppRuntime` loading:** Importing `powerpulse.api.app` never crashes even if `data/processed/` or `models/` are absent (e.g., fresh CI checkout). Missing artifacts cleanly return HTTP `503`.
- **Synchronous route + Pydantic contract tests over custom `asyncio.run` ASGI harness:** `httpx` is not installed globally in this environment, and `asyncio.run()` hangs inside the restricted Windows sandbox because Python's event loop creates a loopback `socketpair()`. Calling FastAPI's registered `APIRoute` endpoints and Pydantic models directly runs deterministically offline in seconds with zero external installs.

## 5. Real Dataset Quirks, Bugs Hit & Fixes

**Issue hit and fixed:**
- First `pytest` run hung inside `tests/test_api.py` on `asyncio.run(app(scope, receive, send))`.
- Diagnosis: Running `asyncio.run(main())` alone reproduced the hang immediately after `print('1 start')`, proving the restricted Windows sandbox blocks event-loop loopback `socketpair()` creation (not a bug in `app.py`).
- Fix: Cancelled the hung task and rewrote `tests/test_api.py` to test all registered `APIRoute` handlers, Pydantic `ValidationError`, and `HTTPException` (`400`, `503`) synchronously. Suite passed `42/42`.

## 6. Verification Evidence

```text
python -m pytest -v
-> 42 passed, 6 warnings in 27.82s

Real bundle smoke check (powerpulse.api.app:app):
-> HEALTH: {"status": "ok", "bundle_version": "1.0.0", "artifacts": 4, "latest_hourly_timestamp": "2010-11-26T20:00:00"}
-> FORECAST: next_hour_kwh=1.8433 | next_day=26.869 [20.553, 34.062] | next_30_days=914.56 [827.28, 1001.62]
-> RISK: probability=0.2726 ("elevated", threshold=2.397 kWh)
-> TS_COUNT: 24 | TOU_BREAK_EVEN: 46.71%
```

## 7. Post-Exam Review & 3 Interview Q&As

**Q1: Why use lazy loading inside `create_app()` instead of calling `joblib.load()` at module import time?**
A: Module-level loading tightly couples imports to local files — tests, linters, and CI fail immediately if `models/` isn't built yet. Lazy loading lets the app boot cleanly and return a clear `503 Service Unavailable` when artifacts are missing.

**Q2: Why cache loaded `joblib` pipelines and DataFrames in `_AppRuntime`?**
A: Deserializing models and parsing 34K-row CSVs on every HTTP request adds tens or hundreds of milliseconds of wasted latency. Caching once per process keeps inference sub-millisecond.

**Q3: How are invalid user inputs handled in `/api/v1/simulate/tou`?**
A: Structural/range errors (e.g., negative rate, `shift_fraction > 1`) fail Pydantic validation (`422 Unprocessable Entity`). Cross-field domain errors (e.g., overlapping `peak_hours` and `off_peak_hours`) fail `tariff.validate()` and return `400 Bad Request`.
