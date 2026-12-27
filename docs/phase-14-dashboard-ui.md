# Phase 14 — Dashboard UI

## 1. Plain-English Objective

Give PowerPulse a clean, interactive browser dashboard covering all 5 user questions (forecast, wastage check, next-hour risk, unmetered share, and ToU simulator) **without adding Node/npm build steps or extra Python frameworks**.

## 2. Files Changed & Code Flow

| File | Purpose |
| --- | --- |
| `src/powerpulse/api/static/index.html` | Single-file responsive dashboard (dark slate theme, inline SVG charts, zero external CDN dependencies). |
| `src/powerpulse/api/app.py` | Added `GET /` returning `FileResponse(static/index.html, media_type="text/html")`. |
| `tests/test_api.py` | Verified `GET /` route is registered and serves valid `text/html` containing `PowerPulse`. |
| `README.md` | Updated status line and Phase 14 roadmap state. |
| `docs/STUDY_INDEX.md` | Appended Phase 14 summary row. |
| `docs/phase-14-dashboard-ui.md` | This study guide. |

Launch locally:

```powershell
uvicorn powerpulse.api.app:app --reload --port 8000
# Open http://localhost:8000
```

## 3. Math & Theory -> Code Mapping

All model math remains cleanly inside the Python backend (`PowerPulsePredictor` and `tou_simulator.py`). The browser UI only maps API JSON values to responsive inline SVG polylines (`drawLineChart`, `drawTouSweep`) and progress bars:
- Hourly line chart scales linearly to `[0, 1.1 * max(y)]`.
- ToU sweep chart overlays dashed Flat cost vs solid ToU cost across `0%–50%` peak-shift scenarios.

## 4. Design Choices & Alternatives Rejected

- **FastAPI-served static HTML/CSS/vanilla JS over Streamlit:** Keeps one single server (`uvicorn`) and zero extra Python dependencies, plus gives full control over interactive `POST /api/v1/wastage` and `POST /api/v1/simulate/tou` requests.
- **FastAPI-served static UI over React/Vite:** Eliminates Node/npm toolchains, `node_modules/`, and CORS setup for local single-user deployment.
- **Inline SVG charts over CDN Chart.js/Plotly:** Works 100% offline with zero broken external script tags.

## 5. Real Dataset Quirks, Bugs Hit & Fixes

- No bugs hit in Phase 14; all 42 offline tests pass and the UI serves directly from `src/powerpulse/api/static/index.html`.
- Note: Interactive browser rendering was not auto-opened in this headless sandbox; open `http://localhost:8000` locally outside the sandbox to inspect visually.

## 6. Verification Evidence

```text
python -m pytest -v
-> 42 passed, 6 warnings in 32.64s
```

`GET /` confirmed registered in `app.routes`, returning `media_type="text/html"` pointing to the valid `index.html` asset.

## 7. Post-Exam Review & 3 Interview Q&As

**Q1: Why serve the dashboard from FastAPI at `/` instead of running a separate frontend server?**
A: Same-origin serving removes CORS configuration headaches, simplifies local startup to one command (`uvicorn`), and keeps deployment trivial (one container/process).

**Q2: Why use inline SVG instead of pulling a charting library from a CDN?**
A: Inline SVG keeps the page self-contained, fast, dependency-free, and fully functional in offline/air-gapped environments.

**Q3: Why keep business logic and tariff validation on the backend instead of duplicating it in JavaScript?**
A: Single source of truth. The browser sends user inputs to `POST /api/v1/simulate/tou` and displays backend-validated results so CLI, API, and UI can never drift out of sync.
