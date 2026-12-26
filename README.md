# PowerPulse

Electricity consumption forecasting, residual-based wastage/anomaly detection, and Time-of-Use (ToU) peak-shaving savings analysis built on the **UCI Individual Household Electric Power Consumption** dataset (2,075,259 1-minute readings).

> **Status:** Phases 0–8 complete (through Daily & rolling 30-day monthly Ridge forecasters with empirical prediction intervals). Daily RMSE `5.44 kWh` (+10.33% vs Naive); 30-day RMSE `97.06 kWh` (+27.52% vs Naive). Ready for Phase 9.

## Questions PowerPulse Will Answer

1. How much electricity will this household use next hour, tomorrow, and over the next 30 days (with prediction intervals)?
2. Which hours show abnormal usage or potential wastage relative to expected demand?
3. What is the probability that the next hour (`t+1`) will be a high-usage or anomalous hour, using only information available at time `t`?
4. How much of the total active energy is unmetered (`unmetered_wh`) versus the three sub-meters?
5. How much money can be saved by shifting peak-hour load under configurable flat and Time-of-Use (ToU) tariffs?

## Quickstart

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
pytest
```

Automated tests run completely offline using `tests/fixtures/synthetic_household_power.txt` (180 synthetic 1-minute rows formatted to mirror the raw UCI semicolon-delimited file).

## Project Structure

```text
Powerpulse/
├── data/
│   ├── raw/          # Local UCI download (gitignored)
│   └── processed/    # Cleaned/resampled datasets (gitignored)
├── docs/             # Phase study guides and STUDY_INDEX.md
├── models/           # Serialized sklearn pipelines (gitignored)
├── reports/figures/  # Saved EDA and evaluation plots
├── src/powerpulse/   # Modular Python source package
│   ├── config.py     # Shared paths, UCI metadata, and raw schema constants
│   ├── data/         # Ingestion, validation, cleaning, resampling (Phases 1–2)
│   ├── features/     # Leak-free lag, rolling, and cyclical features (Phase 4)
│   ├── models/       # Forecasting, anomaly, and risk models (Phases 5–10)
│   └── simulation/   # Flat & ToU peak-shaving simulator (Phase 11)
└── tests/
    ├── fixtures/     # Offline synthetic raw UCI-format fixture
    └── test_scaffold.py
```

## Roadmap

| Phase | Scope | Status |
| --- | --- | --- |
| 0 | Repo scaffold, `.gitignore`, packaging, README, offline fixture, study index | Done |
| 1 | Dataset download/load script + raw audit | Done |
| 2 | Cleaning, validation & resampling (1-min to hourly/daily, kW to kWh, `unmetered_wh`) | Done |
| 3 | EDA + saved plots + multicollinearity/VIF analysis | Done |
| 4 | Chronological split + leak-free lag/rolling/cyclical features | Done |
| 5 | Naive persistence baseline + Simple Linear Regression | Done |
| 6 | Multiple Linear Regression + OLS residual assumption audit | Done |
| 7 | Ridge Regression (`RidgeCV` + `TimeSeriesSplit`) + shrinkage comparison | Done |
| 8 | Daily & rolling 30-day monthly forecaster with prediction intervals | Done |
| 9 | Residual-based wastage/anomaly detection (training-only thresholds) | Planned |
| 10 | Logistic Regression for next-hour (`t+1`) high-usage/anomaly risk | Planned |
| 11 | Configurable flat & Time-of-Use peak-shaving savings simulator | Planned |
| 12 | Serialized `sklearn` pipelines (`joblib`) + inference CLI | Planned |
| 13 | FastAPI REST backend + API tests | Planned |
| 14 | Dashboard UI | Planned |
| 15 | End-to-end pytest, GitHub Actions CI, polished README with real metrics | Planned |

## Time-Series & ML Integrity Rules

- **Chronological splits only** — no random shuffling across time.
- **Train-only fitting** — imputers, scalers, encoders, and anomaly thresholds are fit exclusively on training data.
- **Shifted features** — lag and rolling features at row `t` only see timestamps `< t`.
- **Non-circular risk target** — Logistic Regression predicts `t+1` high-usage/anomaly risk from features available at `t`.
- **Baseline discipline** — every model is compared against a naive baseline using exact script outputs.

## Data Attribution

This project uses the **Individual Household Electric Power Consumption** dataset from the UCI Machine Learning Repository, licensed under **CC BY 4.0**.

- **Authors:** Georges Hebrail and Alice Berard (2012)
- **Dataset:** [UCI Machine Learning Repository — Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)
- **DOI:** `10.24432/C58K54`
- **License:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

Raw dataset files are **not** stored in this repository (`data/raw/` is gitignored).
