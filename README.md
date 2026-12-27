# PowerPulse

Electricity consumption forecasting, residual-based wastage/anomaly detection, next-hour high-usage risk classification, and Time-of-Use (ToU) peak-shaving savings analysis built on the **UCI Individual Household Electric Power Consumption** dataset (2,075,259 1-minute readings, 2006–2010).

> **Status:** All 15 phases complete. Automated offline suite runs in CI via GitHub Actions without downloading the raw dataset.

## Questions PowerPulse Answers

1. **Forecast:** How much electricity will this household use next hour, tomorrow, and over the next 30 days (with prediction intervals)?
2. **Wastage / Anomalies:** Is an hour showing abnormal excess consumption relative to expected demand?
3. **Next-Hour Surge Risk:** What is the probability that the next hour (`t+1`) will exceed the high-usage threshold (`> train_p90`), using only features strictly prior to `t`?
4. **Unmetered Share:** How much total active energy falls outside the three sub-meters (`unmetered_wh`)?
5. **ToU Savings:** How much money can be saved by shifting peak-hour load under configurable flat and Time-of-Use tariffs?

## Quickstart

```powershell
# 1. Environment
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt

# 2. Download, clean, engineer features, and train local joblib bundle
$env:PYTHONPATH = "src"
python -m powerpulse.data.ingest --download --audit --save-json reports/raw_audit.json
python -m powerpulse.data.clean --save-summary reports/cleaning_summary.json
python -m powerpulse.features.time_features --save-summary reports/feature_summary.json
python -m powerpulse.cli train

# 3. Query all 5 questions from CLI
python -m powerpulse.cli ask --question all --shift-fraction 0.30

# 4. Launch FastAPI backend + Dashboard UI (http://localhost:8000 | /docs)
uvicorn powerpulse.api.app:app --reload --port 8000

# 5. Run offline test suite
python -m pytest -v
```

## Real-Dataset Results Summary

Chronological 70 / 15 / 15 splits (no shuffling, train-only scalers/thresholds). All metrics are exact script outputs from `reports/phase*.json`.

### Hourly Forecasting (Test `n = 4,952`)

| Model | MAE (kWh) | RMSE (kWh) | R² | vs Naive RMSE | Note |
| --- | ---: | ---: | ---: | ---: | --- |
| Seasonal Naive (`lag_24h`) | 0.5096 | 0.7570 | -0.1421 | -29.51% | Day-to-day timing variance hurts |
| Naive Persistence (`lag_1h`) | 0.3860 | 0.5845 | 0.3191 | — | Baseline floor |
| Simple Linear (`lag_1h`) | 0.3923 | 0.5348 | 0.4300 | +8.50% | Slightly worse MAE (-1.63%) on overnight lows |
| OLS Multiple Linear (23 features) | 0.3530 | 0.4946 | 0.5125 | +15.38% | Severe collinearity (`lag_1h` coef `+75.43`, VIF `81.96M`) |
| **Ridge (`alpha=100`, TimeSeriesSplit CV)** | **0.3526** | **0.4945** | **0.5126** | **+15.40%** | L2 norm shrunk **99.51%** (`97.19 -> 0.48`) |

### Daily & Rolling 30-Day Monthly Forecasting (`test = 192` days)

| Horizon | Model | Test RMSE (kWh) | R² | vs Naive RMSE | Empirical 80% / 95% PI Coverage |
| --- | --- | ---: | ---: | ---: | --- |
| Daily | Naive (`lag_1d`) | 6.0694 | 0.3001 | — | — |
| Daily | **Ridge (`alpha=100`)** | **5.4427** | **0.4371** | **+10.33%** | **83.33% / 96.35%** (well calibrated) |
| 30-Day | Naive (`last 30d`) | 133.9201 | 0.2221 | — | — |
| 30-Day | **Ridge (`alpha=31.62`)** | **97.0635** | **0.5914** | **+27.52%** | 56.25% / 72.40% (under-covered: overlapping windows) |

### Residual Wastage Detection (Train-Only Thresholds)

- Classic Z-score (`z > 3.0`): cutoff `1.7619 kWh` -> **37** test flags (`0.747%`)
- Robust MAD (`m > 3.5`): cutoff `1.3142 kWh` -> **105** test flags (`2.120%`, **`180.75 kWh`** excess)
- Heavy right-tail spikes inflate classic `std` (`0.5873` vs MAD-equivalent `0.3954`); global thresholds flag morning ramp (`07:00`: `9.71%`) and evenings (`18–21h`) while flagging `0.0%` overnight (`01–04h`).

### Non-Circular Next-Hour High-Usage Risk (`> 2.397 kWh`, test prevalence `4.34%`)

| Model | ROC-AUC | PR-AUC | Recall | Balanced Acc | Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority (`always 0`) | 0.5000 | 0.0434 | 0.0000 | 0.5000 | 0.0434 |
| Persistence (`lag_1h > thr`) | 0.6497 | 0.1371 | 0.3302 | 0.6497 | 0.0586 |
| **Balanced LR (`C=0.01`, `thr=0.5`)** | **0.8740** | **0.2978** | **0.6047** | **0.7530** | 0.0913 |
| Unweighted LR (`C=0.032`, `thr=0.5`) | 0.8706 | 0.2934 | 0.0837 | 0.5400 | **0.0358** |

Unweighted LR is served in `models/risk_logreg.joblib` for calibrated probability display.

### Time-of-Use Peak-Shaving Simulation (Default Illustrative Tariff)

- `30.16%` of total energy (`11,243 / 37,280 kWh`) occurs during peak hours (`17–21h`).
- Annualized costs: Flat (`\$0.18/kWh`) **`\$1,721.25/yr`**, ToU 0% shift **`\$1,990.70/yr`**, ToU 30% shift **`\$1,817.66/yr`** (`+\$173.03/yr` vs ToU baseline, still `-\$96.41/yr` vs flat).
- Break-even shift vs flat: **`46.71%`** (exceeds the **`33.04%`** flexible `sub_2 + sub_3` peak share — stay on flat under this tariff).

## Key Plots

- `reports/figures/01_daily_energy_timeseries.png` — Daily kWh & 30-day rolling mean
- `reports/figures/02_hourly_profiles.png` — Diurnal, weekday, and monthly profiles
- `reports/figures/04_correlation_and_vif.png` — Correlation heatmap & VIF collapse (`1,968.99 -> 1.20`)
- `reports/figures/06_mlr_diagnostics.png` — OLS residual assumption audit
- `reports/figures/07_ridge_shrinkage.png` — `TimeSeriesSplit` CV curve & coefficient shrinkage
- `reports/figures/08_daily_monthly_intervals.png` — Daily & 30-day forecasts with empirical PIs
- `reports/figures/09_residual_anomalies.png` — Train-only Z & MAD wastage detection
- `reports/figures/10_risk_roc_pr.png` — Non-circular ROC & Precision-Recall curves
- `reports/figures/11_tou_savings_curve.png` — Flat vs ToU annualized cost & break-even shift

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
| 9 | Residual-based wastage/anomaly detection (training-only thresholds) | Done |
| 10 | Logistic Regression for next-hour (`t+1`) high-usage/anomaly risk | Done |
| 11 | Configurable flat & Time-of-Use peak-shaving savings simulator | Done |
| 12 | Serialized `sklearn` pipelines (`joblib`) + inference CLI | Done |
| 13 | FastAPI REST backend + API tests | Done |
| 14 | Dashboard UI | Done |
| 15 | End-to-end pytest, GitHub Actions CI, polished README with real metrics | Done |

Detailed phase-by-phase study guides live in [docs/STUDY_INDEX.md](docs/STUDY_INDEX.md).

## Time-Series & ML Integrity Rules

- **Chronological splits only** — no random shuffling across time.
- **Train-only fitting** — imputers, scalers, anomaly cutoffs, and risk thresholds are fit exclusively on training data.
- **Shifted features** — lag and rolling features at row `t` only see timestamps `< t` (verified by perturbation test).
- **Non-circular risk target** — Logistic Regression predicts `t+1` high-usage risk strictly from features available prior to `t+1`.
- **Honest reporting** — every model is compared against naive baselines with exact metrics, including weaknesses.

## Data Attribution

This project uses the **Individual Household Electric Power Consumption** dataset from the UCI Machine Learning Repository, licensed under **CC BY 4.0**.

- **Authors:** Georges Hebrail and Alice Berard (2012)
- **Dataset:** [UCI Machine Learning Repository — Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)
- **DOI:** `10.24432/C58K54`
- **License:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

Raw dataset files, processed CSVs, and serialized `.joblib` models are **not** stored in this repository.
