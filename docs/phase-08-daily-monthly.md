# Phase 8 — Daily & Rolling 30-Day Monthly Forecaster with Prediction Intervals

## 1. Plain-English Objective

To answer *"How much electricity will this household use tomorrow, and over the next 30 days (with uncertainty bands)?"*, Phase 8 builds two leak-free Ridge forecasters on the daily series (`data/processed/daily_power.csv`), compares each against naive baselines, and attaches **distribution-free empirical quantile prediction intervals** (80% and 95%) calibrated strictly on the validation split.

## 2. Files Changed & Code Flow

| File | Purpose |
| --- | --- |
| `src/powerpulse/models/daily_monthly.py` | Leak-free daily feature builder (14 features), daily + rolling 30-day Ridge CV forecasters, empirical quantile PI helper, coverage/width metrics, and 2-panel plot. |
| `tests/test_daily_monthly.py` | 3 offline unit tests covering strict daily lag shifting, unit-circle cyclical identity, empirical PI coverage, and synthetic end-to-end daily/monthly evaluation + plotting. |
| `reports/phase08_daily_monthly.json` | Exact test metrics, baselines, improvement percentages, PI coverages, and mean widths. |
| `reports/figures/08_daily_monthly_intervals.png` | 2-panel plot: first 90 test days with 80%/95% PI bands, and rolling 30-day forecast vs actual & naive. |
| `README.md` | Updated status line and Phase 8 roadmap state. |
| `docs/STUDY_INDEX.md` | Appended Phase 8 summary row. |
| `docs/phase-08-daily-monthly.md` | This study guide. |

## 3. Math & Theory -> Code Mapping

- **Daily target & features (`build_daily_features()`):**
  Strictly shifted lags (`1, 2, 7, 14, 30` days), shifted rolling mean/std (`7, 30` days), and cyclical calendar (`dow_sin/cos`, `month_sin/cos`, `is_weekend`) on a regular `"D"` grid.
- **Rolling 30-day target:**
  $$Y^{(30)}_d = 30 \times \frac{1}{|V_{d,30}|}\sum_{k=0}^{29} y_{d+k}$$
  requiring $\ge 24/30$ valid days (`min_periods=24`), predicted strictly from features available before day $d$.
- **Distribution-free empirical prediction intervals (`empirical_interval_bounds()`):**
  Given calibration residuals $r_i = y_i - \hat{y}_i$ on the validation split and target coverage $1 - \alpha$:
  $$\text{PI}_{1-\alpha}(\hat{y}) = \Big[\max\!\big(0,\; \hat{y} + Q_{\alpha/2}(\mathbf{r}_{\text{cal}})\big),\; \max\!\big(0,\; \hat{y} + Q_{1-\alpha/2}(\mathbf{r}_{\text{cal}})\big)\Big]$$
  Uses no Gaussian normality assumption — important after Phase 6 proved electricity residuals are skewed and heavy-tailed.

## 4. Design Choices & Alternatives Rejected

- **Empirical split-conformal residuals over Gaussian $\hat{y} \pm 1.96\sigma$:** Respects asymmetry/non-normality and enforces physical non-negativity (`>= 0 kWh`).
- **Compare against both `lag_1d` and `lag_7d` for daily, and `30 * roll_mean_30d` for monthly:** Uses the strongest honest domain baselines at each horizon.
- **Calibrate intervals on `val` (strictly before `test`), never on `test`:** Prevents optimistic coverage inflation.

## 5. Real Dataset Quirks, Bugs Hit & Fixes

**Real-dataset test results (`train = 893`, `val_cal = 192`, `test = 192`):**

| Horizon | Model | Test MAE | Test RMSE | Test R² | MAPE (%) | vs Naive RMSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Daily | Naive (`lag_1d`) | 4.3492 | 6.0694 | 0.3001 | 19.11 | — |
| Daily | Seasonal Naive (`lag_7d`) | 5.6221 | 7.8557 | -0.1726 | 27.82 | — |
| **Daily** | **Ridge (`alpha=100`)** | **4.0163** | **5.4427** | **0.4371** | 20.92 | **+10.33%** |
| 30-Day | Naive (`last 30d`) | 107.2479 | 133.9201 | 0.2221 | 19.47 | — |
| **30-Day** | **Ridge (`alpha=31.62`)** | **80.3448** | **97.0635** | **0.5914** | **13.96** | **+27.52%** |

**Prediction interval calibration audit (honest weakness reported):**

| Horizon | Nominal PI | Empirical Coverage | Mean Width (kWh) | Calibration Verdict |
| --- | ---: | ---: | ---: | --- |
| Daily | 80.0% | **83.33%** | 13.51 | Well calibrated (+3.3 pp) |
| Daily | 95.0% | **96.35%** | 23.10 | Well calibrated (+1.4 pp) |
| 30-Day | 80.0% | **56.25%** | 174.35 | **Under-covered (-23.8 pp)** |
| 30-Day | 95.0% | **72.40%** | 243.31 | **Under-covered (-22.6 pp)** |

- **Why the 30-day PI under-covered:** The 192-day validation slice holds only ~6 non-overlapping 30-day windows from a single season, so overlapping 30-day residuals violate the exchangeability assumption needed for split-conformal coverage guarantees. On the test split spanning spring/summer/autumn shift, fixed residual quantiles were too narrow. Expanding calibration windows or non-overlapping block CV would widen those bands honestly.

**No bugs hit in Phase 8.** All 33 offline tests passed cleanly.

## 6. Verification Evidence

```text
python -m pytest -v
-> 33 passed in 30.49s

python -m powerpulse.models.daily_monthly
-> daily Ridge: RMSE 5.4427 (+10.33% vs lag_1d, +30.72% vs lag_7d), R^2 0.4371
-> daily PIs: 80% -> 83.33% (width 13.51 kWh), 95% -> 96.35% (width 23.10 kWh)
-> 30d Ridge: RMSE 97.0635 (+27.52% vs last 30d), R^2 0.5914, MAPE 13.96%
-> 30d PIs: 80% -> 56.25% (width 174.35 kWh), 95% -> 72.40% (width 243.31 kWh)
```

## 7. Post-Exam Review & 3 Interview Q&As

**Q1: Why did the 30-day Ridge model beat Naive by +27.52% RMSE while daily beat Naive by +10.33%?**
A: Multi-week totals average out unpredictable day-to-day spikes, letting smooth seasonal features (`month_sin/cos`, `roll_mean_30d`) explain much more variance (`R² = 0.5914` vs `0.4371`).

**Q2: Why were daily empirical PIs well-calibrated (83.3% / 96.4%) while 30-day empirical PIs under-covered (56.3% / 72.4%)?**
A: Overlapping 30-day rolling sums are strongly autocorrelated: 192 validation days contain only ~6 independent monthly blocks from one season, violating exchangeability and underestimating cross-season residual spread.

**Q3: Why clip the lower bound of prediction intervals at `0.0`?**
A: Electricity consumption cannot be negative; `np.maximum(0.0, y_hat + q_low)` keeps intervals physically valid without changing upper coverage.
