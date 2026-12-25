# Phase 5 — Naive Persistence Baselines & Simple Linear Regression

## 1. Plain-English Objective

Before adding 23 features or regularization, we need an honest **floor** to beat. Phase 5 builds a reusable regression metrics helper and compares two naive baselines against a one-variable **Simple Linear Regression (SLR)** using only `lag_1h`:

1. **Naive Persistence (`lag_1h`):** assume next hour equals last hour.
2. **Seasonal Naive (`lag_24h`):** assume this hour equals the same hour yesterday.
3. **Simple Linear Regression (`lag_1h`):** fit a straight line $\hat{y}_t = \beta_0 + \beta_1 y_{t-1}$ strictly on training data.

## 2. Files Changed & Code Flow

| File | Purpose |
| --- | --- |
| `src/powerpulse/models/metrics.py` | Reusable `regression_metrics()` (MAE, MSE, RMSE, R², MAPE %, sMAPE %) and `pct_improvement()`. |
| `src/powerpulse/models/baselines.py` | Evaluates Naive (`lag_1h`), Seasonal Naive (`lag_24h`), and SLR (`lag_1h`) on chronological train/val/test splits, saves JSON and plot. |
| `tests/test_baselines.py` | 2 offline unit tests verifying exact metrics math, closed-form univariate OLS parity, and PNG plot generation. |
| `reports/phase05_baselines.json` | Exact train/val/test metrics and SLR parameters on the real dataset. |
| `reports/figures/05_baseline_vs_slr.png` | Test-set MAE/RMSE bar chart and 1-week forecast trace. |
| `README.md` | Updated status line and Phase 5 roadmap state. |
| `docs/STUDY_INDEX.md` | Appended Phase 5 summary row. |
| `docs/phase-05-baseline-slr.md` | This study guide. |

Data flow:

```text
data/processed/hourly_features.csv (33,009 rows)
  -> chronological_split(0.70, 0.15)  [23,106 train / 4,951 val / 4,952 test]
  -> evaluate_baselines_and_slr()     [fit SLR on train only; predict train/val/test]
  -> regression_metrics()             [MAE, MSE, RMSE, R^2, MAPE, sMAPE]
  -> reports/phase05_baselines.json + reports/figures/05_baseline_vs_slr.png
```

## 3. Math & Theory -> Code Mapping

- **Simple Linear Regression (closed-form univariate OLS):**
  $$\hat{\beta}_1 = \frac{\text{Cov}(x, y)}{\text{Var}(x)}, \qquad \hat{\beta}_0 = \bar{y} - \hat{\beta}_1 \bar{x}, \qquad \hat{y}_t = \hat{\beta}_0 + \hat{\beta}_1 y_{t-1}$$
  Fit via `LinearRegression(fit_intercept=True).fit(X_train, y_train)` in [baselines.py](file:///D:/AI-ML_projects/Powerpulse/src/powerpulse/models/baselines.py#L36-L40), and verified to match the closed-form formula in [test_baselines.py](file:///D:/AI-ML_projects/Powerpulse/tests/test_baselines.py#L38-L45).
- **Fitted equation on real train set:**
  $$\hat{y}_t = 0.304627 + 0.719232 \cdot y_{t-1}$$
- **Loss / evaluation metrics ([metrics.py](file:///D:/AI-ML_projects/Powerpulse/src/powerpulse/models/metrics.py#L10-L43)):**
  - $\text{MSE} = \frac{1}{n}\sum (y_i - \hat{y}_i)^2$, $\text{RMSE} = \sqrt{\text{MSE}}$
  - $\text{MAE} = \frac{1}{n}\sum |y_i - \hat{y}_i|$
  - $R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$
  - $\text{MAPE} = \frac{100}{n}\sum \left|\frac{y_i - \hat{y}_i}{y_i}\right|$ (for $|y_i| > 10^{-9}$)
  - $\text{sMAPE} = \frac{100}{n}\sum \frac{2|y_i - \hat{y}_i|}{|y_i| + |\hat{y}_i|}$

## 4. Design Choices & Alternatives Rejected

- **Include both Naive (`lag_1h`) and Seasonal Naive (`lag_24h`):** In hourly electricity forecasting, one-step persistence is often surprisingly strong while 24-hour persistence tests whether yesterday alone is enough. Reporting both avoids cherry-picking an easy baseline.
- **Evaluate RMSE, MAE, R², MAPE, and sMAPE together:** As the real results proved, a model minimizing squared error (OLS) can beat Naive on RMSE while slightly losing on MAE/MAPE. Showing all metrics exposes that trade-off honestly.
- **Shared `metrics.py` helper:** Keeps metric rounding and zero-division guards consistent across Phases 5–8.

## 5. Real Dataset Quirks, Bugs Hit & Fixes

**Real-dataset test-set results (`n = 4,952`, from `reports/phase05_baselines.json`):**

| Model | Split | MAE (kWh) | RMSE (kWh) | R² | MAPE (%) | sMAPE (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Naive (`lag_1h`) | Train | 0.4468 | 0.6965 | 0.4389 | 49.20 | 39.66 |
| Naive (`lag_1h`) | Val | 0.4640 | 0.6910 | 0.3981 | 45.31 | 37.92 |
| **Naive (`lag_1h`)** | **Test** | **0.3860** | **0.5845** | **0.3191** | **46.33** | **38.64** |
| Seasonal Naive (`lag_24h`) | Test | 0.5096 | 0.7570 | -0.1421 | 66.56 | 49.02 |
| SLR (`lag_1h`) | Train | 0.4592 | 0.6457 | 0.5178 | 66.97 | 48.54 |
| SLR (`lag_1h`) | Val | 0.4570 | 0.6388 | 0.4857 | 53.17 | 42.06 |
| **SLR (`lag_1h`)** | **Test** | **0.3923** | **0.5348** | **0.4300** | **57.86** | **43.97** |

**Key honest finding (weakness explained):**
- SLR beats Naive (`lag_1h`) on **RMSE by +8.50%** (`0.5845 -> 0.5348`) and **R² by +0.1109** (`0.3191 -> 0.4300`), yet **loses on MAE by -1.63%** (`0.3860 -> 0.3923`) and **MAPE (`46.33% -> 57.86%`)**.
- **Why:** OLS minimizes MSE, so it shrinks extreme spikes toward the mean (`slope = 0.7192`). On quiet overnight hours (~`0.30 kWh`), the positive intercept (`+0.3046 kWh`) pushes predictions up to `~0.52 kWh` — slashing big squared errors but inflating relative percentage error on low-load hours. Adding time-of-day and lag/rolling features in Phase 6 should fix this overnight bias!
- Seasonal Naive (`lag_24h`) performs worse than predicting the mean (`R² = -0.1421`) because day-to-day appliance scheduling shifts sharply.

**No bugs hit in Phase 5.** All 27 offline tests passed on the first run.

## 6. Verification Evidence

```text
python -m pytest -v
-> 27 passed in 20.51s

python -m powerpulse.models.baselines
-> slr_params: intercept=0.304627, slope=0.719232
-> test vs naive_lag1h: slr_rmse_improvement_pct=+8.5%, slr_mae_improvement_pct=-1.63%
-> saved reports/phase05_baselines.json and reports/figures/05_baseline_vs_slr.png
```

## 7. Post-Exam Review & 3 Interview Q&As

**Q1: Why did SLR beat Naive persistence on RMSE (+8.5%) but slightly lose on MAE (-1.63%)?**
A: SLR minimizes squared error (MSE), producing a mean-reverting slope (`0.719 < 1`) and positive intercept (`0.305`). That heavily reduces rare large spike errors (which dominate RMSE) while creating a small upward bias on low overnight hours (`0.3 -> 0.52 kWh`), slightly raising MAE and MAPE.

**Q2: What does a negative $R^2$ (`-0.1421` for Seasonal Naive) mean?**
A: $R^2 = 1 - \text{SSE}/\text{SST} < 0$ means the model's squared errors are larger than simply predicting the constant test-set mean for every hour. Yesterday's exact same hour has too much timing variance to beat a flat mean on squared error.

**Q3: Why is `slope = 0.7192` in the AR(1) regression $\hat{y}_t = \beta_0 + \beta_1 y_{t-1}$ always strictly less than 1 on stationary load data?**
A: By Cauchy-Schwarz, $\hat{\beta}_1 = \rho_1 \cdot \frac{\sigma_y}{\sigma_{y_{t-1}}} \approx \rho_1 < 1$, where $\rho_1$ is the lag-1 autocorrelation. When the current hour is unusually high, the next hour statistically reverts partway back toward the mean.
