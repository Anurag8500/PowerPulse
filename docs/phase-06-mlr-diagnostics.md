# Phase 6 — Multiple Linear Regression & OLS Residual Assumption Audit

## 1. Plain-English Objective

Phase 5 showed that `lag_1h` alone improves RMSE (+8.50%) but slightly worsens MAE (-1.63%). Phase 6 upgrades to a **23-feature Multiple Linear Regression (OLS)** inside a leak-free `StandardScaler -> LinearRegression` pipeline and performs a full statistical audit of **where OLS assumptions hold and where they break** (normality, homoscedasticity, autocorrelation, and multicollinearity).

## 2. Files Changed & Code Flow

| File | Purpose |
| --- | --- |
| `src/powerpulse/models/mlr.py` | Standardized OLS pipeline, Durbin-Watson, Breusch-Pagan, Jarque-Bera, fitted-quartile spread ratio, train-only VIF check, and 2×2 diagnostic plot. |
| `tests/test_mlr.py` | 2 offline unit tests validating Durbin-Watson, Breusch-Pagan, zero residual mean, performance over Naive, and plot creation. |
| `reports/phase06_mlr.json` | Exact train/val/test metrics, residual audit, standardized coefficients, and top train VIFs. |
| `reports/figures/06_mlr_diagnostics.png` | 4-panel plot: Residuals vs Fitted, Residual Histogram + Normal PDF, Normal Q-Q, Top 12 Standardized Coefficients. |
| `README.md` | Updated status line and Phase 6 roadmap state. |
| `docs/STUDY_INDEX.md` | Appended Phase 6 summary row. |
| `docs/phase-06-mlr-diagnostics.md` | This study guide. |

Data flow:

```text
data/processed/hourly_features.csv (33,009 rows)
  -> chronological_split(0.70, 0.15)
  -> Pipeline([StandardScaler(), LinearRegression()]) fit strictly on train
  -> regression_metrics() on train/val/test
  -> residual_assumption_audit() on train residuals
  -> compute_vif() on train features
  -> reports/phase06_mlr.json + reports/figures/06_mlr_diagnostics.png
```

## 3. Math & Theory -> Code Mapping

Implemented in [mlr.py](file:///D:/AI-ML_projects/Powerpulse/src/powerpulse/models/mlr.py#L34-L102):

- **OLS normal equation (fit on standardized train matrix $X$):**
  $$\hat{\mathbf{w}} = (X^T X)^{-1} X^T \mathbf{y}$$
  When $X^T X$ is nearly singular, $\hat{\mathbf{w}}$ develops huge canceling coefficients.
- **Durbin-Watson (lag-1 autocorrelation):**
  $$DW = \frac{\sum_{t=2}^{n}(e_t - e_{t-1})^2}{\sum_{t=1}^{n} e_t^2} \approx 2(1 - \hat{\rho}_1)$$
  Values near `2.0` indicate uncorrelated errors (`durbin_watson_stat()`).
- **Breusch-Pagan LM test (heteroscedasticity):**
  Regress $e_i^2$ on $X$ with intercept to obtain $R^2_{\text{aux}}$:
  $$LM = n \cdot R^2_{\text{aux}} \sim \chi^2_{k}$$
  Implemented in `breusch_pagan_test()` with `scipy.stats.chi2.sf(lm_stat, df=k)`.
- **Jarque-Bera test (normality):**
  $$JB = \frac{n}{6}\left(S^2 + \frac{K^2}{4}\right)$$
  where $S$ is skewness and $K$ is excess kurtosis (`scipy.stats.jarque_bera`).

## 4. Design Choices & Alternatives Rejected

- **Fit `StandardScaler` inside `sklearn.pipeline.Pipeline`:** Guarantees mean/std are fit exclusively on `train` (zero leakage) and makes every coefficient directly comparable in kWh per 1 SD.
- **Pure `scipy.stats` + `numpy` diagnostics instead of `statsmodels`:** Keeps the runtime lean and matches installed packages cleanly.
- **Report the exploded coefficients honestly rather than silently dropping features mid-phase:** Seeing `lag_1h = +75.43` next to `unmetered_wh_lag1 = -42.10` provides direct quantitative motivation for **Phase 7 Ridge Regression (`RidgeCV`)**.

## 5. Real Dataset Quirks, Bugs Hit & Fixes

**Test-set performance (`n = 4,952`, vs Phase 5):**

| Model | Test MAE | Test RMSE | Test R² | vs Naive RMSE | vs Naive MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Naive (`lag_1h`) | 0.3860 | 0.5845 | 0.3191 | — | — |
| SLR (`lag_1h`) | 0.3923 | 0.5348 | 0.4300 | +8.50% | -1.63% |
| **MLR (23 features)** | **0.3530** | **0.4946** | **0.5125** | **+15.38%** | **+8.55%** |

Train: MAE `0.4116`, RMSE `0.5872`, R² `0.6012`. Val: MAE `0.4109`, RMSE `0.5745`, R² `0.5839`.

**OLS Residual Assumption Audit (`n = 23,106` train residuals):**
- **Zero mean & orthogonality — PASS:** `mean = 0.0`, `corr_with_fitted = 0.0`.
- **Autocorrelation — MOSTLY PASS:** `durbin_watson = 1.9397` (close to `2.0`), `resid_acf_lag1 = 0.0301`, `resid_acf_lag24 = 0.0220`.
- **Normality — FAIL:** `skewness = 1.0937`, `excess_kurtosis = 3.3924`, `jarque_bera = 15,686.35` (`p = 0.0`). Residuals are right-skewed with heavy tails (sudden appliance spikes).
- **Homoscedasticity — FAIL:** `breusch_pagan LM = 2,444.06` (`df = 23`, `r2_aux = 0.1058`, `p = 0.0`). Residual std is **`3.402×` larger** in the top quartile of fitted values than the bottom quartile!
- **Multicollinearity — SEVERE FAIL (key discovery!):**
  Because $1000 \cdot \text{lag\_1h} \approx S_{1,t-1} + S_{2,t-1} + S_{3,t-1} + E_{\text{unmetered},t-1}$ (exact energy balance minus the 1,050 tiny clipped minutes), unregularized OLS exploded the top 5 standardized coefficients:
  - `lag_1h`: **`+75.4308`** (`VIF = 81,960,132.67`)
  - `unmetered_wh_lag1`: **`-42.1008`** (`VIF = 26,103,366.08`)
  - `sub3_wh_lag1`: **`-34.9148`** (`VIF = 17,794,450.88`)
  - `sub2_wh_lag1`: **`-21.4096`** (`VIF = 6,677,578.24`)
  - `sub1_wh_lag1`: **`-17.4742`** (`VIF = 4,443,901.37`)

**No bugs hit in Phase 6.** All 29 offline tests passed cleanly.

## 6. Verification Evidence

```text
python -m pytest -v
-> 29 passed in 13.95s

python -m powerpulse.models.mlr
-> Test MAE: 0.3530 | RMSE: 0.4946 (+15.38% vs Naive) | R^2: 0.5125
-> DW: 1.9397 | JB: 15686.35 (p=0.0) | BP LM: 2444.06 (p=0.0) | Q4/Q1 std ratio: 3.402
-> Top coef: lag_1h = +75.4308 (VIF = 81,960,132.67)
-> Saved reports/phase06_mlr.json and reports/figures/06_mlr_diagnostics.png
```

## 7. Post-Exam Review & 3 Interview Q&As

**Q1: Why did `lag_1h` jump to `+75.43` kWh per 1 SD in OLS even though test RMSE improved to `0.4946`?**
A: `lag_1h` is nearly an exact linear combination of the four lagged energy components (`sub1..3_wh_lag1` + `unmetered_wh_lag1`), yielding a VIF of ~82 million. Those five canceling weights (`+75.4`, `-42.1`, `-34.9`, `-21.4`, `-17.5`) fit tiny rounding residuals cleanly in-sample without hurting average predictions much — yet are wildly unstable under small sensor perturbations. Ridge regression (Phase 7) directly fixes this.

**Q2: What does Breusch-Pagan `Q4/Q1 std ratio = 3.402` mean for downstream anomaly detection?**
A: Prediction errors are 3.4× wider during high-load hours than quiet overnight hours. A single constant global threshold would flag normal busy evenings as anomalies while missing subtle overnight wastage — justifying heteroscedasticity-aware or robust (e.g., MAD/scaled) residuals in Phase 9.

**Q3: Why is `durbin_watson = 1.9397` reassuring here?**
A: Values near `2.0` mean the lagged features (`lag_1h`, `lag_2h`, `lag_3h`, `lag_24h`, `lag_168h`) captured nearly all short-term serial correlation (`resid_acf_lag1 = 0.0301`).
