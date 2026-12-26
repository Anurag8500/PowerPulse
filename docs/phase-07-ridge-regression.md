# Phase 7 — Ridge Regression (`TimeSeriesSplit` CV) & Shrinkage Comparison

## 1. Plain-English Objective

Phase 6 revealed that unregularized OLS produced astronomical canceling weights (`lag_1h = +75.43`, `unmetered_wh_lag1 = -42.10`, `sub3_wh_lag1 = -34.91`) because of the lag-1 energy-balance identity (`VIF = 81.96M`). Phase 7 applies **L2-regularized Ridge Regression**, tuned with strictly leak-free **5-fold expanding-window `TimeSeriesSplit` CV**, and measures how cleanly Ridge restores stable, physically sensible coefficients without losing accuracy.

## 2. Files Changed & Code Flow

| File | Purpose |
| --- | --- |
| `src/powerpulse/models/ridge.py` | Leak-free `GridSearchCV(Pipeline([StandardScaler, Ridge]), cv=TimeSeriesSplit(5))` tuning, side-by-side OLS shrinkage comparison, CV curve export, and 2-panel plot. |
| `tests/test_ridge.py` | Offline unit test verifying Ridge shrinks L2 norm > 50% on a synthetic energy-balance collinear dataset, beats Naive, and writes PNG plot. |
| `reports/phase07_ridge.json` | Exact CV curve, best `alpha`, train/val/test metrics, shrinkage summary, and all 23 OLS vs Ridge coefficient pairs. |
| `reports/figures/07_ridge_shrinkage.png` | 2-panel plot: `TimeSeriesSplit` CV RMSE vs `alpha` (log scale) and top 10 standardized Ridge coefficients. |
| `README.md` | Updated status line and Phase 7 roadmap state. |
| `docs/STUDY_INDEX.md` | Appended Phase 7 summary row. |
| `docs/phase-07-ridge-regression.md` | This study guide. |

## 3. Math & Theory -> Code Mapping

- **Ridge objective (L2 penalty, intercept unpenalized):**
  $$\min_{\beta_0, \mathbf{w}} \; \sum_{i=1}^{n} \left(y_i - \beta_0 - \mathbf{x}_i^T \mathbf{w}\right)^2 + \alpha \|\mathbf{w}\|_2^2$$
- **Closed-form Ridge solution:**
  $$\hat{\mathbf{w}}_{\text{ridge}} = (X^T X + \alpha I)^{-1} X^T \mathbf{y}$$
  Adding $\alpha I$ shifts all eigenvalues up by $\alpha > 0$, making the matrix well-conditioned even when `VIF = 81,960,132.67`.
- **Implementation:** `GridSearchCV` wrapping `Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(fit_intercept=True))])` over `alphas = np.logspace(-3, 5, 33)` with `cv=TimeSeriesSplit(n_splits=5)` and `scoring="neg_root_mean_squared_error"` in [ridge.py](file:///D:/AI-ML_projects/Powerpulse/src/powerpulse/models/ridge.py#L41-L60).

## 4. Design Choices & Alternatives Rejected

- **`GridSearchCV(Pipeline([StandardScaler, Ridge]))` over `Pipeline([StandardScaler, RidgeCV])`:** Putting `StandardScaler` *outside* `RidgeCV` fits the scaler on all of `train` before splitting CV folds, creating minor fold-level leakage. Wrapping the entire `Pipeline` in `GridSearchCV` with `TimeSeriesSplit(5)` fits `StandardScaler` strictly inside every expanding training fold.
- **Ridge (L2) over Lasso (L1) for Phase 7:** With exact group collinearity among `lag_1h` and the 4 energy components, Lasso arbitrarily drops some components to zero while Ridge shares weight proportionally across correlated predictors — producing stable, physically interpretable positive weights for all 5 terms.
- **Log-spaced grid `1e-3` to `1e5` (33 points):** Wide enough to span near-OLS behavior through heavy shrinkage without missing the interior optimum (`alpha = 100.0`).

## 5. Real Dataset Quirks, Bugs Hit & Fixes

**CV selection:** `best_alpha = 100.0`, `best_cv_rmse = 0.5742` (`TimeSeriesSplit(n_splits=5)`).

**Test-set comparison (`n = 4,952`):**

| Model | Test MAE | Test RMSE | Test R² | vs Naive RMSE | vs Naive MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Naive (`lag_1h`) | 0.3860 | 0.5845 | 0.3191 | — | — |
| SLR (`lag_1h`) | 0.3923 | 0.5348 | 0.4300 | +8.50% | -1.63% |
| OLS (23 features) | 0.3530 | 0.4946 | 0.5125 | +15.38% | +8.55% |
| **Ridge (`alpha=100`)** | **0.3526** | **0.4945** | **0.5126** | **+15.40%** | **+8.65%** |

Train: MAE `0.4116`, RMSE `0.5873`, R² `0.6011`. Val: MAE `0.4108`, RMSE `0.5746`, R² `0.5839`.

**Dramatic coefficient shrinkage (exact real numbers):**
- Coefficient L2 norm: **`97.1859` -> `0.4811` (-99.51%)**
- Max `|coef|`: **`75.4308` -> `0.3213` (-99.57%)**

| Feature | OLS Std Coef | Ridge Std Coef | Effect |
| --- | ---: | ---: | --- |
| `lag_1h` | +75.4308 | **+0.2547** | Stabilized |
| `unmetered_wh_lag1` | -42.1008 | **+0.3213** | Sign flip fixed |
| `sub3_wh_lag1` | -34.9148 | **+0.1124** | Sign flip fixed |
| `sub2_wh_lag1` | -21.4096 | **+0.0479** | Sign flip fixed |
| `sub1_wh_lag1` | -17.4742 | **+0.0305** | Sign flip fixed |
| `lag_168h` | +0.1146 | +0.1146 | Unchanged |
| `lag_24h` | +0.0822 | +0.0823 | Unchanged |
| `roll_std_24h` | +0.0803 | +0.0799 | Unchanged |

**No bugs hit in Phase 7.** All 30 offline tests passed cleanly.

## 6. Verification Evidence

```text
python -m pytest -v
-> 30 passed in 47.57s

python -m powerpulse.models.ridge
-> best_alpha: 100.0 | best_cv_rmse: 0.5742
-> test MAE: 0.3526 (+8.65% vs Naive) | RMSE: 0.4945 (+15.40% vs Naive) | R^2: 0.5126
-> L2 norm: 97.1859 -> 0.4811 (-99.51%) | max |coef|: 75.4308 -> 0.3213 (-99.57%)
-> Saved reports/phase07_ridge.json and reports/figures/07_ridge_shrinkage.png
```

## 7. Post-Exam Review & 3 Interview Q&As

**Q1: Why did Ridge barely change test RMSE (`0.4946 -> 0.4945`) yet shrink the L2 norm by 99.51%?**
A: In the training distribution, the collinear energy-balance identity holds almost exactly, so OLS's canceling weights (`+75.4` vs `-42.1 - 34.9 - 21.4 - 17.5`) produce nearly identical point predictions on clean data. However, Ridge removes catastrophic sensitivity to tiny sensor glitches or missing-value rounding, making the model far safer and more interpretable in production.

**Q2: Why must `StandardScaler` be inside the `Pipeline` passed to `GridSearchCV(cv=TimeSeriesSplit)` rather than outside?**
A: Scaling on the full training set before CV lets mean/variance from later validation folds leak into earlier training folds. Wrapping the full `Pipeline` guarantees every fold computes scaling statistics strictly from its own past window.

**Q3: Why did `lag_168h`, `lag_24h`, and `roll_std_24h` barely move under `alpha = 100.0` while `lag_1h` shrank by 99.66%?**
A: With $n = 23,106$ training rows, a penalty of `alpha = 100` is tiny relative to the diagonal of $X^T X \approx 23,106$ for orthogonal features (shrinkage factor $\approx 23,106 / 23,206 \approx 0.996$). It selectively crushes only the near-zero eigenvalues caused by collinearity!
