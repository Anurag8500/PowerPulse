# Phase 10 — Logistic Regression for Non-Circular Next-Hour High-Usage Risk

## 1. Plain-English Objective

To answer *"What is the probability that the next hour will be a high-usage surge?"* without circular target leakage, Phase 10 trains L2-regularized **Logistic Regression** using only features strictly prior to hour `t` (`FEATURE_COLUMNS` from Phase 4) to predict whether `global_active_kwh[t]` exceeds the **training-only 90th percentile (`2.397 kWh`)**.

## 2. Files Changed & Code Flow

| File | Purpose |
| --- | --- |
| `src/powerpulse/models/risk_classifier.py` | Imbalance-aware metrics, validation F1 threshold tuner, leak-free `GridSearchCV(TimeSeriesSplit(5), scoring="average_precision")` for balanced and unweighted Logistic Regression, ROC/PR plot. |
| `tests/test_risk_classifier.py` | 2 offline unit tests verifying exact metrics math, strict train-only `p90` invariance, PR-AUC superiority over majority baseline, and PNG generation. |
| `reports/phase10_risk.json` | Exact test metrics, confusion matrices, Brier scores, thresholds, and top log-odds drivers. |
| `reports/figures/10_risk_roc_pr.png` | 2-panel test ROC and Precision-Recall curves. |
| `README.md` | Updated status line and Phase 10 roadmap state. |
| `docs/STUDY_INDEX.md` | Appended Phase 10 summary row. |
| `docs/phase-10-logistic-risk.md` | This study guide. |

## 3. Math & Theory -> Code Mapping

- **Sigmoid probability & log-odds:**
  $$p(y_t = 1 \mid \mathbf{x}_{<t}) = \sigma(\beta_0 + \mathbf{w}^T \mathbf{x}_{<t}) = \frac{1}{1 + e^{-(\beta_0 + \mathbf{w}^T \mathbf{x}_{<t})}}$$
- **Regularized weighted log-loss (binary cross-entropy):**
  $$\mathcal{L}(\beta_0, \mathbf{w}) = -\sum_{i=1}^{n} \alpha_{y_i}\Big[y_i \log p_i + (1 - y_i)\log(1 - p_i)\Big] + \frac{1}{2C}\|\mathbf{w}\|_2^2$$
  where $\alpha_{y_i} = 1$ (unweighted) or $\alpha_c = \frac{n}{2 n_c}$ (`class_weight="balanced"`).
- **Brier score (probability calibration):**
  $$\text{BS} = \frac{1}{n}\sum_{i=1}^{n}(p_i - y_i)^2$$
- **F1 threshold tuning (fit strictly on `val`):**
  Maximizes $F_1 = \frac{2PR}{P+R}$ across the validation PR curve in `tune_f1_threshold()` ([risk_classifier.py](file:///D:/AI-ML_projects/Powerpulse/src/powerpulse/models/risk_classifier.py#L70-L81)).

## 4. Design Choices & Alternatives Rejected

- **Strictly non-circular `t-1 -> t` target:** Never uses current-hour `global_intensity_a`, current-hour sub-meters, or current-hour residual.
- **Tune `C` using `average_precision` (PR-AUC) instead of accuracy:** With only `4.34%` positives in the spring/summer test split, predicting all zeros achieves `95.66%` accuracy.
- **Compare `class_weight="balanced"` vs unweighted:** Balanced boosts recall dramatically (`0.08 -> 0.60`), while unweighted preserves calibrated probabilities (Brier `0.0358` vs `0.0913`).

## 5. Real Dataset Quirks, Bugs Hit & Fixes

**High-usage threshold (`train_p90`):** **`2.397 kWh`**. Prevalence shifts sharply across chronological splits: `train = 10.00%`, `val = 11.43%` (winter), `test = 4.34%` (spring/summer — 22:1 imbalance).

**Test-set comparison (`n = 4,952`):**

| Model | Thr | ROC-AUC | PR-AUC | Prec | Recall | F1 | Bal Acc | Acc | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority (`always 0`) | 0.500 | 0.5000 | 0.0434 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.9566 | 0.0434 |
| Persistence (`lag_1h > thr`) | 0.500 | 0.6497 | 0.1371 | 0.3272 | 0.3302 | 0.3287 | 0.6497 | 0.9414 | 0.0586 |
| **Balanced LR (`C=0.01`)** | 0.500 | **0.8740** | **0.2978** | 0.2178 | **0.6047** | 0.3202 | **0.7530** | 0.8885 | 0.0913 |
| Balanced LR (val-tuned F1) | 0.708 | 0.8740 | 0.2978 | 0.2872 | 0.3860 | **0.3294** | 0.6713 | 0.9317 | 0.0913 |
| Unweighted LR (`C=0.032`) | 0.500 | 0.8706 | 0.2934 | **0.5000** | 0.0837 | 0.1434 | 0.5400 | 0.9566 | **0.0358** |
| Unweighted LR (val-tuned F1) | 0.258 | 0.8706 | 0.2934 | 0.3556 | 0.2977 | 0.3241 | 0.6366 | 0.9461 | **0.0358** |

- **Honest trade-off reported:** Because test prevalence drops from `10.0%` to `4.34%` in summer, precision at `thr=0.5` is modest (`0.2178` balanced). Even so, PR-AUC (`0.2978`) is **6.86× the prevalence baseline (`0.0434`)** and **2.17× persistence (`0.1371`)**.
- **Top log-odds drivers (balanced):** `unmetered_wh_lag1` (`+0.8502`), `lag_1h` (`+0.6284`), `hour_sin` (`-0.3727`), `lag_168h` (`+0.3650`), `roll_std_24h` (`+0.2484`).
- Minor sklearn `UserWarning` in the small synthetic test (`y_pred contains classes not in y_true` when a tiny fold has 1 class); harmless, zero failures (37/37 passed).

## 6. Verification Evidence

```text
python -m pytest -v
-> 37 passed, 6 warnings in 64.34s

python -m powerpulse.models.risk_classifier
-> train_p90 = 2.397 kWh | prevalence train/val/test = 10.00% / 11.43% / 4.34%
-> Balanced LR test: ROC-AUC 0.8740 | PR-AUC 0.2978 | Bal Acc 0.7530 | F1 0.3294 (thr=0.7078)
-> Unweighted LR test: Brier 0.0358 | ROC-AUC 0.8706 | PR-AUC 0.2934
```

## 7. Post-Exam Review & 3 Interview Q&As

**Q1: Why is `class_weight="balanced"` bad for raw probability calibration (Brier score `0.0913` vs `0.0358`)?**
A: Upweighting the minority class shifts the intercept upward, inflating predicted probabilities relative to the true prior prevalence. It improves ranking-based recall at `thr=0.5`, while unweighted Logistic Regression remains far better calibrated for displaying real probabilities to users.

**Q2: Why report PR-AUC alongside ROC-AUC on this test split?**
A: With `95.66%` negative examples, a model can have a high ROC-AUC (`0.874`) while still generating many false positives (`467 FP` vs `130 TP`). PR-AUC (`0.2978` vs `0.0434` baseline) directly exposes precision/recall trade-offs on the rare positive class.

**Q3: How did you guarantee this classifier is non-circular?**
A: Every input feature comes from `hourly_features.csv` (verified by Phase 4's perturbation test to depend only on timestamps `< t`), and the label threshold `p90 = 2.397 kWh` is fit solely on the training split.
