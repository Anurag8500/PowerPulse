# Phase 9 — Residual-Based Wastage & Anomaly Detection

## 1. Plain-English Objective

High electricity usage alone is not always wastage — 7 PM in December is supposed to be higher than 3 AM in August. Phase 9 flags **unexpected excess usage** by comparing actual hourly kWh against the Phase 7 Ridge forecast ($r_t = y_t - \hat{y}_t$) and applying **training-only** one-sided thresholds: classic **Z-score ($z > 3.0$)** and robust **MAD modified Z-score ($m > 3.5$)**.

## 2. Files Changed & Code Flow

| File | Purpose |
| --- | --- |
| `src/powerpulse/models/anomaly.py` | `ResidualThresholdParams`, `fit_residual_thresholds()`, `score_residuals()`, `evaluate_anomaly_detection()`, and 2-panel plot generator. |
| `tests/test_anomaly.py` | 2 offline unit tests verifying exact Z/MAD math, one-sided excess flagging, strict invariance to test mutations, injected spike detection, and plot generation. |
| `reports/phase09_anomaly.json` | Train-only thresholds, flag rates across train/val/test, hourly test flag distribution, and top 10 wastage hours. |
| `reports/figures/09_residual_anomalies.png` | 2-panel plot: test residual histogram with cutoffs, and 14-day test window with flagged anomalies. |
| `README.md` | Updated status line and Phase 9 roadmap state. |
| `docs/STUDY_INDEX.md` | Appended Phase 9 summary row. |
| `docs/phase-09-anomaly-detection.md` | This study guide. |

## 3. Math & Theory -> Code Mapping

Implemented in [anomaly.py](file:///D:/AI-ML_projects/Powerpulse/src/powerpulse/models/anomaly.py#L61-L106):

- **Classic one-sided Z-score:**
  $$z_t = \frac{r_t - \mu_{\text{tr}}}{\sigma_{\text{tr}}}, \qquad \text{flag if } z_t > 3.0 \iff r_t > \mu_{\text{tr}} + 3.0\,\sigma_{\text{tr}}$$
- **Robust MAD modified Z-score (Iglewicz & Hoaglin):**
  $$\text{MAD}_{\text{tr}} = \text{median}\!\left(|r_{\text{tr}} - \tilde{r}_{\text{tr}}|\right), \qquad m_t = \frac{0.6745\,(r_t - \tilde{r}_{\text{tr}})}{\text{MAD}_{\text{tr}}}, \qquad \text{flag if } m_t > 3.5$$
  Here `0.6745 = Phi^{-1}(0.75)` scales MAD to match $\sigma$ under a Gaussian distribution while staying immune to heavy tails.

## 4. Design Choices & Alternatives Rejected

- **Residual-based over raw kWh threshold:** Flags unexpected surges relative to context (lags + time of day + season) instead of penalizing every winter evening.
- **One-sided positive excess ($r_t > 0$):** Unexpected dips ($r_t < 0$) mean the household used *less* electricity than predicted — not wastage.
- **Compare MAD vs Z-score instead of using Z-score alone:** Phase 6 proved residuals are skewed (`1.09`) with heavy tails (`excess kurtosis = 3.39`), which inflate $\sigma$ and cause the **masking effect** in Z-scores.
- **Strictly train-only thresholds:** Verified programmatically in `test_anomaly_thresholds_depend_only_on_train()`.

## 5. Real Dataset Quirks, Bugs Hit & Fixes

**Train-only thresholds (`n = 23,106` residuals):**
- Classic Z-score: `mean = 0.0`, `std = 0.5873` -> **`z_cutoff_kwh = 1.7619 kWh`**
- Robust MAD: `median = -0.0698`, `mad = 0.2667` (equivalent $\hat{\sigma}_{\text{MAD}} = 0.3954$, **32.7% tighter than `std`**!) -> **`mad_cutoff_kwh = 1.3142 kWh`**

**Flag counts & excess energy:**

| Split | Rows | Z > 3.0 Count (%) | MAD > 3.5 Count (%) | Overlap | MAD Total Excess (kWh) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 23,106 | 363 (1.571%) | 791 (3.423%) | 363 | 1,449.84 |
| Val | 4,951 | 57 (1.151%) | 164 (3.312%) | 57 | 288.52 |
| **Test** | **4,952** | **37 (0.747%)** | **105 (2.120%)** | **37** | **180.75** |

- **Heteroscedasticity confirmed in real flags:** Test MAD flag rate is **`0.0%`** during `01:00–04:00` and `06:00`, spikes to **`9.71%`** at `07:00` (morning ramp), and averages **`4.37–4.85%`** during evening peak hours (`18:00, 19:00, 21:00`). Because global thresholds ignore heteroscedasticity (Phase 6 Q4/Q1 ratio = `3.402×`), overnight standby wastage goes undetected while morning/evening spikes dominate.
- **Top test anomaly:** `2010-11-20T18:00:00` — actual **`5.627 kWh`** vs predicted **`1.680 kWh`** (`+3.947 kWh`, `Z = 6.72`, `MAD = 10.16`).

**No bugs hit in Phase 9.** All 35 offline tests passed cleanly.

## 6. Verification Evidence

```text
python -m pytest -v
-> 35 passed in 29.07s

python -m powerpulse.models.anomaly
-> z_cutoff_kwh: 1.7619 | mad_cutoff_kwh: 1.3142
-> test: 37 Z flags (0.747%), 105 MAD flags (2.120%, 180.75 kWh excess)
-> top anomaly: 2010-11-20T18:00:00 (+3.947 kWh, Z=6.72, MAD=10.16)
```

## 7. Post-Exam Review & 3 Interview Q&As

**Q1: Why is MAD's cutoff (`1.3142 kWh`) tighter than Z-score's (`1.7619 kWh`) even though `3.5 > 3.0`?**
A: Classic `std` squares extreme outliers and gets inflated by the heavy right tail (`std = 0.5873` vs MAD-equivalent sigma `0.3954`). That masking effect pushes Z's cutoff much higher than MAD's.

**Q2: Why were 0% of hours flagged between 01:00 and 04:00 while 9.71% were flagged at 07:00?**
A: Phase 6 showed residual variance is 3.4× wider during high-load hours than quiet overnight hours. A single global threshold flags busy morning/evening transitions while missing smaller anomalous overnight loads (e.g., an appliance left running at 03:00).

**Q3: Why must anomaly thresholds be fit strictly on training residuals?**
A: Fitting `mean`, `std`, `median`, or `MAD` on the full dataset leaks test-set spikes into the threshold, understating sensitivity and breaking out-of-sample evaluation.
