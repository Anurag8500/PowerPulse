# Phase 4 — Chronological Split & Leak-Free Feature Engineering

## 1. Plain-English Objective

Forecasting models need rich historical context (recent usage, yesterday's same hour, last week's same hour, rolling level/volatility, previous-hour sub-metering, and calendar cycles) **without ever peeking at the answer or future timestamps**. Phase 4 builds:

1. a 23-feature hourly matrix computed strictly on a regular 1-hour clock grid where row `t` only sees sensor readings `< t`;
2. an automated **perturbation leakage test** proving future mutations cannot affect past/present features; and
3. a strict **70% / 15% / 15% chronological train/val/test split** with zero shuffling.

## 2. Files Changed & Code Flow

| File | Purpose |
| --- | --- |
| `src/powerpulse/features/time_features.py` | `build_hourly_features()`, `chronological_split()`, `verify_no_leakage()`, `run_feature_pipeline()`, and CLI. |
| `tests/test_features.py` | 5 offline unit tests covering exact lag/rolling values, unit-circle cyclical identity, gap alignment, perturbation leakage test, chronological split ordering, and end-to-end persistence. |
| `reports/feature_summary.json` | Exact real-dataset row counts, feature list, leakage check result, and split statistics. |
| `README.md` | Updated status line and Phase 4 roadmap state. |
| `docs/STUDY_INDEX.md` | Appended Phase 4 summary row. |
| `docs/phase-04-features-split.md` | This study guide. |

Generated locally (gitignored):
- `data/processed/hourly_features.csv` (`33,009` rows × 24 columns: 23 features + `global_active_kwh`)

Data flow:

```text
data/processed/hourly_power.csv (34,589 rows)
  -> verify_no_leakage()         [mutates sensor cols >= t_cut, asserts features <= t_cut unchanged]
  -> build_hourly_features()     [reindex to 1h grid -> lags, shifted rolling, lag-1 electrical, sin/cos]
  -> dropna()                    [33,009 clean modeling rows]
  -> chronological_split()       [70% train / 15% val / 15% test, strictly ordered]
  -> data/processed/hourly_features.csv + reports/feature_summary.json
```

## 3. Math & Theory -> Code Mapping

Implemented in [time_features.py](file:///D:/AI-ML_projects/Powerpulse/src/powerpulse/features/time_features.py#L51-L114):

- **Shifted lags (strictly past timestamps):**
  $$\text{lag}_k(t) = y_{t-k}, \quad k \in \{1, 2, 3, 24, 168\}$$
  Implemented with `y.shift(lag)` on a regular 1-hour `date_range` index.
- **Shifted rolling mean & std (window ends at $t - 1$):**
  $$\bar{y}_{w}(t) = \frac{1}{w}\sum_{i=1}^{w} y_{t-i}, \qquad s_{w}(t) = \sqrt{\frac{1}{w-1}\sum_{i=1}^{w}(y_{t-i} - \bar{y}_{w}(t))^2}$$
  Implemented via `y_past = y.shift(1)` followed by `.rolling(w, min_periods=...).mean()` / `.std(ddof=1)` for $w \in \{6, 24, 168\}$.
- **Lag-1 electrical context:**
  Voltage, reactive power, sub-meters 1–3, and `unmetered_wh` are all shifted by `1` hour (`shift(1)`). Same-hour `global_intensity_a` is excluded completely (VIF = `1,968.99`, $r = 0.9994$ from Phase 3).
- **Cyclical calendar encodings:**
  $$x_{\sin}(t) = \sin\!\left(\frac{2\pi\, c(t)}{P}\right), \qquad x_{\cos}(t) = \cos\!\left(\frac{2\pi\, c(t)}{P}\right)$$
  with $P = 24$ for hour ($0..23$), $P = 7$ for day of week ($0..6$), and $P = 12$ for month minus 1 ($0..11$). Satisfies $x_{\sin}^2 + x_{\cos}^2 = 1$ and preserves wrap-around continuity (23:00 sits next to 00:00; Dec sits next to Jan).
- **Leakage invariance proof:**
  For any cutoff $t_{\text{cut}}$, replacing all sensor values for $t \ge t_{\text{cut}}$ with `999.0` must satisfy:
  $$\mathbf{X}_{\le t_{\text{cut}}}(\mathbf{y}) \equiv \mathbf{X}_{\le t_{\text{cut}}}(\tilde{\mathbf{y}})$$
  Checked automatically in `verify_no_leakage()`.

## 4. Design Choices & Alternatives Rejected

- **Reindex to a regular 1-hour grid before shifting:** If invalid rows were dropped first, `y.shift(24)` across a 5-hour outage would silently read 29 hours ago. Reindexing guarantees `lag_24h` always means exactly 24 clock hours ago.
- **Cyclical `sin/cos` over raw integers (`hour=0..23`):** Linear models treat `hour=23` and `hour=0` as maximally far apart when raw integers are used. `sin/cos` pairs map them adjacently on the unit circle while keeping only 2 features per cycle (vs. 24 + 7 + 12 = 43 one-hot columns).
- **Strict 70/15/15 chronological split over random `train_test_split`:** Random splitting lets a model memorize neighboring hours around every test point, wildly inflating validation scores. Chronological splitting faithfully mimics predicting unseen future months.
- **Partial rolling `min_periods` (`4/6`, `18/24`, `120/168`):** Avoids losing an entire week of rows around a single 1-hour outage while still requiring >= 70% window coverage.

## 5. Real Dataset Quirks, Bugs Hit & Fixes

**Real-dataset split numbers (`reports/feature_summary.json`):**
- `34,589` hourly rows -> **`33,009`** complete feature rows (`1,580` dropped for 168h warmup + outage gaps propagating through lags).
- `leakage_perturbation_check_passed`: **`true`**.
- **Train (70%):** `23,106` rows (`2006-12-23T18:00:00` -> `2009-09-04T13:00:00`), target mean **`1.0863 kWh`**, std **`0.9299`**.
- **Val (15%):** `4,951` rows (`2009-09-04T14:00:00` -> `2010-04-11T20:00:00`), target mean **`1.2326 kWh`** (**+13.5%** vs train — dominated by autumn/winter heating!), std **`0.8908`**.
- **Test (15%):** `4,952` rows (`2010-04-11T21:00:00` -> `2010-11-26T20:00:00`), target mean **`0.9611 kWh`** (**-11.5%** vs train — spring/summer/autumn!), std **`0.7084`**.
- This seasonal distribution shift is a classic real-world time-series challenge that makes `month_sin/cos` and `lag_168h` essential and keeps evaluation honest.

**No bugs hit in Phase 4.** All 25 offline tests passed on the first run.

## 6. Verification Evidence

```text
python -m pytest -v
-> tests\test_clean.py .....                                                [ 20%]
-> tests\test_eda.py ...                                                    [ 32%]
-> tests\test_features.py .....                                             [ 52%]
-> tests\test_ingest.py ........                                            [ 84%]
-> tests\test_scaffold.py ....                                              [100%]
-> 25 passed in 45.97s

python -m powerpulse.features.time_features --save-summary reports/feature_summary.json
-> hourly_input_rows: 34,589 | feature_rows_after_dropna: 33,009 | num_features: 23
-> leakage_perturbation_check_passed: true
-> train: 23,106 (mean 1.0863) | val: 4,951 (mean 1.2326) | test: 4,952 (mean 0.9611)
```

## 7. Post-Exam Review & 3 Interview Q&As

**Q1: How do you prove programmatically that a time-series feature pipeline has no lookahead leakage?**
A: Use a perturbation/invariance test: pick a cutoff timestamp `t_cut`, corrupt all raw sensor values at `t >= t_cut` (e.g., set them to `999.0`), rebuild features, and assert that every feature row at `t <= t_cut` is identical to the original. If even one unshifted rolling mean or forward-fill leaked across `t_cut`, the assertion fails immediately.

**Q2: Why shift `y` by 1 *before* calling `.rolling(24).mean()`?**
A: In pandas, `y.rolling(24).mean()` includes the current row `y[t]` inside the window `[t-23, ..., t]`, which is direct target leakage when predicting `y[t]`. Shifting first (`y.shift(1).rolling(24).mean()`) puts the window strictly at `[t-24, ..., t-1]`.

**Q3: Why is the validation set mean (1.2326 kWh) higher than the test set mean (0.9611 kWh) in our chronological split?**
A: Because the 15% validation slice spans Sept 2009 to Apr 2010 (mostly winter heating season), while the final 15% test slice spans Apr 2010 to Nov 2010 (mostly spring/summer). Real chronological splits expose non-stationary seasonal shift that random shuffling hides.
