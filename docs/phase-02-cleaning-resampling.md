# Phase 2 — Cleaning, Validation & Resampling

## 1. Plain-English Objective

Raw 1-minute readings (2,075,259 rows) are noisy, contain 25,979 full-row sensor outages, and use power units (kW) alongside energy units (Wh/min). Phase 2 turns the raw log into physically consistent, coverage-gated **hourly** (`34,589` rows) and **daily** (`1,442` rows) time series without introducing lookahead leakage.

## 2. Files Changed & Code Flow

| File | Purpose |
| --- | --- |
| `src/powerpulse/data/clean.py` | `clean_minute_data()`, `resample_to_hourly()`, `resample_to_daily()`, `validate_resampled()`, `save_dataframe()`, `run_cleaning_pipeline()`, and CLI. |
| `tests/test_clean.py` | 5 offline unit tests covering exact energy balance on the fixture, negative `unmetered_wh` clipping, low-coverage hour masking, deduplication + gap insertion, pipeline persistence, and threshold validation. |
| `reports/cleaning_summary.json` | Exact real-dataset cleaning and validation metrics. |
| `docs/STUDY_INDEX.md` | Appended Phase 2 summary row. |
| `docs/phase-02-cleaning-resampling.md` | This study guide. |

Generated locally (gitignored under `data/processed/`):
- `data/processed/hourly_power.csv` (`34,589` rows)
- `data/processed/daily_power.csv` (`1,442` rows)

Data flow:

```text
load_raw_dataframe()
  -> clean_minute_data()     [sort, dedup, regular 1min grid, energy balance, clip negative unmetered_wh]
  -> resample_to_hourly()    [valid-row filter, mean * 60min scaling, >= 45/60 coverage gate]
  -> resample_to_daily()     [mean * 24h scaling, >= 18/24 coverage gate]
  -> validate_resampled()    [monotonic/unique index, non-negativity, balance diff check]
  -> data/processed/{hourly,daily}_power.csv + reports/cleaning_summary.json
```

## 3. Math & Theory -> Code Mapping

Implemented in [clean.py](file:///D:/AI-ML_projects/Powerpulse/src/powerpulse/data/clean.py#L34-L212):

- **1-minute energy balance (Wh/min):**
  $$E_{\text{total},t} = P_t \times \frac{1000}{60}, \quad E_{\text{sub},t} = S_{1,t} + S_{2,t} + S_{3,t}$$
  $$E_{\text{unmetered},t} = \max\left(0,\; E_{\text{total},t} - E_{\text{sub},t}\right)$$
  Mapped to `total_wh_per_min`, `sub_total_wh_per_min`, and `raw_unmetered_wh_per_min.clip(lower=0.0)` at lines 68–84.

- **Unbiased hourly aggregation with coverage gating ($\ge 45/60$ valid minutes):**
  If hour $h$ has valid index set $V_h$ with $|V_h| \ge 45$:
  $$\text{kWh}_h = \frac{1}{|V_h|}\sum_{t \in V_h} P_t \times 1\text{ h}, \qquad E_{\text{sub},j,h} = \left(\frac{1}{|V_h|}\sum_{t \in V_h} S_{j,t}\right)\times 60$$
  For a full hour ($|V_h| = 60$), this equals the exact sum of minute energies. For a slightly incomplete hour (e.g., 55/60 valid minutes), scaling the valid mean avoids artificially undercounting energy by 8.3%. Hours with $|V_h| < 45$ are masked to `NaN`.

- **Daily aggregation with coverage gating ($\ge 18/24$ valid hours):**
  $$\text{kWh}_d = \left(\frac{1}{|H_d|}\sum_{h \in H_d} \text{kWh}_h\right)\times 24$$
  Implemented at lines 173–190; days with $|H_d| < 18$ are masked to `NaN`.

- **Unmetered share:**
  $$\text{share}_h = \frac{E_{\text{unmetered},h}}{1000 \times \text{kWh}_h} \in [0, 1]$$

## 4. Design Choices & Alternatives Rejected

- **No cross-time linear interpolation at 1-minute resolution:** Interpolating across future readings leaks future information into past outages and fabricates smooth synthetic curves during multi-hour blackouts. Masking low-coverage intervals to `NaN` preserves strict chronological integrity; any model-specific imputation later will be fit strictly on training data.
- **Mean-scaled resampling over raw `.sum(min_count=1)`:** Raw sums silently turn a 45-minute hour into 75% of its true load and a 5-minute hour into a fake anomaly. Pairing `mean * period` with a 75% coverage gate (`45/60` min, `18/24` h) prevents both failure modes.
- **Clip negative `unmetered_wh` to `0.0` while recording `sub_exceeds_total`:** Only 1,050 / 2,049,280 valid minutes (0.05%) dip negative (min `-2.4` Wh/min) due to quantization/sync skew. Clipping keeps physical energy non-negative while `sub_exceeds_total_mins` retains visibility into affected hours.
- **CSV default instead of Parquet:** `pyarrow` and `fastparquet` are not installed in the current Python 3.13 environment. `save_dataframe()` writes clean CSVs by default and automatically supports `.parquet` if a parquet engine is installed later.
- **Default assumption:** Used 75% coverage thresholds (`min_valid_minutes=45`, `min_valid_hours=18`), retaining 98.73% of hours and 98.47% of days.

## 5. Real Dataset Quirks, Bugs Hit & Fixes

**Bug caught and fixed during testing:**
- On the first test run, `test_clean_and_resample_synthetic_fixture` failed with `hourly_max_balance_diff_wh = 0.8936` instead of `0.0`.
- **Root cause:** Row 145 (`17/12/2006 01:25:00`) has a partial missing `Sub_metering_2 = ?`. Taking `grouped["Global_active_power"].mean()` averaged over 59 minutes while `grouped["unmetered_wh"].mean()` averaged over 58 minutes, creating a denominator mismatch.
- **Fix:** Filtered to `valid_grouped = minute_df[minute_df["is_valid"]].resample("h")` in `resample_to_hourly()` so all energy-balance columns always share the exact same valid-minute denominator. After the fix, the fixture balance diff dropped to `0.0`.
- Also fixed a test assertion in `test_clean_clips_negative_unmetered_and_masks_low_coverage_hour` that checked all 90 rows instead of splitting hour 0 (`0.0 Wh/min`) and hour 1 (`20.0 Wh/min`).

**Real UCI dataset numbers (`reports/cleaning_summary.json`):**
- `minute_rows`: `2,075,259` (`2,049,280` valid, `25,979` missing, `0` duplicates, `0` gaps inserted)
- `sub_metering_exceeds_total_clipped`: `1,050` rows (min raw `unmetered_wh = -2.4` Wh/min)
- **Hourly:** `34,589` total rows -> `34,151` valid (**98.7337%**), `438` invalid/outage hours masked to `NaN`
  - Mean: `1.0916 kWh`, Max: `6.5605 kWh`
  - Mean `unmetered_wh`: `558.8691 Wh` (**61.67%** of household consumption is outside the 3 sub-meters!)
  - Max hourly balance diff: `2.7667 Wh` (from clipping minor negative readings)
- **Daily:** `1,442` total rows -> `1,420` valid (**98.4743%**), `22` invalid/outage days masked to `NaN`
  - Mean: `26.1872 kWh/day`, Min: `4.1716 kWh/day`, Max: `79.5564 kWh/day`

## 6. Verification Evidence

```text
python -m pytest -v
-> tests\test_clean.py .....                                                [ 29%]
-> tests\test_ingest.py ........                                            [ 76%]
-> tests\test_scaffold.py ....                                              [100%]
-> 17 passed in 1.78s

python -m powerpulse.data.clean --save-summary reports/cleaning_summary.json
-> valid_hourly_rows: 34,151 / 34,589 (98.7337%)
-> valid_daily_rows:  1,420 / 1,442  (98.4743%)
-> hourly_mean_kwh: 1.0916 | daily_mean_kwh: 26.1872 | unmetered_share: 0.6167
```

## 7. Post-Exam Review & 3 Interview Q&As

**Q1: Why is `sum()` dangerous when resampling power time series with missing minutes?**
A: If an hour only contains 40 valid 1-minute readings and 20 NaNs, `sum()` undercounts that hour by ~33%, creating fake dips that look like anomalies or distort lag features. Using `mean(valid_kW) * 1 h` with a minimum coverage threshold (`>= 45/60`) gives an unbiased estimate for near-complete hours and masks outage hours to `NaN`.

**Q2: What bug did your unit test catch in `resample_to_hourly`?**
A: When a single sub-meter was missing on one row while `Global_active_power` was present, separate column `.mean()` calls used different row denominators (59 vs. 58 minutes), breaking the energy balance by `0.89 Wh`. Filtering to `is_valid` rows before resampling guaranteed every energy-balance column shares the exact same denominator.

**Q3: Why is `unmetered_share` ~61.67% on this household?**
A: The three UCI sub-meters only cover (1) kitchen appliances, (2) laundry room, and (3) electric water heater + AC. Lighting, refrigerators, heating/electronics, computers, and wall outlets across the rest of the house are not individually sub-metered and therefore fall into `unmetered_wh`.
