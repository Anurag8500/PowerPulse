# Phase 3 — EDA, Saved Plots & Multicollinearity (VIF) Analysis

## 1. Plain-English Objective

Before engineering features or fitting regressions, we need to see what the cleaned household electricity series actually looks like:

- when demand peaks across hours, weekdays, and months (informing cyclical features in Phase 4 and ToU tariffs in Phase 11);
- how total energy splits between the three sub-meters and unmetered load;
- how skewed the target distribution is; and
- which electrical variables are redundant/collinear via **Variance Inflation Factor (VIF)** so OLS doesn't suffer unstable coefficients in Phase 6.

## 2. Files Changed & Code Flow

| File | Purpose |
| --- | --- |
| `src/powerpulse/eda.py` | Computes exact descriptive stats, temporal profiles, energy shares, Pearson correlations, OLS-based VIF (`VIF = 1 / (1 - R^2)`), and saves 4 headless PNG plots (`Agg` backend). |
| `tests/test_eda.py` | 3 offline tests verifying exact VIF math (orthogonal = `1.0`, collinear = `inf`), summary invariants, plot generation, and end-to-end pipeline output. |
| `reports/eda_summary.json` | Saved real-dataset EDA and VIF metrics. |
| `reports/figures/01_daily_energy_timeseries.png` | Daily kWh + 30-day rolling mean (2006–2010). |
| `reports/figures/02_hourly_profiles.png` | Hour-of-day diurnal curve (mean + IQR), weekday mean, monthly daily mean. |
| `reports/figures/03_distribution_and_submetering.png` | Hourly kWh histogram (mean vs median) and energy breakdown bar chart. |
| `reports/figures/04_correlation_and_vif.png` | Pearson correlation heatmap and horizontal VIF chart with `VIF=5` / `VIF=10` thresholds. |
| `README.md` | Updated status line and Phase 0–3 roadmap states. |
| `docs/STUDY_INDEX.md` | Appended Phase 3 summary row. |
| `docs/phase-03-eda-vif.md` | This study guide. |

Data flow:

```text
data/processed/{hourly,daily}_power.csv
  -> compute_eda_summary()
       ├── _summarize_series()     [hourly & daily quantiles + skewness]
       ├── diurnal/weekday/monthly profiles + top-3 peak / bottom-3 off-peak
       ├── sub_metering_shares     [total Wh share across all valid hours]
       ├── Pearson correlation matrix
       └── compute_vif()           [all 7 predictors vs. dropping global_intensity_a]
  -> generate_eda_plots()          [4 PNGs via matplotlib Agg backend]
  -> reports/eda_summary.json
```

## 3. Math & Theory -> Code Mapping

- **Variance Inflation Factor (VIF):**
  For predictor $j$ regressed via OLS (with intercept) on all other predictors $X_{-j}$:
  $$R_j^2 = 1 - \frac{\sum_i (x_{ij} - \hat{x}_{ij})^2}{\sum_i (x_{ij} - \bar{x}_j)^2}, \qquad \text{VIF}_j = \frac{1}{1 - R_j^2}$$
  Implemented in `compute_vif()` ([eda.py](file:///D:/AI-ML_projects/Powerpulse/src/powerpulse/eda.py#L60-L115)) using standardized predictors and `np.linalg.lstsq` for numerical conditioning. Standard rules of thumb: `VIF > 5` = moderate, `VIF > 10` = severe, `VIF = 1` = completely orthogonal.
- **Why VIF explodes for AC power measurements:**
  By physics and our energy balance:
  $$P \approx \frac{V \cdot I \cdot \cos\phi}{1000} \quad\text{and}\quad 1000 \cdot P = S_1 + S_2 + S_3 + E_{\text{unmetered}}$$
  Therefore `global_intensity_a` is nearly an exact linear combination of the four energy components, driving its $R_j^2 = 0.999492$ and $\text{VIF} = 1,968.99$.
- **Pearson correlation:**
  $$r_{xy} = \frac{\sum_i (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_i (x_i - \bar{x})^2}\sqrt{\sum_i (y_i - \bar{y})^2}}$$
  Computed via `h_valid[corr_cols].corr().round(4)` in `compute_eda_summary()`.

## 4. Design Choices & Alternatives Rejected

- **Pure `numpy.linalg.lstsq` VIF instead of requiring `statsmodels`:** `statsmodels` is not installed in the global Python 3.13 environment. Computing exact OLS $R_j^2$ directly in NumPy produces mathematically identical VIF values with zero extra package installs and handles zero-variance or perfectly collinear columns gracefully.
- **Headless `matplotlib.use("Agg")` backend:** Ensures plots render reliably in CI, Windows background shells, and servers with no display attached.
- **Total energy share vs. mean hourly share:** Phase 2 reported `unmetered_share` averaged unweighted across hours (`61.67%`). Phase 3 computes total-energy-weighted share (`sum(component) / sum(total)`), yielding `51.20%` unmetered because low-load overnight hours have near-zero sub-metering.
- **Two VIF views (all 7 vs. without `global_intensity_a`):** Directly demonstrates how removing a single physically redundant predictor resolves severe multicollinearity across the entire feature set.

## 5. Real Dataset Quirks, Bugs Hit & Fixes

**Key real-dataset findings (`reports/eda_summary.json`):**
- **Hourly load (`n = 34,151`):** mean `1.0916`, median `0.8027`, std `0.8976`, min `0.124`, p95 `2.8656`, p99 `3.9267`, max `6.5605` kWh (skewness `1.2974`).
- **Daily load (`n = 1,420`):** mean `26.1872`, median `25.9211`, std `9.9981`, min `4.1716`, max `79.5564` kWh (skewness `0.5658`).
- **Strong seasonal swing (2.6×):** Winter peaks in **Dec (`35.66 kWh/day`)** and **Jan (`35.07 kWh/day`)** vs. summer trough in **Aug (`13.71 kWh/day`)**.
- **Weekend effect:** **Sat (`1.2479 kWh/h`)** and **Sun (`1.2203 kWh/h`)** vs. **Thu (`0.9818 kWh/h`)** (~+25%).
- **Diurnal peak vs. off-peak:** Top 3 peak hours = **`[20, 21, 19]`** (7–10 PM); bottom 3 off-peak = **`[4, 3, 5]`** (3–6 AM, `~0.44 kWh/h`).
- **Total energy shares:** `sub_metering_1_wh` (kitchen) **`6.17%`**, `sub_metering_2_wh` (laundry) **`7.14%`**, `sub_metering_3_wh` (water heater/AC) **`35.50%`**, `unmetered_wh` **`51.20%`**.
- **Target correlation:** `global_intensity_a` correlates **`r = 0.9994`** with `global_active_kwh` — using current-hour `global_intensity_a` to predict current-hour `global_active_kwh` would be trivial target leakage.
- **VIF collapse when dropping `global_intensity_a`:**
  - All 7 predictors: `global_intensity_a` = `1,968.99`, `unmetered_wh` = `593.20`, `sub_metering_3_wh` = `446.53`, `sub_metering_2_wh` = `159.37`, `sub_metering_1_wh` = `115.47`, `voltage_v` = `1.64`, `global_reactive_power_kw` = `1.60`.
  - Without `global_intensity_a`: **all 6 remaining predictors drop below `VIF = 1.21`** (`1.0966` to `1.2025`).

**No bugs hit in Phase 3.** First test run passed 20/20 cleanly.

## 6. Verification Evidence

```text
python -m pytest -v
-> tests\test_clean.py .....                                                [ 25%]
-> tests\test_eda.py ...                                                    [ 40%]
-> tests\test_ingest.py ........                                            [ 80%]
-> tests\test_scaffold.py ....                                              [100%]
-> 20 passed in 11.44s

python -m powerpulse.eda
-> Saved 4 plots in reports/figures/
-> Sub-metering energy shares: {'sub_metering_1_wh': 0.0617, 'sub_metering_2_wh': 0.0714, 'sub_metering_3_wh': 0.355, 'unmetered_wh': 0.512}
-> Top 3 peak hours: [20, 21, 19] | Bottom 3 off-peak hours: [4, 3, 5]
-> Max VIF: 1968.9874 (all 7) -> 1.2025 (without global_intensity_a)
```

## 7. Post-Exam Review & 3 Interview Q&As

**Q1: Why does multicollinearity inflate OLS coefficient variance even when $R^2$ is very high?**
A: The variance of coefficient $\hat{\beta}_j$ is proportional to $\text{VIF}_j = 1 / (1 - R_j^2)$, because $(X^TX)^{-1}$ becomes nearly singular when predictors are almost linearly dependent. Predictions can still look accurate in-sample, while individual slope estimates swing wildly in sign/magnitude and lose interpretability — which is why dropping redundant variables or applying Ridge regularization (Phase 7) matters.

**Q2: Why did total-energy `unmetered_wh` share (51.2%) differ from the Phase 2 mean hourly share (61.7%)?**
A: Unweighted mean of hourly shares weights a 0.3 kWh overnight hour (mostly unmetered, ~95%) the same as a 3.0 kWh evening hour (with kitchen/water-heater running, ~30%). Weighting by total energy (`sum / sum`) gives the true share of the electricity bill.

**Q3: Why can't we use same-hour `global_intensity_a` ($r = 0.9994$) as a forecasting feature?**
A: First, it isn't known at forecast time `t` when predicting `t+1`. Second, even for contemporaneous modeling, $P \approx V \cdot I \cdot \cos\phi$ means current essentially restates the target. Real forecasts must use lagged (`< t`), rolling (`< t`), and calendar features (Phase 4).
