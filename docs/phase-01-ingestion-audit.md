# Phase 1 — Dataset Download, Load & Raw Audit

## 1. Plain-English Objective

Before cleaning, resampling, or modeling, we need a reproducible way to:

1. download and extract the official UCI Individual Household Electric Power Consumption dataset into `data/raw/` (gitignored), without manual browser steps;
2. load it safely with explicit types, delimiter, missing-value markers, and schema validation; and
3. audit the **real** 2,075,259-row file for missingness patterns, timestamp continuity, duplicates, negative readings, and energy-balance violations.

Phase 1 performs **no cleaning or imputation** — it records the raw ground truth so Phase 2 decisions are backed by exact numbers.

## 2. Files Changed & Code Flow

| File | Purpose |
| --- | --- |
| `src/powerpulse/data/ingest.py` | Streaming downloader with safe zip extraction, strict raw loader, audit engine, report formatter, JSON writer, and CLI (`python -m powerpulse.data.ingest`). |
| `tests/test_ingest.py` | 8 offline unit tests covering loader validation, exact audit counts on the synthetic fixture, synthetic duplicates/gaps/sub-metering excess, idempotent download, mocked zip extraction, and JSON/report output. |
| `reports/raw_audit.json` | Saved exact JSON audit output from the real 2,075,259-row UCI dataset. |
| `docs/STUDY_INDEX.md` | Appended Phase 1 summary row. |
| `docs/phase-01-ingestion-audit.md` | This study guide. |

Data flow:

```text
UCI ZIP URL (https://archive.ics.uci.edu/static/public/235/...)
  -> download_raw_dataset()       [streams to _download_tmp.zip, deletes zip after extract]
  -> _extract_raw_member()        [checks resolved path is inside dest_dir]
  -> data/raw/household_power_consumption.txt  (126.80 MB, gitignored)
  -> load_raw_dataframe()         [sep=';', na_values=('?',), schema check, %d/%m/%Y %H:%M:%S]
  -> audit_raw_dataframe()        [continuity, missingness, summary stats, unmetered balance]
  -> reports/raw_audit.json + console summary
```

## 3. Math & Theory -> Code Mapping

No ML models are trained in Phase 1; the audit uses exact descriptive and energy-balance checks in [ingest.py](file:///D:/AI-ML_projects/Powerpulse/src/powerpulse/data/ingest.py#L106-L197):

- **Expected 1-minute grid length (inclusive):**
  $$N_{\text{expected}} = \left\lfloor \frac{t_{\max} - t_{\min}}{60\text{ s}} \right\rfloor + 1, \quad N_{\text{missing\_ts}} = N_{\text{expected}} - |\text{unique}(t)|$$
  Implemented at lines 163–167 of `ingest.py`.
- **Missingness percentage per column:**
  $$\text{pct}_j = \frac{\sum_{i=1}^{N} \mathbb{1}[x_{ij} \text{ is NaN}]}{N} \times 100$$
  Implemented at lines 124–128.
- **Sample standard deviation (Bessel-corrected, `ddof=1`):**
  $$s = \sqrt{\frac{1}{n-1}\sum_{i=1}^{n}(x_i - \bar{x})^2}$$
  Implemented via `series.std(ddof=1)` at line 141.
- **Energy balance check (Wh/min):**
  $$E_{\text{unmetered},i} = \left(P_i \times \frac{1000}{60}\right) - (S_{1,i} + S_{2,i} + S_{3,i})$$
  Flagged as violating physical non-negativity when $E_{\text{unmetered},i} < -10^{-6}$ (lines 150–155).

## 4. Design Choices & Alternatives Rejected

- **Idempotent streaming download with temp zip cleanup:** Downloading via `requests.get(..., stream=True)` in 1 MB chunks avoids holding the entire archive in RAM; skipping download when `household_power_consumption.txt` exists avoids wasting bandwidth; deleting `_download_tmp.zip` in a `finally` block avoids leftover archives.
- **Safe zip member extraction (`_extract_raw_member`):** Checking `target.resolve().is_relative_to(dest_root)` protects against Zip Slip path traversal if an archive were ever unexpected.
- **Explicit `dtype={"Date": str, "Time": str}` + `pd.to_numeric(..., errors="coerce")`:** Prevents pandas mixed-type warnings and guarantees numeric columns are always floating-point even if a file contains unexpected non-numeric tokens.
- **Exact `format="%d/%m/%Y %H:%M:%S"`:** Much faster than generic date parsing on 2,075,259 rows and avoids US month/day swapping bugs (`01/12/2007` = Dec 1, not Jan 12).
- **Keep `load_raw_dataframe` offline-testable via `path` argument:** Every function accepts an explicit path or DataFrame so `tests/test_ingest.py` runs in ~3.2 s using `tests/fixtures/synthetic_household_power.txt` and `unittest.mock.patch`.

## 5. Real Dataset Quirks, Bugs Hit & Fixes

**Real UCI dataset findings (exact audit numbers from `reports/raw_audit.json`):**
- File size: **126.80 MB** (132,960,755 bytes) unzipped; **354.16 MB** in memory as a pandas DataFrame with parsed `timestamp`.
- Rows: **2,075,259** spanning **2006-12-16 17:24:00 -> 2010-11-26 21:02:00** (~3.94 years).
- Perfect 1-minute timestamp grid: `is_monotonic_increasing = True`, `duplicate_timestamps = 0`, `expected_1min_rows = 2,075,259`, `missing_timestamps_count = 0`.
- Missingness is **100% all-or-nothing**: **25,979** rows (**1.2518%**) have `?` in **all 7 numeric columns simultaneously**, and **0** rows have partial missingness. That means the dataset has outage/logging-gap blocks rather than isolated sensor dropouts — important for Phase 2 imputation choices!
- **Negative `unmetered_wh` quirk:** **1,050** complete rows have `Sub_metering_1 + Sub_metering_2 + Sub_metering_3 > Global_active_power * 1000 / 60`, with minimum `unmetered_wh = -2.4` Wh/min (mean `9.3147` Wh/min). Zero raw numeric columns are negative. This is caused by rounding/quantization and slight meter synchronization lag — Phase 2 will explicitly decide whether to clip negative `unmetered_wh` to `0` and record a diagnostic flag.
- Strong right skew in load: `Global_active_power` median is **0.602 kW**, mean is **1.0916 kW** (1.81× median), max is **11.122 kW** (`std = 1.0573 kW`).

**Environment issues hit:**
- Standard sandbox blocks outbound DNS/network (`socket.gaierror: [Errno 11001] getaddrinfo failed`), so only the single `--download` command ran outside the sandbox; auditing and pytest ran cleanly inside the sandbox.

## 6. Verification Evidence

```text
python -m pytest -v
-> collected 12 items
-> tests\test_ingest.py ........                                            [ 66%]
-> tests\test_scaffold.py ....                                              [100%]
-> 12 passed in 3.22s

python -m powerpulse.data.ingest --audit --save-json reports/raw_audit.json
-> Rows: 2,075,259 | Columns: 10 | Memory: 354.16 MB
-> Range: 2006-12-16T17:24:00 -> 2010-11-26T21:02:00
-> Monotonic: True | Duplicates: 0 | Expected 1-min rows: 2,075,259 | Missing timestamps: 0
-> Full-numeric-missing rows: 25,979 | Partial-missing rows: 0
-> Sub-metering > total Wh/min rows: 1,050 | Min unmetered Wh/min: -2.4 | Mean unmetered Wh/min: 9.3147
```

Numeric summary (min / median / mean / max / std):
- `Global_active_power`: `0.076` / `0.602` / `1.0916` / `11.122` / `1.0573`
- `Global_reactive_power`: `0.0` / `0.1` / `0.1237` / `1.39` / `0.1127`
- `Voltage`: `223.2` / `241.01` / `240.8399` / `254.15` / `3.24`
- `Global_intensity`: `0.2` / `2.6` / `4.6278` / `48.4` / `4.4444`
- `Sub_metering_1`: `0.0` / `0.0` / `1.1219` / `88.0` / `6.153`
- `Sub_metering_2`: `0.0` / `0.0` / `1.2985` / `80.0` / `5.822`
- `Sub_metering_3`: `0.0` / `1.0` / `6.4584` / `31.0` / `8.4372`

## 7. Post-Exam Review & 3 Interview Q&As

**Q1: What did the raw audit reveal about missingness, and how does it change your imputation strategy?**
A: All 25,979 missing readings (1.2518%) are full-row outages where all 7 numeric sensors are `?` simultaneously, with 0 partial-missing rows and 0 missing timestamps. That means you cannot cross-impute `Global_active_power` from `Voltage` and `Global_intensity` on those rows — you must use time-aware handling (e.g., short-gap interpolation vs. dropping/flagging multi-hour outage blocks so downstream forecasting doesn't hallucinate flat load).

**Q2: Why can `Sub_metering_1 + Sub_metering_2 + Sub_metering_3` exceed `Global_active_power * 1000 / 60` on 1,050 rows?**
A: The sub-meters and main meter are separate physical sensors with integer Wh quantization and slight sampling/clock skew. Over 2,049,280 valid rows, 1,050 rows (0.05%) dip slightly negative, down to `-2.4` Wh/min. Auditing this early lets Phase 2 decide transparently whether to flag those rows and clip `unmetered_wh` at `0` for physical energy accounting.

**Q3: Why pass `format="%d/%m/%Y %H:%M:%S"` explicitly to `pd.to_datetime` instead of letting pandas infer it?**
A: Ambiguous strings like `01/12/2007` can silently swap day and month under default inference, destroying chronological order and seasonality. Specifying the exact format eliminates ambiguity and parses 2M+ timestamps significantly faster in C.
