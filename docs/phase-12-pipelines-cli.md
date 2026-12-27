# Phase 12 — Serialized `sklearn` Pipelines (`joblib`) & Inference CLI

## 1. Plain-English Objective

To serve PowerPulse cleanly from both the command line and the Phase 13 FastAPI backend without retraining on every request, Phase 12 bundles all 4 fitted `sklearn` pipelines into `models/` (gitignored `.joblib` files + JSON metadata) and exposes a single `PowerPulsePredictor` class plus a CLI (`python -m powerpulse.cli`) answering all 5 user questions.

## 2. Files Changed & Code Flow

| File | Purpose |
| --- | --- |
| `src/powerpulse/pipeline.py` | `train_and_save_bundle()` (fits & saves 4 pipelines + `bundle_metadata.json`) and `PowerPulsePredictor` (Q1 forecast, Q2 wastage, Q3 risk, Q4 unmetered share, Q5 ToU simulation). |
| `src/powerpulse/cli.py` | Subcommands `train` and `ask --question {all,forecast,wastage,risk,unmetered,tou}` with configurable tariff flags. |
| `tests/test_pipeline.py` | Offline round-trip test: train -> save `joblib` -> reload -> answer all 5 questions -> CLI smoke check. |
| `reports/phase12_bundle_manifest.json` | Git-tracked JSON manifest of the real bundle's hyperparams, thresholds, and PI quantiles (no binaries!). |
| `README.md` | Updated status line and Phase 12 roadmap state. |
| `docs/STUDY_INDEX.md` | Appended Phase 12 summary row. |
| `docs/phase-12-pipelines-cli.md` | This study guide. |

Generated locally (gitignored under `models/`):
- `models/hourly_ridge.joblib` (`alpha=100.0`)
- `models/daily_ridge.joblib` (`alpha=100.0`)
- `models/monthly_ridge.joblib` (`alpha=31.6228`)
- `models/risk_logreg.joblib` (unweighted calibrated LR, `C=0.0316228`, best Brier score `0.0358`)
- `models/bundle_metadata.json`

## 3. Math & Theory -> Code Mapping

No new model equations are introduced; Phase 12 packages the exact Phase 7–11 pipelines inside `sklearn.pipeline.Pipeline` objects so scaling (`StandardScaler`) and inference stay atomically coupled at prediction time:
$$\hat{y} = f\!\left(\frac{\mathbf{x} - \boldsymbol{\mu}_{\text{tr}}}{\boldsymbol{\sigma}_{\text{tr}}}\right)$$
Train-only anomaly cutoffs (`z_cutoff = 1.7619`, `mad_cutoff = 1.3142`), `high_usage_threshold_kwh = 2.397`, and validation empirical PI quantiles are saved explicitly in `bundle_metadata.json`.

## 4. Design Choices & Alternatives Rejected

- **Keep `.joblib` binaries out of git (`models/*` gitignored) and commit only `reports/phase12_bundle_manifest.json`:** Matches `AGENTS.md` Rule 1 while keeping bundle configuration auditable.
- **Unweighted Logistic Regression for serving Q3 probabilities:** Phase 10 proved unweighted LR achieved the best calibration (Brier `0.0358` vs `0.0913` balanced), which matters when displaying real probabilities to users.
- **Single `PowerPulsePredictor` shared by CLI and FastAPI (Phase 13):** Avoids duplicating feature ordering, threshold logic, or model loading.

## 5. Real Dataset Quirks, Bugs Hit & Fixes

**Bug caught and fixed during testing:**
- `test_train_save_reload_and_answer_all_questions` failed with `TypeError: float() argument must be a string or a real number, not 'Series'`.
- **Root cause:** `list(DAILY_FEATURE_COLUMNS) + list(MONTHLY_FEATURE_COLUMNS)` contained overlapping column names (e.g., `lag_1d`, `month_sin`), so `d_valid` had duplicate columns and indexing `daily_row[c]` returned a 2-element `Series`.
- **Fix:** Deduplicated with `list(dict.fromkeys(...))` in `answer_all_questions()` ([pipeline.py](file:///D:/AI-ML_projects/Powerpulse/src/powerpulse/pipeline.py#L337-L340)).

**Real CLI output (`as_of: 2010-11-26T20:00:00`):**
- **Q1 Forecast:** next hour `1.8433 kWh`; next day `26.869 kWh` (80% PI `[20.553, 34.062]`, 95% PI `[15.787, 38.890]`); next 30d `914.56 kWh` (80% PI `[827.28, 1001.62]`).
- **Q2 Wastage:** actual `1.1637` vs expected `1.8433` (`-0.6796 kWh`), `is_wastage_mad = false`.
- **Q3 Risk:** `27.26%` probability (`elevated`, threshold `2.397 kWh`).
- **Q4 Unmetered (last 7d):** `193.21 kWh` (`unmetered = 55.40%`, `sub_3 = 32.15%`, `sub_1 = 7.42%`, `sub_2 = 5.03%`).
- **Q5 ToU (30% shift):** `\$173.03/yr` vs ToU baseline, `-\$96.41/yr` vs flat (`break_even = 46.71%`).

## 6. Verification Evidence

```text
python -m pytest -v
-> 40 passed, 6 warnings in 9.41s

python -m powerpulse.cli train
-> Saved 4 joblib artifacts + bundle_metadata.json + reports/phase12_bundle_manifest.json

python -m powerpulse.cli ask --question all --shift-fraction 0.30
-> Returned clean JSON answering q1_forecast, q2_wastage, q3_high_usage_risk, q4_unmetered_last_7d, q5_tou_savings
```

## 7. Post-Exam Review & 3 Interview Q&As

**Q1: Why serialize the full `sklearn.pipeline.Pipeline` (scaler + estimator) instead of saving only the model weights?**
A: Saving scaler and model separately invites silent train/serving skew (e.g., loading the wrong scaler or forgetting to standardize). Atomic `Pipeline` serialization guarantees inference applies the exact training mean and std.

**Q2: Why store thresholds and PI quantiles in `bundle_metadata.json` alongside `.joblib` files?**
A: Those numbers are learned state from training/calibration splits (not hardcoded constants) and are human-readable in JSON, making the bundle auditable, reproducible, and easy to inspect in CI or API health endpoints.

**Q3: Why keep `.joblib` files out of git?**
A: Binary pickle/joblib files bloat repository history, cannot be diffed cleanly, and pose arbitrary-code-execution risks if untrusted files are committed. Rebuilding them deterministically via `powerpulse.cli train` is safer and keeps the repo lightweight.
