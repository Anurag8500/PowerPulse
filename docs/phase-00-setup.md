# Phase 0 — Repository Scaffold & Offline Fixture

## 1. Plain-English Objective

Before downloading 2 million rows or training any model, PowerPulse needs a clean, reproducible repository layout that:

- prevents raw datasets, serialized models, caches, and secrets from ever being committed;
- centralizes file paths, UCI metadata, and raw schema constants in one typed module;
- preserves required **CC BY 4.0** attribution for the UCI dataset; and
- supplies a tiny offline synthetic fixture so automated tests and CI run without network access or oversized binaries.

No models are trained in Phase 0; this phase sets up the engineering guardrails for Phases 1–15.

## 2. Files Changed & Code Flow

| File | Purpose |
| --- | --- |
| `.gitignore` | Blocks `data/raw/*`, `data/processed/*`, `models/*`, `*.joblib`, `*.parquet`, `.venv/`, `__pycache__/`, caches, and `.env` while keeping `.gitkeep` placeholders. |
| `pyproject.toml` | Single source of truth for package metadata (`powerpulse` v0.1.0, Python >= 3.11), core/optional dependencies, `src/` discovery, `pytest` config (`pythonpath = ["src"]`), and `ruff` rules. |
| `requirements.txt` / `requirements-dev.txt` | Pip-compatible dependency files mirroring `pyproject.toml` for users who install via `pip -r`. |
| `README.md` | Project overview, the 5 user questions, 15-phase roadmap, quickstart, integrity rules, and UCI CC BY 4.0 attribution (DOI `10.24432/C58K54`). |
| `src/powerpulse/__init__.py` | Package entry point exporting `__version__ = "0.1.0"`. |
| `src/powerpulse/config.py` | Centralized `pathlib.Path` roots, UCI URLs/DOI, `;` delimiter, `?` missing token, exact 9 raw column names, and physical unit conversion constants (`KW_TO_WH_PER_MINUTE`). |
| `src/powerpulse/{data,features,models,simulation}/__init__.py` | Empty subpackage placeholders establishing module boundaries for Phases 1–11. |
| `data/{raw,processed}/.gitkeep`, `models/.gitkeep`, `reports/figures/.gitkeep` | Preserves expected directory hierarchy in git without tracking generated outputs. |
| `tests/fixtures/synthetic_household_power.txt` | 180-row (11,286-byte) deterministic semicolon-delimited fixture crossing midnight (`16/12/2006 23:00:00` to `17/12/2006 01:59:00`). |
| `tests/test_scaffold.py` | 4 offline `pytest` checks covering package metadata/constants, fixture schema and quirks, attribution/index presence, and `git check-ignore` rules. |
| `docs/STUDY_INDEX.md` | Running phase-by-phase index linking every study guide and main metric. |
| `docs/phase-00-setup.md` | This study guide. |

Data flow in Phase 0 is minimal:

```text
tests/test_scaffold.py
  ├── imports powerpulse.config (paths, delimiter, na_values, schema, unit constants)
  ├── parses tests/fixtures/synthetic_household_power.txt via pandas.read_csv
  ├── checks README.md attribution & docs/STUDY_INDEX.md existence
  └── verifies .gitignore behavior using `git check-ignore -q`
```

## 3. Math & Theory -> Code Mapping

No ML models are fit in Phase 0, so the only domain equations introduced are the physical unit conversions used by the UCI energy balance and stored as constants in `src/powerpulse/config.py`:

- **1-minute active power to energy (kW -> Wh/min):**
  Each reading averages active power $P$ in kilowatts over $\Delta t = 1\text{ min} = \frac{1}{60}\text{ h}$, so energy in watt-hours is:
  $$E_{\text{total}} = P \times \frac{1000\text{ W/kW}}{60\text{ min/h}}$$
  Mapped to `KW_TO_WH_PER_MINUTE = WATTS_PER_KILOWATT / MINUTES_PER_HOUR` in [config.py](file:///D:/AI-ML_projects/Powerpulse/src/powerpulse/config.py#L51-L53).

- **Unmetered household energy balance (Wh/min):**
  The three sub-meters already report active energy in Wh/min. Residual (unmetered) active energy is:
  $$E_{\text{unmetered}} = E_{\text{total}} - (S_1 + S_2 + S_3) \ge 0$$
  Verified on complete fixture rows in `test_synthetic_fixture_schema_and_quirks` ([test_scaffold.py](file:///D:/AI-ML_projects/Powerpulse/tests/test_scaffold.py#L46-L49)) with tolerance `-1e-6` for floating-point rounding.

- **Synthetic AC apparent power consistency (used only to generate the fixture):**
  For realistic test numbers, apparent power $S = P / \cos\phi$, reactive power $Q = \sqrt{S^2 - P^2}$, and current $I = 1000 S / V$, with power factor $\cos\phi \in [0.93, 0.98]$.

## 4. Design Choices & Alternatives Rejected

- **`src/` layout over flat package layout:** Placing code under `src/powerpulse/` prevents tests from accidentally importing an uninstalled working-directory folder instead of the package layout and keeps packaging clean for `setuptools` and FastAPI later.
- **180-row static text fixture (11 KB) over committing a large multi-week raw file:** 180 1-minute rows are human-inspectable in diffs, cross midnight (2 calendar dates), include both full-row and single-column `?` gaps, and contain a 10-minute appliance burst (`23:10`–`23:19`). Later phases needing 30+ days for weekly lags (`lag_168`) or monthly rollups can synthesize DataFrames programmatically in pytest fixtures instead of bloating git history.
- **Single source of truth in `pyproject.toml` plus `requirements*.txt`:** Modern tooling reads `pyproject.toml`, while `requirements.txt` and `requirements-dev.txt` stay available for simple `pip install -r` workflows.
- **Directory `.gitkeep` with `dir/*` + `!dir/.gitkeep` in `.gitignore`:** Ignoring `dir/` outright prevents negation from tracking `.gitkeep`; using `dir/*` keeps empty output directories visible without risking accidental commits of raw data or `.joblib` models.
- **Default assumption (documented per `AGENTS.md`):** Initialized git with default branch `main`, package license set to `MIT` in `pyproject.toml` (code only; dataset remains `CC BY 4.0`), and deferred installing missing optional tools (`statsmodels`, `ruff`, `httpx`) until the phases that need them rather than mutating the global Python environment during Phase 0.

## 5. Real Dataset Quirks, Bugs Hit & Fixes

**UCI format quirks mirrored in `tests/fixtures/synthetic_household_power.txt`:**
- Semicolon (`;`) delimiter instead of comma.
- Day-first dates (`dd/mm/yyyy`) paired with separate `HH:MM:SS` time strings.
- Missing numeric values encoded as literal `?` (both full-numeric-row gaps at rows 35, 36, 120 and single-column gaps at row 60 `Voltage` and row 145 `Sub_metering_2`).
- Floating-point rounding format matching UCI: 3 decimals for active/reactive power and sub-meters, 2 decimals for voltage, 1 decimal for intensity.

**Environment observations & issues hit in Phase 0:**
- Directory started without a `.git` repository (`fatal: not a git repository`); fixed by running `git init -b main`.
- System Python is **3.13.7** (Python 3.12.10 is also installed). Most dependencies are already present globally (`numpy 2.4.3`, `pandas 3.0.1`, `scikit-learn 1.8.0`, `scipy 1.17.1`, `matplotlib 3.10.8`, `seaborn 0.13.2`, `joblib 1.5.3`, `pydantic 2.12.5`, `fastapi 0.135.3`, `uvicorn 0.43.0`, `pytest 9.1.1`).
- Three packages listed in `pyproject.toml` are **not** yet installed in the global Python 3.13 environment: `statsmodels` (needed for Phase 3 VIF and Phase 6 OLS diagnostics), `ruff` (linting), and `httpx` (Phase 13 FastAPI `TestClient`). Creating a dedicated `.venv` or installing them before Phase 3 will resolve this.
- Because `pandas 3.0.1` is installed, future phases should use lowercase resample aliases (e.g., `"h"`, `"D"`) and avoid chained assignment.
- Minor typo caught during self-review: missing space after `|` in `docs/STUDY_INDEX.md` row 0; fixed before stopping at the Commit Gate.

## 6. Verification Evidence

Commands run on Windows PowerShell in `D:\AI-ML_projects\Powerpulse`:

```text
python --version
-> Python 3.13.7

git init -b main
-> Initialized empty Git repository in D:/AI-ML_projects/Powerpulse/.git/

python -m pytest -v
-> collected 4 items
-> tests\test_scaffold.py ....                                              [100%]
-> 4 passed in 4.49s
```

Fixture inspection confirmed:
- 180 data rows, 11,286 bytes
- Exact 9-column semicolon header
- Full-numeric-row `?` missing entries at `16/12/2006;23:35:00`, `23:36:00`, and `17/12/2006;01:00:00`
- Single-column `?` missing entries in `Voltage` and `Sub_metering_2`
- `git check-ignore` confirmed raw data, processed parquet, `.joblib` models, `.env`, `.venv/`, and `__pycache__/` are ignored while `.gitkeep`, fixture, and `requirements.txt` remain trackable.

## 7. Post-Exam Review & 3 Interview Q&As

**Q1: Why use `tests/fixtures/` with a small synthetic file instead of pointing `pytest` at the real UCI CSV?**
A: The real UCI dataset is ~130 MB unzipped (2,075,259 rows) and cannot be committed to git or downloaded in offline CI. A small synthetic fixture matching the exact delimiter, date format, `?` tokens, and physical invariants keeps unit tests deterministic, fast (~4.5 s including imports), and runnable anywhere, while integration runs still execute against the real local file in `data/raw/`.

**Q2: Why does `.gitignore` use `data/raw/*` + `!data/raw/.gitkeep` instead of `data/raw/`?**
A: Git does not traverse into an ignored directory to evaluate negation rules (`!`). Ignoring the directory contents with `data/raw/*` lets `!data/raw/.gitkeep` stay tracked so the directory exists after a fresh clone while guaranteeing `household_power_consumption.txt` is never staged.

**Q3: Why convert `Global_active_power` by `1000 / 60` before subtracting `Sub_metering_1..3`?**
A: `Global_active_power` is minute-averaged power in kilowatts (kW), whereas the three sub-meters report active energy in watt-hours per minute (Wh/min). Multiplying kW by `1000 W/kW` converts to watts, and multiplying by `1/60 h/min` converts to watt-hours over that 1-minute interval, putting all terms in the same energy unit so `unmetered_wh` is physically meaningful.
