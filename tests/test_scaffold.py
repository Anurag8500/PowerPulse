"""Phase 0 scaffold tests verifying repo config, gitignore rules, docs, and fixture."""

from __future__ import annotations

import shutil
import subprocess

import pandas as pd
import pytest

import powerpulse
from powerpulse import config


def test_package_metadata_and_subpackages() -> None:
    assert powerpulse.__version__ == "0.1.0"
    assert config.PROJECT_ROOT.is_dir()
    assert config.RAW_DATA_DIR.is_dir()
    assert config.PROCESSED_DATA_DIR.is_dir()
    assert config.MODELS_DIR.is_dir()
    assert config.FIGURES_DIR.is_dir()
    assert len(config.RAW_COLUMNS) == 9
    assert len(config.NUMERIC_COLUMNS) == 7
    assert config.KW_TO_WH_PER_MINUTE == pytest.approx(1000.0 / 60.0)


def test_synthetic_fixture_schema_and_quirks() -> None:
    assert config.SYNTHETIC_FIXTURE_PATH.is_file()

    df = pd.read_csv(
        config.SYNTHETIC_FIXTURE_PATH,
        sep=config.RAW_SEPARATOR,
        na_values=list(config.RAW_NA_VALUES),
    )
    assert tuple(df.columns) == config.RAW_COLUMNS
    assert len(df) == 180

    # Date/Time must parse with day-first format and cross midnight cleanly
    timestamps = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
    assert timestamps.is_monotonic_increasing
    assert timestamps.dt.date.nunique() == 2

    # Fixture must exercise both full-numeric-row and partial-row '?' missing values
    num_df = df[list(config.NUMERIC_COLUMNS)]
    full_missing_rows = num_df.isna().all(axis=1).sum()
    partial_missing_rows = (num_df.isna().any(axis=1) & ~num_df.isna().all(axis=1)).sum()
    assert full_missing_rows == 3
    assert partial_missing_rows == 2

    # Complete rows must satisfy physical energy balance: unmetered_wh >= 0
    complete = num_df.dropna()
    sub_total = complete[list(config.SUB_METERING_COLUMNS)].sum(axis=1)
    unmetered_wh = complete["Global_active_power"] * config.KW_TO_WH_PER_MINUTE - sub_total
    assert (unmetered_wh >= -1e-6).all()


def test_readme_attribution_and_study_index_exist() -> None:
    readme = (config.PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "CC BY 4.0" in readme
    assert "10.24432/C58K54" in readme
    assert "Hebrail" in readme
    assert (config.DOCS_DIR / "STUDY_INDEX.md").is_file()


@pytest.mark.skipif(shutil.which("git") is None, reason="git not available")
def test_gitignore_protects_raw_data_and_artifacts() -> None:
    should_ignore = [
        "data/raw/household_power_consumption.txt",
        "data/processed/hourly.parquet",
        "models/ridge.joblib",
        ".env",
        ".venv/Scripts/python.exe",
        "src/powerpulse/__pycache__/config.cpython-313.pyc",
    ]
    for path in should_ignore:
        res = subprocess.run(
            ["git", "check-ignore", "-q", path],
            cwd=config.PROJECT_ROOT,
            check=False,
        )
        assert res.returncode == 0, f"Expected {path} to be gitignored"

    should_keep = [
        "data/raw/.gitkeep",
        "models/.gitkeep",
        "tests/fixtures/synthetic_household_power.txt",
        "requirements.txt",
    ]
    for path in should_keep:
        res = subprocess.run(
            ["git", "check-ignore", "-q", path],
            cwd=config.PROJECT_ROOT,
            check=False,
        )
        assert res.returncode == 1, f"Expected {path} NOT to be gitignored"
