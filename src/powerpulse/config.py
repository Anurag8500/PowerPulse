"""Centralized paths, dataset metadata, and raw schema constants for PowerPulse."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DOCS_DIR = PROJECT_ROOT / "docs"
TESTS_DIR = PROJECT_ROOT / "tests"
FIXTURES_DIR = TESTS_DIR / "fixtures"

# UCI Individual Household Electric Power Consumption (CC BY 4.0)
UCI_DATASET_PAGE_URL = (
    "https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption"
)
UCI_DATASET_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/235/"
    "individual+household+electric+power+consumption.zip"
)
UCI_DATASET_DOI = "10.24432/C58K54"
UCI_DATASET_LICENSE = "CC BY 4.0"

RAW_DATA_FILENAME = "household_power_consumption.txt"
RAW_DATA_PATH = RAW_DATA_DIR / RAW_DATA_FILENAME
SYNTHETIC_FIXTURE_PATH = FIXTURES_DIR / "synthetic_household_power.txt"

RAW_SEPARATOR = ";"
RAW_NA_VALUES: tuple[str, ...] = ("?",)

RAW_COLUMNS: tuple[str, ...] = (
    "Date",
    "Time",
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
)

NUMERIC_COLUMNS: tuple[str, ...] = RAW_COLUMNS[2:]
SUB_METERING_COLUMNS: tuple[str, ...] = (
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
)

# Physical unit conversion constants
MINUTES_PER_HOUR = 60
WATTS_PER_KILOWATT = 1000
KW_TO_WH_PER_MINUTE = WATTS_PER_KILOWATT / MINUTES_PER_HOUR
