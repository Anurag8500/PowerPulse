"""Offline unit tests for Phase 1 raw dataset ingestion and audit."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from powerpulse import config
from powerpulse.data.ingest import (
    audit_raw_dataframe,
    download_raw_dataset,
    format_audit_report,
    load_raw_dataframe,
    save_audit_json,
)


def test_load_raw_dataframe_on_synthetic_fixture() -> None:
    df = load_raw_dataframe(config.SYNTHETIC_FIXTURE_PATH)
    assert len(df) == 180
    assert "timestamp" in df.columns
    assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])
    assert df["timestamp"].is_monotonic_increasing
    for col in config.NUMERIC_COLUMNS:
        assert pd.api.types.is_float_dtype(df[col])


def test_load_raw_dataframe_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Raw dataset not found"):
        load_raw_dataframe(tmp_path / "does_not_exist.txt")


def test_load_raw_dataframe_bad_header_raises(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.txt"
    bad_file.write_text("A;B;C\n1;2;3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected raw columns"):
        load_raw_dataframe(bad_file)


def test_audit_raw_dataframe_on_synthetic_fixture() -> None:
    df = load_raw_dataframe(config.SYNTHETIC_FIXTURE_PATH)
    audit = audit_raw_dataframe(df, source_path=config.SYNTHETIC_FIXTURE_PATH)

    assert audit["row_count"] == 180
    assert audit["column_count"] == 10  # 9 raw + parsed timestamp
    assert audit["is_monotonic_increasing"] is True
    assert audit["duplicate_timestamps"] == 0
    assert audit["expected_1min_rows"] == 180
    assert audit["missing_timestamps_count"] == 0
    assert audit["full_numeric_missing_rows"] == 3
    assert audit["partial_numeric_missing_rows"] == 2
    assert audit["missing_by_column"]["Global_active_power"]["count"] == 3
    assert audit["missing_by_column"]["Voltage"]["count"] == 4
    assert audit["missing_by_column"]["Sub_metering_2"]["count"] == 4
    assert audit["sub_metering_exceeds_total_count"] == 0
    assert all(count == 0 for count in audit["negative_value_counts"].values())
    assert audit["min_unmetered_wh"] is not None
    assert audit["min_unmetered_wh"] >= -1e-6


def test_audit_detects_duplicates_gaps_and_sub_metering_excess() -> None:
    df = pd.DataFrame(
        [
            {
                "Date": "01/01/2007",
                "Time": "00:00:00",
                "Global_active_power": 0.6,  # 10 Wh/min
                "Global_reactive_power": 0.1,
                "Voltage": 240.0,
                "Global_intensity": 2.6,
                "Sub_metering_1": 12.0,  # exceeds 10 Wh/min!
                "Sub_metering_2": 0.0,
                "Sub_metering_3": 0.0,
            },
            {
                "Date": "01/01/2007",
                "Time": "00:00:00",  # duplicate timestamp
                "Global_active_power": 1.2,
                "Global_reactive_power": 0.1,
                "Voltage": 240.0,
                "Global_intensity": 5.0,
                "Sub_metering_1": 0.0,
                "Sub_metering_2": 0.0,
                "Sub_metering_3": 0.0,
            },
            {
                "Date": "01/01/2007",
                "Time": "00:03:00",  # 2-minute gap (00:01 and 00:02 missing)
                "Global_active_power": 1.2,
                "Global_reactive_power": 0.1,
                "Voltage": 240.0,
                "Global_intensity": 5.0,
                "Sub_metering_1": 0.0,
                "Sub_metering_2": 0.0,
                "Sub_metering_3": 0.0,
            },
        ]
    )
    audit = audit_raw_dataframe(df)
    assert audit["duplicate_timestamps"] == 1
    assert audit["expected_1min_rows"] == 4
    assert audit["missing_timestamps_count"] == 2
    assert audit["sub_metering_exceeds_total_count"] == 1
    assert audit["min_unmetered_wh"] == pytest.approx(-2.0)


def test_download_raw_dataset_idempotent_when_exists(tmp_path: Path) -> None:
    existing = tmp_path / config.RAW_DATA_FILENAME
    existing.write_text("dummy", encoding="utf-8")

    with patch("powerpulse.data.ingest.requests.get") as mock_get:
        result = download_raw_dataset(dest_dir=tmp_path, force=False)
        assert result == existing
        mock_get.assert_not_called()


def test_download_raw_dataset_extracts_mocked_zip(tmp_path: Path) -> None:
    payload = config.SYNTHETIC_FIXTURE_PATH.read_bytes()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(config.RAW_DATA_FILENAME, payload)
    zip_bytes = buf.getvalue()

    mock_resp = MagicMock()
    mock_resp.iter_content.return_value = [zip_bytes]
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = False

    with patch("powerpulse.data.ingest.requests.get", return_value=mock_resp):
        extracted = download_raw_dataset(dest_dir=tmp_path, force=True)

    assert extracted.is_file()
    assert extracted.read_bytes() == payload
    assert not (tmp_path / "_download_tmp.zip").exists()


def test_save_audit_json_and_format_report(tmp_path: Path) -> None:
    df = load_raw_dataframe(config.SYNTHETIC_FIXTURE_PATH)
    audit = audit_raw_dataframe(df, source_path=config.SYNTHETIC_FIXTURE_PATH)
    out = save_audit_json(audit, tmp_path / "audit.json")
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["row_count"] == 180

    report = format_audit_report(audit)
    assert "PowerPulse Raw Dataset Audit" in report
    assert "180" in report
    assert "Full-numeric-missing rows: 3" in report
