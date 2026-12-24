"""Download, load, and audit the raw UCI Individual Household Electric Power dataset."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from powerpulse.config import (
    KW_TO_WH_PER_MINUTE,
    NUMERIC_COLUMNS,
    RAW_COLUMNS,
    RAW_DATA_DIR,
    RAW_DATA_FILENAME,
    RAW_DATA_PATH,
    RAW_NA_VALUES,
    RAW_SEPARATOR,
    REPORTS_DIR,
    SUB_METERING_COLUMNS,
    UCI_DATASET_ZIP_URL,
)

DEFAULT_AUDIT_JSON_PATH = REPORTS_DIR / "raw_audit.json"


def _extract_raw_member(zip_path: Path, dest_dir: Path, filename: str = RAW_DATA_FILENAME) -> Path:
    """Safely extract the target raw text file from the UCI zip archive."""
    dest_root = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        candidates = [name for name in zf.namelist() if Path(name).name == filename]
        if not candidates:
            raise ValueError(f"Archive {zip_path} does not contain {filename!r}")
        member = candidates[0]
        target = (dest_root / filename).resolve()
        if not target.is_relative_to(dest_root):
            raise ValueError(f"Unsafe zip extraction path: {member!r}")

        with zf.open(member, "r") as src, target.open("wb") as dst:
            while chunk := src.read(1024 * 1024):
                dst.write(chunk)
    return target


def download_raw_dataset(
    dest_dir: Path = RAW_DATA_DIR,
    url: str = UCI_DATASET_ZIP_URL,
    force: bool = False,
    timeout: int = 120,
) -> Path:
    """Download and extract the UCI raw dataset zip if not already present."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    output_path = dest_dir / RAW_DATA_FILENAME
    if output_path.exists() and not force:
        return output_path

    tmp_zip = dest_dir / "_download_tmp.zip"
    try:
        with requests.get(url, stream=True, timeout=timeout) as resp:
            resp.raise_for_status()
            with tmp_zip.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        fh.write(chunk)
        return _extract_raw_member(tmp_zip, dest_dir, RAW_DATA_FILENAME)
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink()


def load_raw_dataframe(
    path: Path = RAW_DATA_PATH,
    nrows: int | None = None,
    parse_timestamp: bool = True,
) -> pd.DataFrame:
    """Load the raw semicolon-delimited UCI file with strict schema validation."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Raw dataset not found at {path}. Run `python -m powerpulse.data.ingest --download`."
        )

    df = pd.read_csv(
        path,
        sep=RAW_SEPARATOR,
        na_values=list(RAW_NA_VALUES),
        dtype={"Date": str, "Time": str},
        low_memory=False,
        nrows=nrows,
    )
    if tuple(df.columns) != RAW_COLUMNS:
        raise ValueError(
            f"Unexpected raw columns: got {tuple(df.columns)}, expected {RAW_COLUMNS}"
        )

    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if parse_timestamp:
        df["timestamp"] = pd.to_datetime(
            df["Date"] + " " + df["Time"],
            format="%d/%m/%Y %H:%M:%S",
            errors="raise",
        )
    return df


def audit_raw_dataframe(df: pd.DataFrame, source_path: Path | None = None) -> dict[str, Any]:
    """Compute exact quality, missingness, continuity, and physical sanity metrics."""
    missing_cols = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required raw columns for audit: {missing_cols}")

    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"])
    else:
        ts = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")

    row_count = int(len(df))
    num_df = df[list(NUMERIC_COLUMNS)]
    all_num_na = num_df.isna().all(axis=1)
    any_num_na = num_df.isna().any(axis=1)

    missing_by_column: dict[str, dict[str, float | int]] = {}
    for col in RAW_COLUMNS:
        count = int(df[col].isna().sum())
        pct = round((count / row_count * 100.0), 4) if row_count > 0 else 0.0
        missing_by_column[col] = {"count": count, "pct": pct}

    numeric_summary: dict[str, dict[str, float | None]] = {}
    negative_value_counts: dict[str, int] = {}
    for col in NUMERIC_COLUMNS:
        series = num_df[col]
        negative_value_counts[col] = int((series < 0).sum())
        if series.notna().any():
            numeric_summary[col] = {
                "min": round(float(series.min()), 4),
                "median": round(float(series.median()), 4),
                "mean": round(float(series.mean()), 4),
                "max": round(float(series.max()), 4),
                "std": round(float(series.std(ddof=1)), 4) if series.notna().sum() > 1 else 0.0,
            }
        else:
            numeric_summary[col] = {
                "min": None,
                "median": None,
                "mean": None,
                "max": None,
                "std": None,
            }

    complete = num_df.dropna()
    if len(complete) > 0:
        sub_total_wh = complete[list(SUB_METERING_COLUMNS)].sum(axis=1)
        total_wh = complete["Global_active_power"] * KW_TO_WH_PER_MINUTE
        unmetered_wh = total_wh - sub_total_wh
        sub_exceeds_total_count = int((unmetered_wh < -1e-6).sum())
        min_unmetered_wh: float | None = round(float(unmetered_wh.min()), 4)
        mean_unmetered_wh: float | None = round(float(unmetered_wh.mean()), 4)
    else:
        sub_exceeds_total_count = 0
        min_unmetered_wh = None
        mean_unmetered_wh = None

    if row_count > 0:
        ts_start = ts.min()
        ts_end = ts.max()
        expected_1min_rows = int((ts_end - ts_start).total_seconds() // 60) + 1
        duplicate_timestamps = int(ts.duplicated().sum())
        unique_timestamps = int(ts.nunique())
        missing_timestamps_count = expected_1min_rows - unique_timestamps
        ts_start_str: str | None = ts_start.isoformat()
        ts_end_str: str | None = ts_end.isoformat()
    else:
        expected_1min_rows = 0
        duplicate_timestamps = 0
        missing_timestamps_count = 0
        ts_start_str = None
        ts_end_str = None

    return {
        "source_path": str(source_path) if source_path is not None else None,
        "row_count": row_count,
        "column_count": int(len(df.columns)),
        "columns": list(df.columns),
        "memory_mb": round(float(df.memory_usage(deep=True).sum() / (1024**2)), 2),
        "timestamp_start": ts_start_str,
        "timestamp_end": ts_end_str,
        "is_monotonic_increasing": bool(ts.is_monotonic_increasing),
        "duplicate_timestamps": duplicate_timestamps,
        "expected_1min_rows": expected_1min_rows,
        "missing_timestamps_count": missing_timestamps_count,
        "full_numeric_missing_rows": int(all_num_na.sum()),
        "partial_numeric_missing_rows": int((any_num_na & ~all_num_na).sum()),
        "missing_by_column": missing_by_column,
        "negative_value_counts": negative_value_counts,
        "sub_metering_exceeds_total_count": sub_exceeds_total_count,
        "min_unmetered_wh": min_unmetered_wh,
        "mean_unmetered_wh": mean_unmetered_wh,
        "numeric_summary": numeric_summary,
    }


def save_audit_json(audit: dict[str, Any], output_path: Path = DEFAULT_AUDIT_JSON_PATH) -> Path:
    """Persist the audit dictionary as formatted JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return output_path


def format_audit_report(audit: dict[str, Any]) -> str:
    """Render a concise human-readable summary of the raw dataset audit."""
    lines = [
        "=== PowerPulse Raw Dataset Audit ===",
        f"Source: {audit['source_path']}",
        f"Rows: {audit['row_count']:,} | Columns: {audit['column_count']} | Memory: {audit['memory_mb']} MB",
        f"Range: {audit['timestamp_start']} -> {audit['timestamp_end']}",
        (
            f"Monotonic: {audit['is_monotonic_increasing']} | "
            f"Duplicates: {audit['duplicate_timestamps']:,} | "
            f"Expected 1-min rows: {audit['expected_1min_rows']:,} | "
            f"Missing timestamps: {audit['missing_timestamps_count']:,}"
        ),
        (
            f"Full-numeric-missing rows: {audit['full_numeric_missing_rows']:,} | "
            f"Partial-missing rows: {audit['partial_numeric_missing_rows']:,}"
        ),
        (
            f"Sub-metering > total Wh/min rows: {audit['sub_metering_exceeds_total_count']:,} | "
            f"Min unmetered Wh/min: {audit['min_unmetered_wh']} | "
            f"Mean unmetered Wh/min: {audit['mean_unmetered_wh']}"
        ),
        "",
        "Missing values by column:",
    ]
    for col, stats in audit["missing_by_column"].items():
        if stats["count"] > 0:
            lines.append(f"  - {col}: {stats['count']:,} ({stats['pct']:.4f}%)")
    lines.append("")
    lines.append("Numeric summary (min / median / mean / max / std):")
    for col, stats in audit["numeric_summary"].items():
        lines.append(
            f"  - {col}: {stats['min']} / {stats['median']} / "
            f"{stats['mean']} / {stats['max']} / {stats['std']}"
        )
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download, load, and audit the UCI Household Electric Power dataset."
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download and extract the UCI zip into data/raw/ if absent.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if raw file already exists.",
    )
    parser.add_argument(
        "--path",
        type=Path,
        default=RAW_DATA_PATH,
        help="Path to raw semicolon-delimited text file.",
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Run raw dataset audit and print summary.",
    )
    parser.add_argument(
        "--save-json",
        type=Path,
        default=None,
        help="Optional path to save the audit report as JSON.",
    )
    parser.add_argument(
        "--nrows",
        type=int,
        default=None,
        help="Optional row limit for quick smoke checks.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    path = args.path
    if args.download:
        path = download_raw_dataset(force=args.force)
        print(f"Raw dataset ready at: {path}")

    if args.audit or args.save_json is not None or not args.download:
        df = load_raw_dataframe(path=path, nrows=args.nrows)
        audit = audit_raw_dataframe(df, source_path=path)
        print(format_audit_report(audit))
        if args.save_json is not None:
            saved = save_audit_json(audit, args.save_json)
            print(f"\nSaved audit JSON to: {saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
