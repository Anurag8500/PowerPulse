"""PowerPulse inference and training CLI for the 5 core user questions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from powerpulse.config import MODELS_DIR
from powerpulse.pipeline import (
    DEFAULT_DAILY_PATH,
    DEFAULT_FEATURES_PATH,
    DEFAULT_HOURLY_PATH,
    PowerPulsePredictor,
    train_and_save_bundle,
)
from powerpulse.simulation.tou_simulator import TariffConfig


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="powerpulse",
        description="Train serialized PowerPulse pipelines and answer the 5 user questions.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser("train", help="Fit and save joblib pipelines to models/.")
    train_p.add_argument("--features-path", type=Path, default=DEFAULT_FEATURES_PATH)
    train_p.add_argument("--daily-path", type=Path, default=DEFAULT_DAILY_PATH)
    train_p.add_argument("--models-dir", type=Path, default=MODELS_DIR)

    ask_p = sub.add_parser("ask", help="Run inference to answer PowerPulse user questions.")
    ask_p.add_argument(
        "--question",
        choices=("all", "forecast", "wastage", "risk", "unmetered", "tou"),
        default="all",
    )
    ask_p.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    ask_p.add_argument("--hourly-path", type=Path, default=DEFAULT_HOURLY_PATH)
    ask_p.add_argument("--features-path", type=Path, default=DEFAULT_FEATURES_PATH)
    ask_p.add_argument("--daily-path", type=Path, default=DEFAULT_DAILY_PATH)
    ask_p.add_argument("--shift-fraction", type=float, default=0.30)
    ask_p.add_argument("--flat-rate", type=float, default=0.18)
    ask_p.add_argument("--peak-rate", type=float, default=0.32)
    ask_p.add_argument("--off-peak-rate", type=float, default=0.12)
    ask_p.add_argument("--currency", type=str, default="USD")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.command == "train":
        meta = train_and_save_bundle(
            features_path=args.features_path,
            daily_path=args.daily_path,
            models_dir=args.models_dir,
        )
        print(json.dumps(meta, indent=2))
        return 0

    predictor = PowerPulsePredictor(models_dir=args.models_dir)
    hourly_df = pd.read_csv(args.hourly_path, parse_dates=["timestamp"], index_col="timestamp")
    features_df = pd.read_csv(args.features_path, parse_dates=["timestamp"], index_col="timestamp")
    daily_df = pd.read_csv(args.daily_path, parse_dates=["timestamp"], index_col="timestamp")

    tariff = TariffConfig(
        currency=args.currency,
        flat_rate_per_kwh=args.flat_rate,
        off_peak_rate_per_kwh=args.off_peak_rate,
        mid_peak_rate_per_kwh=args.flat_rate,
        peak_rate_per_kwh=args.peak_rate,
    )

    answers = predictor.answer_all_questions(
        hourly_df=hourly_df,
        hourly_features_df=features_df,
        daily_df=daily_df,
        shift_fraction=args.shift_fraction,
        tariff=tariff,
    )
    mapping = {
        "all": answers,
        "forecast": answers["q1_forecast"],
        "wastage": answers["q2_wastage"],
        "risk": answers["q3_high_usage_risk"],
        "unmetered": answers["q4_unmetered_last_7d"],
        "tou": answers["q5_tou_savings"],
    }
    print(json.dumps(mapping[args.question], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
