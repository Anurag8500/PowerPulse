"""Phase 11: Configurable flat and Time-of-Use (ToU) peak-shaving savings simulator."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from powerpulse.config import FIGURES_DIR, PROCESSED_DATA_DIR, REPORTS_DIR

DEFAULT_HOURLY_PATH = PROCESSED_DATA_DIR / "hourly_power.csv"
DEFAULT_OUTPUT_JSON = REPORTS_DIR / "phase11_tou_simulation.json"
DEFAULT_PLOT_PATH = FIGURES_DIR / "11_tou_savings_curve.png"
HOURS_PER_YEAR = 8760.0
DEFAULT_SHIFT_SWEEP: tuple[float, ...] = (0.0, 0.10, 0.20, 0.30, 0.40, 0.50)


@dataclass(frozen=True)
class TariffConfig:
    """Configurable flat and 3-tier Time-of-Use (ToU) electricity tariff."""

    currency: str = "USD"
    flat_rate_per_kwh: float = 0.18
    off_peak_rate_per_kwh: float = 0.12
    mid_peak_rate_per_kwh: float = 0.18
    peak_rate_per_kwh: float = 0.32
    peak_hours: tuple[int, ...] = (17, 18, 19, 20, 21)
    off_peak_hours: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 22, 23)

    def validate(self) -> None:
        rates = (
            self.flat_rate_per_kwh,
            self.off_peak_rate_per_kwh,
            self.mid_peak_rate_per_kwh,
            self.peak_rate_per_kwh,
        )
        if any(r < 0 for r in rates):
            raise ValueError("Tariff rates must be non-negative.")
        peak_set = set(self.peak_hours)
        off_set = set(self.off_peak_hours)
        if any(h < 0 or h > 23 for h in peak_set | off_set):
            raise ValueError("Tariff hours must be integers in [0, 23].")
        if peak_set & off_set:
            raise ValueError(f"peak_hours and off_peak_hours overlap: {sorted(peak_set & off_set)}")
        if self.peak_rate_per_kwh < self.off_peak_rate_per_kwh:
            raise ValueError("peak_rate_per_kwh must be >= off_peak_rate_per_kwh.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def simulate_tou_savings(
    hourly_df: pd.DataFrame,
    tariff: TariffConfig | None = None,
    shift_fraction: float = 0.25,
    kwh_col: str = "global_active_kwh",
) -> dict[str, Any]:
    """Simulate flat vs ToU cost and savings when shifting peak load to off-peak hours."""
    cfg = tariff or TariffConfig()
    cfg.validate()
    if not 0.0 <= shift_fraction <= 1.0:
        raise ValueError(f"shift_fraction must be in [0, 1], got {shift_fraction}")
    if kwh_col not in hourly_df.columns:
        raise ValueError(f"Column {kwh_col!r} not found in hourly_df.")

    valid = hourly_df[[kwh_col]].dropna().copy()
    if "is_valid_hour" in hourly_df.columns:
        mask = hourly_df.loc[valid.index, "is_valid_hour"].astype(bool)
        valid = valid[mask]
    n_hours = int(len(valid))
    if n_hours == 0:
        raise ValueError("No valid hourly rows available for simulation.")

    hours = valid.index.hour
    peak_mask = hours.isin(cfg.peak_hours)
    off_mask = hours.isin(cfg.off_peak_hours)
    mid_mask = ~(peak_mask | off_mask)

    peak_kwh = float(valid.loc[peak_mask, kwh_col].sum())
    off_kwh = float(valid.loc[off_mask, kwh_col].sum())
    mid_kwh = float(valid.loc[mid_mask, kwh_col].sum())
    total_kwh = peak_kwh + off_kwh + mid_kwh

    shifted_kwh = shift_fraction * peak_kwh
    peak_kwh_after = peak_kwh - shifted_kwh
    off_kwh_after = off_kwh + shifted_kwh

    flat_cost = total_kwh * cfg.flat_rate_per_kwh
    tou_base_cost = (
        peak_kwh * cfg.peak_rate_per_kwh
        + mid_kwh * cfg.mid_peak_rate_per_kwh
        + off_kwh * cfg.off_peak_rate_per_kwh
    )
    tou_shifted_cost = (
        peak_kwh_after * cfg.peak_rate_per_kwh
        + mid_kwh * cfg.mid_peak_rate_per_kwh
        + off_kwh_after * cfg.off_peak_rate_per_kwh
    )

    savings_vs_tou = tou_base_cost - tou_shifted_cost
    savings_vs_flat = flat_cost - tou_shifted_cost

    # Break-even peak shift fraction where ToU cost == Flat cost
    max_shift_savings = peak_kwh * (cfg.peak_rate_per_kwh - cfg.off_peak_rate_per_kwh)
    if max_shift_savings > 0:
        raw_be = (tou_base_cost - flat_cost) / max_shift_savings
        break_even_pct: float | None = round(max(0.0, raw_be) * 100.0, 2)
    else:
        break_even_pct = None

    ann_factor = HOURS_PER_YEAR / n_hours

    result: dict[str, Any] = {
        "n_valid_hours": n_hours,
        "currency": cfg.currency,
        "shift_fraction": round(float(shift_fraction), 4),
        "shift_pct": round(float(shift_fraction * 100.0), 1),
        "energy_kwh": {
            "total": round(total_kwh, 2),
            "peak_before": round(peak_kwh, 2),
            "mid_peak": round(mid_kwh, 2),
            "off_peak_before": round(off_kwh, 2),
            "shifted_to_off_peak": round(shifted_kwh, 2),
            "peak_after": round(peak_kwh_after, 2),
            "off_peak_after": round(off_kwh_after, 2),
            "peak_share_pct": round(peak_kwh / total_kwh * 100.0, 2) if total_kwh else 0.0,
        },
        "total_period_cost": {
            "flat": round(flat_cost, 2),
            "tou_baseline": round(tou_base_cost, 2),
            "tou_shifted": round(tou_shifted_cost, 2),
            "savings_vs_tou_baseline": round(savings_vs_tou, 2),
            "savings_vs_flat": round(savings_vs_flat, 2),
        },
        "annualized_cost": {
            "flat": round(flat_cost * ann_factor, 2),
            "tou_baseline": round(tou_base_cost * ann_factor, 2),
            "tou_shifted": round(tou_shifted_cost * ann_factor, 2),
            "savings_vs_tou_baseline": round(savings_vs_tou * ann_factor, 2),
            "savings_vs_flat": round(savings_vs_flat * ann_factor, 2),
            "monthly_avg_savings_vs_tou": round((savings_vs_tou * ann_factor) / 12.0, 2),
            "monthly_avg_savings_vs_flat": round((savings_vs_flat * ann_factor) / 12.0, 2),
        },
        "break_even_shift_pct_vs_flat": break_even_pct,
    }

    # Physical context: how much of peak-hour load is flexible sub-metered appliances?
    if all(c in hourly_df.columns for c in ("sub_metering_2_wh", "sub_metering_3_wh")):
        peak_df = hourly_df.loc[valid.index].loc[peak_mask]
        flex_kwh = float(
            (peak_df["sub_metering_2_wh"].fillna(0) + peak_df["sub_metering_3_wh"].fillna(0)).sum()
            / 1000.0
        )
        result["peak_flexible_sub2_sub3_share_pct"] = (
            round(flex_kwh / peak_kwh * 100.0, 2) if peak_kwh > 0 else 0.0
        )
    return result


def run_shift_sweep(
    hourly_df: pd.DataFrame,
    tariff: TariffConfig | None = None,
    shift_fractions: tuple[float, ...] = DEFAULT_SHIFT_SWEEP,
) -> dict[str, Any]:
    """Run ToU simulation across multiple peak-shift fractions and collect summary."""
    cfg = tariff or TariffConfig()
    cfg.validate()
    scenarios = [simulate_tou_savings(hourly_df, cfg, shift_fraction=s) for s in shift_fractions]
    headline = simulate_tou_savings(hourly_df, cfg, shift_fraction=0.30)
    return {
        "tariff": cfg.to_dict(),
        "n_valid_hours": headline["n_valid_hours"],
        "break_even_shift_pct_vs_flat": headline["break_even_shift_pct_vs_flat"],
        "peak_flexible_sub2_sub3_share_pct": headline.get("peak_flexible_sub2_sub3_share_pct"),
        "headline_30pct_shift": headline,
        "sweep": [
            {
                "shift_pct": sc["shift_pct"],
                "annual_flat_cost": sc["annualized_cost"]["flat"],
                "annual_tou_cost": sc["annualized_cost"]["tou_shifted"],
                "annual_savings_vs_tou": sc["annualized_cost"]["savings_vs_tou_baseline"],
                "annual_savings_vs_flat": sc["annualized_cost"]["savings_vs_flat"],
            }
            for sc in scenarios
        ],
    }


def plot_tou_savings(
    payload: dict[str, Any],
    output_path: Path = DEFAULT_PLOT_PATH,
) -> Path:
    """Save 2-panel plot: annualized bill vs peak-shift % and tier energy share."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.7))

    # (a) Annualized bill vs shift %
    sweep = payload["sweep"]
    x = [r["shift_pct"] for r in sweep]
    flat = [r["annual_flat_cost"] for r in sweep]
    tou = [r["annual_tou_cost"] for r in sweep]
    cur = payload["tariff"]["currency"]

    axes[0].plot(x, flat, color="#111111", linestyle="--", linewidth=2, label="Flat Tariff")
    axes[0].plot(x, tou, color="#4C78A8", marker="o", linewidth=2.2, label="ToU Tariff")
    be = payload.get("break_even_shift_pct_vs_flat")
    if be is not None and 0 <= be <= max(x):
        axes[0].axvline(be, color="#54A24B", linestyle=":", linewidth=1.8, label=f"Break-even ({be:.1f}%)")
    axes[0].set_title("Annualized Bill vs. Peak-to-Off-Peak Shift")
    axes[0].set_xlabel("Peak-Hour Load Shifted to Off-Peak (%)")
    axes[0].set_ylabel(f"Annualized Cost ({cur}/year)")
    axes[0].legend(loc="upper right", fontsize=8.5)

    # (b) Energy share by tier (baseline vs 30% shift)
    e = payload["headline_30pct_shift"]["energy_kwh"]
    tot = e["total"]
    labels = ["Peak\n(17–21h)", "Mid-Peak\n(07–16h)", "Off-Peak\n(22–06h)"]
    before = [e["peak_before"] / tot * 100, e["mid_peak"] / tot * 100, e["off_peak_before"] / tot * 100]
    after = [e["peak_after"] / tot * 100, e["mid_peak"] / tot * 100, e["off_peak_after"] / tot * 100]

    xpos = np.arange(len(labels))
    w = 0.36
    axes[1].bar(xpos - w / 2, before, width=w, color="#E45756", label="Baseline")
    axes[1].bar(xpos + w / 2, after, width=w, color="#54A24B", label="30% Peak Shifted")
    axes[1].set_xticks(xpos, labels)
    axes[1].set_ylabel("Share of Total Energy (%)")
    axes[1].set_title("Energy Distribution by Tariff Tier")
    axes[1].legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def run_phase11(
    hourly_path: Path = DEFAULT_HOURLY_PATH,
    output_json: Path | None = DEFAULT_OUTPUT_JSON,
    plot_path: Path | None = DEFAULT_PLOT_PATH,
) -> dict[str, Any]:
    """Load processed hourly CSV, run ToU shift sweep, and save JSON/plot."""
    hourly_df = pd.read_csv(hourly_path, parse_dates=["timestamp"], index_col="timestamp")
    payload = run_shift_sweep(hourly_df, TariffConfig())

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if plot_path is not None:
        plot_tou_savings(payload, output_path=plot_path)
    return payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Phase 11 ToU peak-shaving savings simulator.")
    parser.add_argument("--hourly-path", type=Path, default=DEFAULT_HOURLY_PATH)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--plot-path", type=Path, default=DEFAULT_PLOT_PATH)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    payload = run_phase11(
        hourly_path=args.hourly_path,
        output_json=args.output_json,
        plot_path=args.plot_path,
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
