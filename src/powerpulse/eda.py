"""Exploratory data analysis, saved plots, and multicollinearity (VIF) analysis."""

from __future__ import annotations

import argparse
import json
import math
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
DEFAULT_DAILY_PATH = PROCESSED_DATA_DIR / "daily_power.csv"
DEFAULT_EDA_SUMMARY_PATH = REPORTS_DIR / "eda_summary.json"

CORR_COLUMNS: tuple[str, ...] = (
    "global_active_kwh",
    "global_reactive_power_kw",
    "voltage_v",
    "global_intensity_a",
    "sub_metering_1_wh",
    "sub_metering_2_wh",
    "sub_metering_3_wh",
    "unmetered_wh",
)

VIF_PREDICTOR_COLUMNS: tuple[str, ...] = (
    "global_reactive_power_kw",
    "voltage_v",
    "global_intensity_a",
    "sub_metering_1_wh",
    "sub_metering_2_wh",
    "sub_metering_3_wh",
    "unmetered_wh",
)

WEEKDAY_NAMES: tuple[str, ...] = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
MONTH_NAMES: tuple[str, ...] = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)


def compute_vif(df: pd.DataFrame, columns: list[str] | tuple[str, ...]) -> pd.DataFrame:
    """Compute exact Variance Inflation Factor (VIF_j = 1 / (1 - R_j^2)) via OLS.

    Each feature j is regressed with an intercept on all remaining columns.
    Zero-variance or perfectly collinear columns return math.inf.
    """
    cols = list(columns)
    if len(cols) < 2:
        raise ValueError("VIF requires at least 2 columns.")
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns for VIF: {missing}")

    clean = df[cols].dropna()
    if len(clean) <= len(cols):
        raise ValueError("Not enough valid rows to compute VIF.")

    X_raw = clean.to_numpy(dtype=np.float64)
    # Standardize for numerical conditioning; intercept handles location shift
    means = X_raw.mean(axis=0)
    stds = X_raw.std(axis=0, ddof=0)

    rows: list[dict[str, Any]] = []
    for idx, col in enumerate(cols):
        if stds[idx] <= 1e-12:
            rows.append({"feature": col, "r_squared": 1.0, "vif": math.inf, "flag": "constant"})
            continue

        y = (X_raw[:, idx] - means[idx]) / stds[idx]
        other_indices = [j for j in range(len(cols)) if j != idx and stds[j] > 1e-12]
        if not other_indices:
            rows.append({"feature": col, "r_squared": 0.0, "vif": 1.0, "flag": "ok"})
            continue

        X_other = (X_raw[:, other_indices] - means[other_indices]) / stds[other_indices]
        design = np.column_stack([np.ones(len(y)), X_other])
        coef, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
        y_hat = design @ coef
        ss_res = float(np.sum((y - y_hat) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
        r2 = min(max(r2, 0.0), 1.0)
        vif = math.inf if (1.0 - r2) <= 1e-12 else 1.0 / (1.0 - r2)

        if vif > 10.0:
            flag = "severe (>10)"
        elif vif > 5.0:
            flag = "moderate (>5)"
        else:
            flag = "ok"
        rows.append(
            {
                "feature": col,
                "r_squared": round(r2, 6),
                "vif": round(vif, 4) if math.isfinite(vif) else math.inf,
                "flag": flag,
            }
        )

    return pd.DataFrame(rows).sort_values("vif", ascending=False).reset_index(drop=True)


def _summarize_series(series: pd.Series) -> dict[str, float | int | None]:
    valid = series.dropna()
    if len(valid) == 0:
        return {"count": 0}
    return {
        "count": int(len(valid)),
        "mean": round(float(valid.mean()), 4),
        "median": round(float(valid.median()), 4),
        "std": round(float(valid.std(ddof=1)), 4) if len(valid) > 1 else 0.0,
        "min": round(float(valid.min()), 4),
        "p25": round(float(valid.quantile(0.25)), 4),
        "p75": round(float(valid.quantile(0.75)), 4),
        "p90": round(float(valid.quantile(0.90)), 4),
        "p95": round(float(valid.quantile(0.95)), 4),
        "p99": round(float(valid.quantile(0.99)), 4),
        "max": round(float(valid.max()), 4),
        "skewness": round(float(valid.skew()), 4) if len(valid) > 2 else 0.0,
    }


def _vif_records(vif_df: pd.DataFrame) -> list[dict[str, Any]]:
    records = vif_df.to_dict(orient="records")
    for rec in records:
        if not math.isfinite(rec["vif"]):
            rec["vif"] = "inf"
    return records


def compute_eda_summary(
    hourly_df: pd.DataFrame,
    daily_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute descriptive stats, temporal profiles, energy shares, correlations, and VIF."""
    h_valid = hourly_df[hourly_df["is_valid_hour"]].copy()
    d_valid = daily_df[daily_df["is_valid_day"]].copy()

    h_valid["hour"] = h_valid.index.hour
    h_valid["dayofweek"] = h_valid.index.dayofweek
    d_valid["month"] = d_valid.index.month

    diurnal = h_valid.groupby("hour")["global_active_kwh"].agg(
        mean="mean",
        median="median",
        p25=lambda s: s.quantile(0.25),
        p75=lambda s: s.quantile(0.75),
    )
    diurnal_profile = {
        int(hour): {
            "mean": round(float(row["mean"]), 4),
            "median": round(float(row["median"]), 4),
            "p25": round(float(row["p25"]), 4),
            "p75": round(float(row["p75"]), 4),
        }
        for hour, row in diurnal.iterrows()
    }

    weekday_means = h_valid.groupby("dayofweek")["global_active_kwh"].mean()
    weekday_profile = {
        WEEKDAY_NAMES[int(dow)]: round(float(val), 4) for dow, val in weekday_means.items()
    }

    monthly_means = d_valid.groupby("month")["global_active_kwh"].mean()
    monthly_profile = {
        MONTH_NAMES[int(m) - 1]: round(float(val), 4) for m, val in monthly_means.items()
    }

    # Sub-metering energy shares across valid hours (denominator = sum of all 4 components)
    component_cols = [
        "sub_metering_1_wh",
        "sub_metering_2_wh",
        "sub_metering_3_wh",
        "unmetered_wh",
    ]
    component_totals = {col: float(h_valid[col].sum()) for col in component_cols}
    grand_total = sum(component_totals.values())
    sub_metering_shares = {
        col: round(total / grand_total, 4) if grand_total > 0 else 0.0
        for col, total in component_totals.items()
    }

    corr_cols = [c for c in CORR_COLUMNS if c in h_valid.columns]
    corr_matrix = h_valid[corr_cols].corr().round(4)

    vif_all = compute_vif(h_valid, list(VIF_PREDICTOR_COLUMNS))
    reduced_cols = [c for c in VIF_PREDICTOR_COLUMNS if c != "global_intensity_a"]
    vif_reduced = compute_vif(h_valid, reduced_cols)

    # Identify top-3 peak and bottom-3 off-peak hours for later ToU design reference
    sorted_hours = sorted(diurnal_profile.items(), key=lambda kv: kv[1]["mean"])
    off_peak_hours = [h for h, _ in sorted_hours[:3]]
    peak_hours = [h for h, _ in sorted_hours[-3:][::-1]]

    return {
        "hourly_summary": _summarize_series(h_valid["global_active_kwh"]),
        "daily_summary": _summarize_series(d_valid["global_active_kwh"]),
        "peak_hours_top3": peak_hours,
        "off_peak_hours_bottom3": off_peak_hours,
        "diurnal_profile": diurnal_profile,
        "weekday_profile": weekday_profile,
        "monthly_profile": monthly_profile,
        "sub_metering_shares": sub_metering_shares,
        "correlation_matrix": corr_matrix.to_dict(),
        "vif_all_predictors": _vif_records(vif_all),
        "vif_without_intensity": _vif_records(vif_reduced),
    }


def generate_eda_plots(
    hourly_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    summary: dict[str, Any],
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Generate and save the 4 core Phase 3 EDA plots as PNGs."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved: list[Path] = []

    h_valid = hourly_df[hourly_df["is_valid_hour"]].copy()
    d_all = daily_df.copy()

    # 1. Daily time series + 30-day rolling mean
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(
        d_all.index,
        d_all["global_active_kwh"],
        color="#4C78A8",
        alpha=0.45,
        linewidth=0.8,
        label="Daily kWh",
    )
    rolling_30 = d_all["global_active_kwh"].rolling(30, min_periods=15).mean()
    ax.plot(
        rolling_30.index,
        rolling_30,
        color="#E45756",
        linewidth=2.0,
        label="30-day rolling mean",
    )
    ax.set_title("Daily Household Electricity Consumption (2006–2010)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Energy (kWh/day)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    p1 = figures_dir / "01_daily_energy_timeseries.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Diurnal profile + Weekday / Monthly seasonality
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    hours = sorted(summary["diurnal_profile"].keys())
    means = [summary["diurnal_profile"][h]["mean"] for h in hours]
    p25 = [summary["diurnal_profile"][h]["p25"] for h in hours]
    p75 = [summary["diurnal_profile"][h]["p75"] for h in hours]
    axes[0].plot(hours, means, color="#1F77B4", marker="o", linewidth=2, label="Mean")
    axes[0].fill_between(hours, p25, p75, color="#1F77B4", alpha=0.2, label="IQR (p25–p75)")
    axes[0].set_title("Diurnal Profile (Hour of Day)")
    axes[0].set_xlabel("Hour (0–23)")
    axes[0].set_ylabel("Hourly kWh")
    axes[0].set_xticks(range(0, 24, 3))
    axes[0].legend(loc="upper left")

    wd_labels = list(summary["weekday_profile"].keys())
    wd_vals = [summary["weekday_profile"][k] for k in wd_labels]
    axes[1].bar(wd_labels, wd_vals, color="#4C78A8")
    axes[1].set_title("Mean Hourly kWh by Weekday")
    axes[1].set_ylabel("Mean Hourly kWh")

    mo_labels = list(summary["monthly_profile"].keys())
    mo_vals = [summary["monthly_profile"][k] for k in mo_labels]
    axes[2].bar(mo_labels, mo_vals, color="#F58518")
    axes[2].set_title("Mean Daily kWh by Month")
    axes[2].set_ylabel("Mean Daily kWh")
    axes[2].tick_params(axis="x", rotation=45)

    fig.tight_layout()
    p2 = figures_dir / "02_hourly_profiles.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Hourly kWh distribution + Energy breakdown shares
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    kwh_vals = h_valid["global_active_kwh"].dropna()
    axes[0].hist(kwh_vals, bins=50, color="#4C78A8", alpha=0.8, edgecolor="white")
    axes[0].axvline(
        kwh_vals.mean(), color="#E45756", linestyle="--", linewidth=2,
        label=f"Mean = {kwh_vals.mean():.2f} kWh",
    )
    axes[0].axvline(
        kwh_vals.median(), color="#54A24B", linestyle="-", linewidth=2,
        label=f"Median = {kwh_vals.median():.2f} kWh",
    )
    axes[0].set_title("Distribution of Hourly Active Energy")
    axes[0].set_xlabel("Hourly kWh")
    axes[0].set_ylabel("Hour count")
    axes[0].legend(loc="upper right")

    share_labels = [
        "Sub 1\n(Kitchen)",
        "Sub 2\n(Laundry)",
        "Sub 3\n(Water Heater/AC)",
        "Unmetered\n(Other)",
    ]
    share_keys = [
        "sub_metering_1_wh",
        "sub_metering_2_wh",
        "sub_metering_3_wh",
        "unmetered_wh",
    ]
    share_pcts = [summary["sub_metering_shares"][k] * 100.0 for k in share_keys]
    bars = axes[1].bar(
        share_labels, share_pcts, color=["#72B7B2", "#F58518", "#54A24B", "#E45756"]
    )
    axes[1].set_title("Share of Total Household Energy")
    axes[1].set_ylabel("Share (%)")
    axes[1].set_ylim(0, max(share_pcts) * 1.2 if share_pcts else 100)
    for bar, pct in zip(bars, share_pcts, strict=True):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            pct + 1.2,
            f"{pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    p3 = figures_dir / "03_distribution_and_submetering.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # 4. Correlation heatmap + VIF bar comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    corr_df = pd.DataFrame(summary["correlation_matrix"])
    short_names = {
        "global_active_kwh": "active_kwh",
        "global_reactive_power_kw": "reactive_kw",
        "voltage_v": "voltage_v",
        "global_intensity_a": "intensity_a",
        "sub_metering_1_wh": "sub1_wh",
        "sub_metering_2_wh": "sub2_wh",
        "sub_metering_3_wh": "sub3_wh",
        "unmetered_wh": "unmetered_wh",
    }
    corr_plot = corr_df.rename(index=short_names, columns=short_names)
    sns.heatmap(
        corr_plot,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True,
        ax=axes[0],
        cbar_kws={"shrink": 0.8},
    )
    axes[0].set_title("Pearson Correlation (Valid Hours)")

    # Plot VIF (capped visually at 50 if huge, annotated with exact value)
    vif_all_df = pd.DataFrame(summary["vif_all_predictors"])
    vif_all_vals = [float("inf") if v == "inf" else float(v) for v in vif_all_df["vif"]]
    vif_labels = [short_names.get(f, f) for f in vif_all_df["feature"]]
    vif_plot_vals = [min(v, 50.0) for v in vif_all_vals]
    colors = ["#E45756" if v > 10 else ("#F58518" if v > 5 else "#54A24B") for v in vif_all_vals]
    y_pos = np.arange(len(vif_labels))
    axes[1].barh(y_pos, vif_plot_vals, color=colors)
    axes[1].set_yticks(y_pos, vif_labels)
    axes[1].invert_yaxis()
    axes[1].axvline(5, color="#F58518", linestyle="--", linewidth=1.2, label="VIF = 5")
    axes[1].axvline(10, color="#E45756", linestyle="--", linewidth=1.2, label="VIF = 10")
    axes[1].set_xlim(0, 58)
    for y, plot_v, true_v in zip(y_pos, vif_plot_vals, vif_all_vals, strict=True):
        label = "inf" if not math.isfinite(true_v) else f"{true_v:.1f}"
        axes[1].text(plot_v + 0.8, y, label, va="center", fontsize=8.5)
    axes[1].set_title("Predictor VIF (All 7 Electrical Features)")
    axes[1].set_xlabel("VIF (axis capped at 50)")
    axes[1].legend(loc="lower right")

    fig.tight_layout()
    p4 = figures_dir / "04_correlation_and_vif.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    return saved


def load_processed_data(
    hourly_path: Path = DEFAULT_HOURLY_PATH,
    daily_path: Path = DEFAULT_DAILY_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load processed hourly and daily CSV datasets with DatetimeIndex."""
    hourly = pd.read_csv(hourly_path, parse_dates=["timestamp"], index_col="timestamp")
    daily = pd.read_csv(daily_path, parse_dates=["timestamp"], index_col="timestamp")
    return hourly, daily


def run_eda_pipeline(
    hourly_path: Path = DEFAULT_HOURLY_PATH,
    daily_path: Path = DEFAULT_DAILY_PATH,
    figures_dir: Path = FIGURES_DIR,
    summary_out: Path | None = DEFAULT_EDA_SUMMARY_PATH,
) -> tuple[dict[str, Any], list[Path]]:
    """Run Phase 3 EDA stats, VIF analysis, plot generation, and JSON export."""
    hourly_df, daily_df = load_processed_data(hourly_path, daily_path)
    summary = compute_eda_summary(hourly_df, daily_df)
    plots = generate_eda_plots(hourly_df, daily_df, summary, figures_dir=figures_dir)

    if summary_out is not None:
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary, plots


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run PowerPulse Phase 3 EDA and VIF analysis.")
    parser.add_argument("--hourly-path", type=Path, default=DEFAULT_HOURLY_PATH)
    parser.add_argument("--daily-path", type=Path, default=DEFAULT_DAILY_PATH)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--save-summary", type=Path, default=DEFAULT_EDA_SUMMARY_PATH)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    summary, plots = run_eda_pipeline(
        hourly_path=args.hourly_path,
        daily_path=args.daily_path,
        figures_dir=args.figures_dir,
        summary_out=args.save_summary,
    )
    print(f"Saved {len(plots)} plots:")
    for p in plots:
        print(f"  - {p}")
    print("\nSub-metering energy shares:", summary["sub_metering_shares"])
    print("Top 3 peak hours:", summary["peak_hours_top3"])
    print("Bottom 3 off-peak hours:", summary["off_peak_hours_bottom3"])
    print("\nVIF (all 7 predictors):")
    for rec in summary["vif_all_predictors"]:
        print(f"  - {rec['feature']}: VIF={rec['vif']} (R^2={rec['r_squared']}) [{rec['flag']}]")
    print("\nVIF (without global_intensity_a):")
    for rec in summary["vif_without_intensity"]:
        print(f"  - {rec['feature']}: VIF={rec['vif']} (R^2={rec['r_squared']}) [{rec['flag']}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
