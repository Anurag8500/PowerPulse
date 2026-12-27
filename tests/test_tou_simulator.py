"""Offline unit tests for Phase 11 flat and Time-of-Use savings simulator."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from powerpulse.simulation.tou_simulator import (
    TariffConfig,
    plot_tou_savings,
    run_shift_sweep,
    simulate_tou_savings,
)


def _make_one_day_hourly() -> pd.DataFrame:
    idx = pd.date_range("2007-01-01 00:00:00", periods=24, freq="h", name="timestamp")
    # 1.0 kWh every hour -> 24 kWh total (5 peak, 10 mid, 9 off-peak)
    return pd.DataFrame(
        {
            "global_active_kwh": 1.0,
            "is_valid_hour": True,
            "sub_metering_2_wh": 100.0,
            "sub_metering_3_wh": 300.0,
        },
        index=idx,
    )


def test_simulate_tou_exact_math_and_energy_conservation() -> None:
    df = _make_one_day_hourly()
    cfg = TariffConfig(
        currency="USD",
        flat_rate_per_kwh=0.20,
        off_peak_rate_per_kwh=0.10,
        mid_peak_rate_per_kwh=0.18,
        peak_rate_per_kwh=0.30,
        peak_hours=(17, 18, 19, 20, 21),
        off_peak_hours=(0, 1, 2, 3, 4, 5, 6, 22, 23),
    )
    res = simulate_tou_savings(df, cfg, shift_fraction=0.40)

    # Energy conservation: peak_after + mid + off_after == total
    e = res["energy_kwh"]
    assert e["peak_before"] == pytest.approx(5.0)
    assert e["mid_peak"] == pytest.approx(10.0)
    assert e["off_peak_before"] == pytest.approx(9.0)
    assert e["shifted_to_off_peak"] == pytest.approx(2.0)
    assert e["peak_after"] + e["mid_peak"] + e["off_peak_after"] == pytest.approx(e["total"])

    # Flat = 24 * 0.20 = 4.80
    # ToU base = 5*0.30 + 10*0.18 + 9*0.10 = 1.50 + 1.80 + 0.90 = 4.20
    # ToU shifted = 3*0.30 + 10*0.18 + 11*0.10 = 0.90 + 1.80 + 1.10 = 3.80
    costs = res["total_period_cost"]
    assert costs["flat"] == pytest.approx(4.80)
    assert costs["tou_baseline"] == pytest.approx(4.20)
    assert costs["tou_shifted"] == pytest.approx(3.80)
    assert costs["savings_vs_tou_baseline"] == pytest.approx(0.40)
    assert costs["savings_vs_flat"] == pytest.approx(1.00)
    assert res["break_even_shift_pct_vs_flat"] == pytest.approx(0.0)
    assert res["peak_flexible_sub2_sub3_share_pct"] == pytest.approx(40.0)


def test_tariff_validation_and_sweep_plot(tmp_path: Path) -> None:
    df = _make_one_day_hourly()
    bad_overlap = TariffConfig(peak_hours=(18, 19), off_peak_hours=(19, 20))
    with pytest.raises(ValueError, match="overlap"):
        simulate_tou_savings(df, bad_overlap)

    with pytest.raises(ValueError, match="shift_fraction"):
        simulate_tou_savings(df, TariffConfig(), shift_fraction=1.5)

    payload = run_shift_sweep(df, TariffConfig())
    assert len(payload["sweep"]) == 6
    plot_path = plot_tou_savings(payload, tmp_path / "p11.png")
    assert plot_path.is_file()
    assert plot_path.stat().st_size > 10_000
