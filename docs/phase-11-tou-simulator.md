# Phase 11 — Configurable Flat & Time-of-Use (ToU) Savings Simulator

## 1. Plain-English Objective

To answer *"How much money can this household save by shifting peak-hour appliances to off-peak hours under flat vs Time-of-Use tariffs?"*, Phase 11 builds a configurable, energy-conserving tariff simulator with break-even analysis and a sub-metering flexibility sanity check.

## 2. Files Changed & Code Flow

| File | Purpose |
| --- | --- |
| `src/powerpulse/simulation/tou_simulator.py` | `TariffConfig` dataclass with validation, `simulate_tou_savings()`, `run_shift_sweep()`, and 2-panel savings plot. |
| `tests/test_tou_simulator.py` | 2 offline unit tests verifying exact bill math, energy conservation, break-even %, tariff validation, sweep count, and PNG generation. |
| `reports/phase11_tou_simulation.json` | Exact real-dataset tariff costs, 30% headline shift, break-even %, and 0–50% sweep. |
| `reports/figures/11_tou_savings_curve.png` | Annualized bill vs peak-shift % (Flat vs ToU + break-even) and energy share by tier. |
| `README.md` | Updated status line and Phase 11 roadmap state. |
| `docs/STUDY_INDEX.md` | Appended Phase 11 summary row. |
| `docs/phase-11-tou-simulator.md` | This study guide. |

## 3. Math & Theory -> Code Mapping

Implemented in [tou_simulator.py](file:///D:/AI-ML_projects/Powerpulse/src/powerpulse/simulation/tou_simulator.py#L62-L163):

- **Energy-conserving peak-to-off-peak shift ($s \in [0, 1]$):**
  $$E_{\text{shifted}} = s E_{\text{peak}}, \quad E'_{\text{peak}} = (1 - s)E_{\text{peak}}, \quad E'_{\text{off}} = E_{\text{off}} + s E_{\text{peak}}$$
- **Total costs & savings:**
  $$C_{\text{flat}} = E_{\text{total}} r_{\text{flat}}, \qquad C_{\text{ToU}}(s) = E'_{\text{peak}} r_{\text{peak}} + E_{\text{mid}} r_{\text{mid}} + E'_{\text{off}} r_{\text{off}}$$
  $$\Delta_{\text{vs ToU}} = s E_{\text{peak}} (r_{\text{peak}} - r_{\text{off}})$$
- **Break-even peak shift fraction vs flat tariff:**
  $$s^* = \max\!\left(0,\; \frac{C_{\text{ToU}}(0) - C_{\text{flat}}}{E_{\text{peak}}(r_{\text{peak}} - r_{\text{off}})}\right)$$
- **Annualization factor:** `8760 / n_valid_hours` (`n_valid_hours = 34,151`).

## 4. Design Choices & Alternatives Rejected

- **Illustrative default tariff clearly documented (`TariffConfig`):** `USD`, flat `0.18`, off-peak `0.12` (`00–06h, 22–23h`), mid-peak `0.18` (`07–16h`), peak `0.32` (`17–21h` — aligning with Phase 3's top-3 peak hours `[20, 21, 19]`). Fully configurable for API/CLI users in Phases 12–13.
- **Strict energy conservation:** Shifting moves kWh across tiers without pretending electricity disappeared.
- **Include flexible load reality check (`sub_metering_2 + sub_metering_3`):** Compares the mathematically required break-even shift against the actual share of laundry + water-heater/AC energy during peak hours.

## 5. Real Dataset Quirks, Bugs Hit & Fixes

**Real-dataset simulation (`34,151` valid hours, `37,279.6 kWh` total):**
- **Peak hours (`17–21h`) hold `30.16%` of total energy** (`11,242.99 kWh`) despite being only 5 of 24 hours (20.8% of the day).
- **Annualized costs:**
  - Flat (`\$0.18/kWh`): **`\$1,721.25/yr`**
  - ToU baseline (0% shift): **`\$1,990.70/yr`** (**`-\$269.44/yr` worse than flat**)
  - ToU with 30% peak shift: **`\$1,817.66/yr`** (**`+\$173.03/yr` vs ToU baseline / `\$14.42/mo`**, still **`-\$96.41/yr` worse than flat**)
  - ToU with 50% peak shift: **`\$1,702.30/yr`** (`+\$18.95/yr` better than flat)
- **Break-even peak shift vs flat:** **`46.71%`**
- **Sub-meter flexible load share during peak hours (`sub_2 + sub_3`):** **`33.04%`**
- **Honest decision insight:** Under this default tariff, staying on the flat plan is cheaper than switching to ToU unless the household shifts nearly half its evening load (more than its entire laundry + water-heater/AC share combined).

**No bugs hit in Phase 11.** All 39 offline tests passed cleanly.

## 6. Verification Evidence

```text
python -m pytest -v
-> 39 passed, 6 warnings in 26.23s

python -m powerpulse.simulation.tou_simulator
-> Annual flat: $1,721.25 | Annual ToU (0%): $1,990.70 | Annual ToU (30%): $1,817.66
-> Break-even shift vs flat: 46.71% | Flexible sub2+sub3 share: 33.04%
```

## 7. Post-Exam Review & 3 Interview Q&As

**Q1: Why did switching to a Time-of-Use tariff lose money initially (`\$1,990.70` vs `\$1,721.25` flat)?**
A: This household concentrates `30.16%` of its electricity into the 5 evening peak hours (`17–21h`). Because the peak surcharge (`+\$0.14/kWh`) outweighs the off-peak discount (`-\$0.06/kWh`) on an unshifted load curve, ToU is more expensive unless substantial load moves out of peak hours.

**Q2: What makes the break-even check (`46.71%`) more useful than only quoting "30% shift saves \$173/year"?**
A: Quoting savings relative to an unshifted ToU baseline can mislead a user into picking a tariff that still costs more than their existing flat plan. Comparing against flat *and* checking the sub-metered flexible share (`33.04%`) exposes whether the required shift is physically realistic.

**Q3: What invariants does your unit test check on `simulate_tou_savings()`?**
A: Energy conservation (`peak_after + mid + off_after == total`), exact tariff arithmetic on a 24-hour fixture, non-negative rates, disjoint peak/off-peak hour sets, and valid `shift_fraction` in `[0, 1]`.
