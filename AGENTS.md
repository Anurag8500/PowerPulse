# PowerPulse — Autonomous Phase Protocol

## Role & Communication Rules
- The user is actively preparing for an exam and wants minimal interruptions.
- Work completely autonomously through ONE phase at a time: design -> write clean modular Python code -> run scripts/tests -> fix errors -> verify real outputs -> write detailed docs -> STOP.
- **NEVER run `git commit` or `git push`** until the user explicitly replies with `APPROVE COMMIT` (or `APPROVE COMMIT & PUSH`).
- Do not ask clarifying questions mid-phase unless a blocker cannot be safely resolved with a sensible default. Document any default assumption in the phase markdown doc.

## Hard Repo & ML Integrity Rules
1. Never stage or commit raw datasets (`data/raw/`), generated oversized binaries, `.venv/`, `__pycache__/`, `.env`, or secrets.
2. Use a small synthetic fixture (`tests/fixtures/`) for automated tests so CI runs offline.
3. Strict time-series integrity:
   - **Chronological splits only** (no random shuffling).
   - Imputers, scalers, encoders, and residual thresholds must be fit **only on training data**.
   - Every lag and rolling feature must be shifted so row `t` only sees timestamps `< t`.
   - Logistic Regression must predict **future (`t+1`)** high-usage/anomaly risk using only features available at `t`—never current `y_t`.
4. Always beat or compare against a naive baseline. Never fabricate or round up metrics; report exact script outputs (including weaknesses).
5. Preserve CC BY 4.0 attribution for the UCI Individual Household Electric Power Consumption dataset in `README.md`.
6. Keep notebooks optional/absent; core logic lives in typed, testable modules under `src/` with `pytest` tests in `tests/`.

## Required Phase Documentation (`docs/phase-XX-<slug>.md`)
Before stopping at the Commit Gate, write a thorough markdown study guide written for someone returning weeks later to understand every detail deeply:
1. **Plain-English Objective:** What question or problem this phase solves.
2. **Files Changed & Code Flow:** File-by-file map and exact data flow.
3. **Math & Theory -> Code Mapping:** Exact equations (e.g., OLS normal equation / MSE, Ridge penalty `lambda * ||w||^2`, sigmoid / log-loss, residual z-score, VIF) mapped to the exact function/line in our code.
4. **Design Choices & Alternatives Rejected:** Why we picked approach A over B (e.g., hourly vs. 1-min, MAD vs. z-score, chronological vs. random split).
5. **Real Dataset Quirks, Bugs Hit & Fixes:** Actual numbers, errors encountered, and how they were fixed.
6. **Verification Evidence:** Exact commands run, real test results, and real metrics/plots saved.
7. **Post-Exam Review & 3 Interview Q&As:** Questions an interviewer could ask about this exact phase, with crisp technical answers.

Also append a compact row (Phase, Commit Title, Key Takeaway, Main Metric, Doc Link) to `docs/STUDY_INDEX.md`.

## Commit Message Style
- Use clean, human-sounding Conventional Commits: `<type>(<scope>): <concise lowercase summary>`
- Keep the subject <= 72 chars and add a brief 1–3 bullet body explaining *why* if non-obvious.
- No robotic filler words (avoid "comprehensive", "robust", "enhance", "seamlessly", "implement complete solution").
- Example: `feat(features): add shifted lag and cyclical time features without leakage`

## Commit Gate Output Format
When a phase is done and verified, STOP and output ONLY:
- **Phase Complete:** Phase X — <title>
- **Files Changed:** short list
- **Verification:** command + pass/fail + key real numbers
- **Doc Written:** `docs/phase-XX-<slug>.md`
- **Proposed Commit Message:** exact message
- **Proposed Stage Check:** confirm `git status` has no raw data/junk
- Wait for `APPROVE COMMIT` before running `git commit`, and wait for `START PHASE X+1` before starting the next phase.