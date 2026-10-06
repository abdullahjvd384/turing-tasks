# Project log — TB-Science task #381774 (`rough-volatility-inference`)

Author: Abdullah Javed. Turing eval platform, project "Terminal Bench Science" (projectId 198).
Work done with Claude Code on 2026-10-06. This file records every step, decision, error and fix.

---

## 1. Idea selection

Lessons carried over from #381730 (Hawkes), where both frontier models passed twice:

- When the instruction states a model, strong agents fit it with flexible, modern methods.
- When **"be more flexible" fixes every trap**, the task does not break them.
- The new task therefore needs a bias that comes from **what is observed**, not from the model
  family.

Ideas considered:

1. **rough volatility** (chosen);
2. extreme-value return levels with declustering;
3. capture–recapture abundance with heterogeneity.

No overlap with the 70 approved TB-Science tasks. Statistics has only
`highdim-mediation-debiasing`, `small-area-equivalence` and `symbolic-regression`.

**The science.**

- Gatheral, Jaisson & Rosenbaum (2018) estimate H ≈ 0.1 with a log-variogram regression on
  daily realized variance.
- Cont & Das (2022) and Fukasawa, Takabatake & Westphal (2022) show that this regression is
  biased.
- The author chose this idea on 2026-10-06.

## 2. Prototype findings (scratch scripts, in order)

1. **Two opposing biases in the GJR regression** (prototype v1/v2):
   - **daily integration** makes H too high (+0.05 to +0.16 on true integrated variance);
   - **proxy measurement error and noise** make H too low.
   - The net textbook error depends on H: +0.06 at H = 0.05, −0.21 at H = 0.5.
2. **The variogram least-squares fit is too imprecise.**
   - The spread was 0.06–0.2. With the noise variance fixed from realized quarticity, the fit
     was biased (the delta method was off by 20–45%).
   - Switched to a **Whittle likelihood** with the aliased spectrum of daily-averaged fOU plus
     white measurement noise. This is the Fukasawa et al. approach.
3. **The smooth case needs realistic parameters.**
   - Slow mean reversion with H = 0.5 gave a log-vol s.d. of 1.6. That is unrealistic, and on
     calm days the proxy was swamped by noise.
   - Fix: choose κ per dataset so that the stationary s.d. of X is 0.39–0.53 (timescales of
     36–1000 days).
4. **5-minute data is not informative enough.** The Whittle spread was 0.045–0.07. Moving to
   **one-minute** data with realistic noise (ω ≈ 1–2e-4) cut it to about 0.025.
5. **Intraday weighting.** Integrated variance weights the open and close more heavily (the
   U-shape). The boxcar transfer function biased H by +0.03 to +0.08 on true IV, so the
   reference uses the estimated intraday weights. On the noisy proxy, boxcar and weighted fits
   agree, so this is not a discriminating trap.
6. **10 → 15 years.** The 10-year calibration (6 × 40 replicates) gave a reference s.d. of about
   0.03, with 0.04 at H = 0.5. The tolerance would have had to be about 0.11 to be safe. Moved
   to 3780 days.
7. **Price-level bug.** A driftless 15-year random walk took prices down to $8.78, where the
   one-cent tick exceeds a one-minute move (found by the blind trial, §4). Starting prices were
   raised to $264–595; all datasets now stay at or above $55.

## 3. Build

- `authoring/provenance/generate_data.py`:
  - exact fGn (Davies–Harte), fOU via the exact AR(1) recursion;
  - U/J intraday profile, compound-Poisson jumps, overnight returns;
  - iid noise and rounding to the cent;
  - gzip CSV with `mtime=0`, so output is deterministic.
- `solution/estimate.py`:
  - proxy: one-minute RV with jumps truncated (bipower + intraday profile), minus 2nω² (pooled
    first-order autocovariance);
  - Whittle: aliased (±60) intraday-weighted fOU spectrum plus white noise; free H, η, κ, s²;
  - about 8 s per dataset.
- `tests/test_state.py`: the hardened harness from #381730 (runner user, in place, no symlinks,
  private workdir, kill all runner processes). Output contract: exactly `{"hurst": number in
  (0, 1)}`. Check: `|ΔH| ≤ TOL_H` on each of 6 hidden datasets.
- `authoring/evidence/variants.py`:
  - flawed estimators: `gjr_rv5`, `gjr_robust`, `whittle_point`, `whittle_nonoise`;
  - positive variants: `whittle_box`, `whittle_rk` (a Parzen realized-kernel proxy).
  - A least-squares variogram variant was dropped: it failed hidden sets 2 and 6 on efficiency
    grounds.
- `controls.py` / `run_controls.py`: 16 controls through the real verifier image.

## 4. Blind expert trial (proxy for a frontier agent)

An Opus agent got an internal test brief built only from the facts checklist, plus the dev data.
It ran in an isolated sandbox and was asked to validate by simulation.

- **Result:** it found both biases itself. Its method used 30-minute blocks, the exact
  block-averaged fOU spectrum and Whittle on differences, with a parametric noise model.
- **Hidden-set errors:** +0.006, −0.001, 0.000, −0.013, −0.018, −0.021, so it **passes**.
- **Conclusion:** a model that self-simulates the stated model can solve the task. Every
  textbook or partial method fails in 100% of calibration replicates.
- **Follow-up tried:** volatility-dependent microstructure noise. It does not bite: the blind
  estimator's worst error was 0.065. Not adopted.
- **Decision (author, 2026-10-06):** ship the current design and let pass5 decide. Fallback if
  no model is broken: the multi-factor redesign. H becomes the *small-scale* exponent, and a slow
  second volatility factor makes daily-frequency fOU fits biased ("rough vs multi-factor"
  debate).

## 5. Status / next steps

- [ ] Final calibration (15 y, price fix): 6 hidden sets × 40 replicates → set `TOL_H` in
      `tests/test_state.py`, write `calibration.md` and `calibration_table.md`.
- [ ] `run_controls.py` (16 controls) → all as expected; README control table.
- [ ] Task README (Difficulty / Reference solution / Verification).
- [ ] Author writes `instruction.md` from `instruction-facts-checklist.md`.
- [ ] Harbor oracle ×5 + nop + offline run. This needs WSL Ubuntu-24.04 + Harbor, which are
      not installed on this machine.
- [ ] Upload the folder contents → validator → auto-review → pass5.

## 6. Environment notes (this machine)

- `.venv` (Python 3.11, pinned stack) for local runs; Docker Desktop for the verifier image.
- Another Claude Code process repeatedly cleans this project's temp folder, which wiped sandboxes
  and background-task output files. Keep long-running outputs inside the repo, or in
  `.calib_tmp/` (gitignored); `run_controls.py` honours `CONTROLS_TMP`.
