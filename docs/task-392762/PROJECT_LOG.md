# Project log — TB-Science task #392762 (`production-line-stop-cascades`)

Built with Claude Code on 2026-10-17 at the author's request: "similar to #390027 but change the
problem statement (not recovering the matrix; something out of the box), more tough, keep the method
but advanced, a mathematics category". **No blind agent trials** (author's decision).

Metadata: `mathematical-sciences` / `applied-mathematics` / `reliability: cascading-stoppage
modelling`; schema 1.4 new structure (`turing/production-line-stop-cascades`).

## 1. Design

- **Base:** #390027's model and code (#381730 + one persistent level of unstated form **shared** by
  the three event types); both pass5 models failed on #390027 and it passed every review.
- **New problem statement (out of the box):** the deliverable is not the branching matrix but two
  counterfactual cascade quantities per station, defined by exact formulas in the instruction:
  - `cascade_size[j]` = sum_i [(I − A)^-1]_ij − 1 (expected stops caused, all generations, by one
    fresh stop on station j);
  - `load_reduction[j]` = 1 − 1ᵀ(I − A_(j))^-1 m / 1ᵀ(I − A)^-1 m, A_(j) = A with column j zeroed
    (fraction by which the long-run total stop rate falls if station j's stops caused no stops).
  Truth: analytic from the generating A and m (`generate_data.cascade_quantities`), never estimated.
- **Why tougher:** both pass through (I − A)^-1, so the biases that the per-station-level and block
  models put into A are amplified; the two cruxes of #390027 (persistence, sharing) are unchanged.
- **Domain mapping:** 3 stations of a production line; micro-stops cause follow-on stops (blocking /
  starving) with a truncated Lomax delay (600 s, c 1–10 s); 20 shifts of 6.5 h; shift profile;
  shared line-condition level (material batch, ambient, crew); data-logger outages.
  `stops.csv` (time, station), `shifts.csv` (shift, start, end), `outages.csv` (start, end).
- New parameter sets and seeds (dev 811–813, hidden 801–806), #390027's ranges.

## 2. Code changes from #390027

- `solution/estimate.py`: `estimate_A` (the #390027 fit), `empirical_rates` (recorded stops per
  second of recorded shift time), `derived(A, lam)` (the stated formulas with m = (I − A)·lam),
  output keys `cascade_size`, `load_reduction`.
- `tests/test_state.py`: contract on the two keys (JSON types before coercion, finite, κ ≥ 0,
  R ∈ [0, 1]); `test_cascade_size`, `test_load_reduction` (absolute tolerances TOL_K, TOL_R from the
  calibration); 20 checks in total. Isolation, purge, seccomp and offline test unchanged.
- `controls.py`: every control writes the scored quantities through the oracle's `derived()` with the
  recorded rates, so only the fitted A differs between controls. `calibrate.py`: errors on κ and R
  (and A), raw fitted matrices stored.

## 3. instruction.md (DISCLOSE)

Data and model paragraphs: #390027's final text with domain-term substitutions. **Output and
scoring paragraphs are new** (written by Claude as formula-exact definitions in the same style,
because the scored quantities changed); the author should reword them in their own voice keeping
the formulas (facts: `instruction-facts-checklist.md`). Event counts measured: 15,382–36,415
recorded stops, largest hidden / largest dev = 1.71 ("about 15,000–37,000 … 1.7 times").

## 4. Measured facts

- Shift profile: largest change within the first or last hour 1.89×. Kernel c 1–9 s, γ 0.4–0.9.
- Level CV at most 0.795 (bound 1); one-minute correlation at least 0.867 (bound 0.8).
- `sha256(tests/data/ground_truth.json)` = `08bcf9491a6c…a55bb65d`.

## 5. Results (2026-10-17/18)

- **Calibration** (24 fits per estimator): tolerance rule 1.25 × worst correct-estimator error over 72
  fits, rounded up → TOL_K = 0.40 (0.2951), TOL_R = 0.07 (0.0488). Reference / two variants 4/4 joint;
  per-station HMM, shared 15-min blocks, free 15-min levels (62% of sets), one level per shift: 0/4 joint.
- **Controls on the final verifier**: all 20 as expected, no `reward.json`; Harbor nop 0, no exception.
- **Isolation / network / offline / regeneration**: all PASS. **Identifiability**: 67 shifts of κ and R,
  min 0.2 nats free, 0.9 with the stated kernel ranges, none exact.
- Instruction: event counts stated as exact bounds ("between 15,000 and 37,000 … at most 1.75 times"),
  the new hedge rule of make_upload (**minimal AI edit, disclose**).
- **Open risk (2026-10-18):** GPT-6 solved the sibling task #392739 with a pooled, smoothed nonparametric
  shared level (`dev/task-392739/evidence/gpt_trial/`); the same approach may solve this task. Do not
  upload until GPT's program has been run on these hidden sets (`dev/task-392739/evidence/gpt_experiment/`).

## 6. Hardened design finished (2026-10-18)

- Data: D3 design from #392739 (lev_sd 1.1, dwell 280-510 s, c 3-27 s); 7,958-17,226 hidden stops.
- Added the #392739 MMPP comparator (structurally independent, learned jump distribution) as calibration
  estimator and control `mmpp`; shipped as `solution/evidence/mmpp_comparator.py`.
- Calibration 54 correct-estimator fits -> TOL_K 0.50, TOL_R 0.10 (rule 1.25 x worst, rounded up).
  Instruction placeholders filled with 0.50 / 0.10 (**minimal AI edit, disclose**), plus "temporary files
  can be written to" (disclose).
- Controls (machine shared with another session's jobs; trimmed to the essential set): reference 1,
  MMPP 1, smoother 1-min 0, exploits 0, isolation probes 1. Identifiability at the final shifts: min 0.2 nats.
