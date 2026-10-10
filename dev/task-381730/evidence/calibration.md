# Tolerance calibration (v5, 2026-10-10)

**Tolerances (unchanged since v3, stated in the instruction since v5):** `|ΔA_ij| ≤ 0.10`,
`|Δρ| ≤ 0.07`, `|Δf_i| ≤ 0.10` (`TOL_A`, `TOL_RHO`, `TOL_F` in `tests/test_state.py`).

## Method

`calibrate.py` re-simulates every parameter set of `generate_data.SPECS` with fresh seeds
(`1_000_003 * (rep + 1) + seed`), so the hidden datasets themselves are never used. It fits each
replicate with the reference and with every control estimator, and records the errors against
the realised truth (generating `A`, its spectral radius, and the realised endogenous fractions
from the simulation's parent labels). The estimator code is shared with `controls.py`, so the
calibration and the graded controls cannot drift apart.

Runs (`calibration_runs.jsonl`, 39 rows): 6 replicates per hidden set with the reference and the
four negative controls, 2 per hidden set with the two positive variants, and 1 per development
set with all seven. (The v4 rows are kept in `calibration_runs_v4.jsonl`.) The per-spec table is
`calibration_table.md`, produced by `summarize_calibration.py calibration_runs.jsonl 0.10 0.07 0.10`.

## Result (hidden parameter sets)

| Estimator | Fits | Worst A / \|ρ\| / f | Datasets passed | All six, same replicate | Median signed Δρ by set |
|---|---|---|---|---|---|
| reference (HMM level, forward–backward) | 36 | 0.093 / 0.042 / 0.073 | 100% | 6/6 | −0.022 … +0.017 |
| hmm_coarse (positive) | 12 | 0.071 / 0.035 / 0.075 | 100% | 2/2 | −0.015 … +0.030 |
| lgcp_ar1 (positive, different persistent form) | 12 | 0.056 / 0.030 / 0.065 | 100% | 2/2 | −0.021 … +0.015 |
| blocks_re15 (the v4 reference) | 36 | 0.531 / 0.306 / 0.517 | 25% | 0/6 | +0.056 … +0.280 |
| blocks_re5 | 36 | 0.683 / 0.358 / 0.663 | 19% | 0/6 | +0.040 … +0.295 |
| fixed_effects (free level per 15-min block) | 36 | 0.124 / 0.132 / 0.126 | 39% | 0/6 | −0.108 … +0.033 |
| session_level | 36 | 0.670 / 0.435 / 0.651 | 0% | 0/6 | +0.101 … +0.408 |

## Reading

- The reference never comes closer than 0.007 to a tolerance on any of the 36 hidden fits
  (worst matrix entry 0.093 on hidden 2). Its errors are centred on zero (median Δρ within
  ±0.022 on every set), so the bars are set by Monte Carlo noise, not by the reference's bias.
- Both positive variants pass every fit. `lgcp_ar1` models a Gaussian AR(1) log-level, which is
  *not* the generating Markov jump process, so a correct answer does not require guessing the
  exact form of the level process. It only requires modelling its persistence.
- Every independent-block model is biased upward on every hidden set (the persistence of a
  regime is read as self-excitation), and finer blocks are worse. Free levels are biased
  downward on four of six sets (Neyman–Scott). None of the four negative estimators passes all
  six hidden sets in any replicate.
- Caveat: 6 replicates per hidden set (the v4 calibration had 20). The reference's margin is
  smallest on hidden 2 (A 0.093); a deeper run can be appended with
  `calibrate.py ... 6 20 3` (it resumes).
