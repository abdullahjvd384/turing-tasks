# Tolerance calibration

**Ground truth source.** The graded quantity is the generating Hurst exponent `H` of each hidden
dataset, known by construction from the generator (`dev/task-381774/provenance/generate_data.py`).
No expected value comes from the oracle.

**Procedure** (`calibrate.py`, raw rows in `calibration_runs.jsonl`).
- Each of the 6 hidden parameter sets was re-simulated with **50 fresh seeds** (seed
  `1_000_003·(rep+1) + spec seed`, never the seed of the shipped file), giving 300 datasets of
  3780 days × 391 prices.
- Every dataset was fitted by eleven estimators (`variants.py`), and the signed error `H_hat − H`
  was recorded (`quick_trial_final` added on 2026-10-27 on the same seeds, `calibrate.py` with
  `CALIB_ESTIMATORS=quick_trial_final`, merged by `merge_quickfinal.py`).
- The pinned grading stack was used throughout (numpy 1.26.4, scipy 1.13.1, pandas 2.2.2).
  Replicates 0–24 ran in the verifier image and 25–49 in an identical pinned virtual
  environment.

| Estimator | What it is | Role |
|---|---|---|
| `reference` | the reference solution: 30-minute block proxies from sparse (2–6 min, data-chosen) returns, pooled noise correction; exact block-averaged fBm variogram + noise fitted at lags of 30 min to 1 day | correct |
| `vario_15min` | the same on 15-minute blocks (lags up to 1 day) | correct (positive variant) |
| `vario_hourly` | the same on 65-minute blocks (lags up to 1 day): a less efficient resolution | correct (positive variant) |
| `quick_trial_final` | the quick blind agent's program for the final statement (`blind_trial_quick_final/`), unmodified: cross-variogram of interleaved 5-minute halves, day-level noise correction, lags up to 1-2 days; written without sight of the reference | correct (structurally independent implementation) |
| `quick_trial` | the quick blind agent's program for the intermediate version (`blind_trial_quick/`), unmodified | flawed |
| `fullband_block` | the careful blind agent's program for the first version (`blind_trial/`): fOU spectrum over all frequencies, unmodified | flawed |
| `gjr_rv5` | Gatheral–Jaisson–Rosenbaum (2018) log-variogram regression on log 5-minute RV | flawed |
| `gjr_robust` | the same on the noise- and jump-robust daily proxy | flawed |
| `perday_1min`, `pooled_1min`, `whittle_band` | the reference with 1-minute returns (per-day / pooled noise level) and the band-limited Whittle alternative | informational |

`summarize_calibration.py` produces `calibration_table.md`.

## Chosen tolerance

**`|hurst − H| ≤ 0.09` on every one of the six hidden datasets** (`TOL_H` in
`tests/test_state.py`).

Signed error, mean ± s.d. over 50 replicates, and the largest |error|:

| Hidden set | H | trap | reference | vario_15min | vario_hourly | quick_trial | fullband_block | gjr_rv5 |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.04 | multi-week component | +0.021 ± 0.019 (0.060) | +0.007 ± 0.018 (0.040) | +0.038 ± 0.035 (0.100) | +0.006 ± 0.018 | **+0.220** ± 0.016 | **+0.361** |
| 2 | 0.09 | multi-week component | +0.009 ± 0.022 (0.068) | +0.002 ± 0.017 (0.045) | +0.016 ± 0.032 (0.115) | +0.006 ± 0.022 | **+0.110** ± 0.013 | **+0.213** |
| 3 | 0.12 | day-varying noise | +0.026 ± 0.020 (0.058) | +0.033 ± 0.018 (0.062) | −0.015 ± 0.026 (0.080) | **+0.496** ± 0.218 | −0.032 ± 0.012 | +0.033 |
| 4 | 0.18 | multi-week component | +0.015 ± 0.027 (0.072) | −0.003 ± 0.026 (0.083) | +0.022 ± 0.030 (0.100) | −0.010 ± 0.026 | **+0.167** ± 0.016 | **+0.233** |
| 5 | 0.22 | day-varying noise | +0.021 ± 0.023 (0.070) | +0.017 ± 0.022 (0.068) | −0.000 ± 0.032 (0.077) | **+0.187** ± 0.221 | −0.021 ± 0.010 | −0.018 |
| 6 | 0.26 | day-varying noise | −0.003 ± 0.021 (0.052) | −0.002 ± 0.021 (0.045) | −0.020 ± 0.028 (0.080) | −0.018 ± 0.098 | −0.046 ± 0.016 | −0.043 |

P(all six hidden datasets pass in the same replicate), 50 replicates:

| Estimator | tol 0.07 | tol 0.08 | **tol 0.09** | tol 0.10 |
|---|---|---|---|---|
| reference | 98% | 100% | **100%** | 100% |
| vario_15min | 98% | 98% | **100%** | 100% |
| vario_hourly | 66% | 78% | **88%** | 98% |
| quick_trial | 0% | 6% | **6%** | 8% |
| fullband_block | 0% | 0% | **0%** | 0% |
| gjr_rv5, gjr_robust | 0% | 0% | **0%** | 0% |
| perday_1min (informational) | 2% | 6% | 14% | 36% |
| pooled_1min (informational) | 80% | 88% | 96% | 98% |
| whittle_band (informational) | 20% | 28% | 48% | 56% |

How the value was chosen:

- **Correct methods.** The reference's largest error over all 300 hidden fits is 0.072, and the
  15-minute variant's is 0.083. Both pass 0.09 in every replicate. The hourly variant uses a
  coarser, less efficient resolution (error s.d. about 0.03) and passes all six datasets in 88%
  of replicates.
- **Not tighter.** At 0.08 the reference's margin over its own worst error would be under 0.01,
  and the 15-minute variant already misses one replicate.
- **Not looser.** At 0.10 the result does not change for any flawed method, but the
  careful blind agent's program for this version (`blind_trials.md`, trial D) would pass. Its
  worst error on the hidden data is +0.094, from a systematic upward bias of +0.01 to +0.09 on
  every dataset.
- **Flawed methods.** Each fails in at least 92% of replicates. On the datasets where its bias
  shows, its smallest error is:
  - `fullband_block`: 0.195 (hidden 1);
  - `gjr_rv5`: 0.316 (hidden 1);
  - `gjr_robust`: 0.423 (hidden 1);
  - `quick_trial`: misses hidden 3 by more than 0.09 in 47 of 50 replicates (median +0.61).

**Oracle on the actual hidden files** (deterministic, so the same in every Harbor run): errors
+0.023, −0.033, +0.018, +0.033, +0.005, +0.000 on hidden 1–6.

**Scientifically wrong just outside tolerance.** The at-the-money implied-volatility skew of a
rough model scales like T^(H−1/2). An error of 0.09 at the empirical H ≈ 0.1 changes that
exponent from −0.4 to about −0.3, a visibly different term structure. The multi-week trap moves
the full-band fit by +0.11 to +0.22. On hidden 1 that reads a very rough H = 0.04 as 0.26, the
"mildly rough" regime of a different model class. The noise trap moves the one-minute pipeline
by about +0.5, which makes rough volatility look nearly classical.

## Informational estimators

- **The reference pipeline with one-minute returns** (`perday_1min`, `pooled_1min`) is mostly
  fine with a pooled noise level and biased with a per-day level. One-minute returns are not
  fatal in themselves. What fails in `quick_trial` is the whole one-minute processing chain
  (rolling noise level, intraday pattern estimated from noisy returns, a 5-day fit window).
- **The frequency-domain alternative** (`whittle_band`) is accurate on the multi-week datasets.
  On noise datasets it sometimes jumps to a wrong optimum (+0.6), so it is not used as a
  positive variant.

## History

1. **v1** (single fOU, constant noise, tolerance 0.10). Every pass5 rollout reached reward 1.
2. **v2** (smooth multi-week component stated). A quick blind agent solved it (trial A).
3. **v3, this version.** Day-to-day varying noise added in three hidden sets. The reference
   was changed from a band-limited Whittle to the small-scale variogram fit, which is robust
   to the day-level proxy errors the varying noise leaves.
