# Tolerance calibration

**Ground truth source.** The graded quantity is the generating Hurst exponent `H` of each hidden
dataset, known by construction from the generator (`authoring/provenance/generate_data.py`).
No expected value comes from the oracle.

**Procedure** (`calibrate.py`, raw rows in `calibration_runs.jsonl`). Each of the 6 hidden
parameter sets was re-simulated with **60 fresh seeds** (seed `1_000_003·(rep+1) + spec seed`,
never the seed of the shipped file), giving 360 datasets of 3780 days × 391 prices. Every
dataset was fitted by seven estimators (`variants.py`), and the signed error `H_hat − H` was
recorded. Runs used the pinned grading stack (verifier image: Python 3.11, numpy 1.26.4,
scipy 1.13.1). Replicates 0–26 were produced earlier in the author's local pinned
environment, and replicates 27–59 in the verifier image. A spot check reproduced an early row
to 2·10⁻⁵ (hidden 1, replicate 0: −0.01971 vs −0.01973).

| Estimator | What it is | Role |
|---|---|---|
| `reference` | the reference solution: jump-truncated, noise-corrected one-minute RV; Whittle with the intraday-weighted, aliased fOU spectrum plus white measurement error | correct |
| `whittle_box` | the same, with a uniform (boxcar) daily average instead of estimated intraday weights | correct (positive variant) |
| `whittle_rk` | boxcar Whittle on a different proxy: a one-minute Parzen realized kernel with its own jump filter | correct (positive variant) |
| `gjr_rv5` | Gatheral–Jaisson–Rosenbaum (2018) log-variogram regression on log 5-minute RV, the published "volatility is rough" estimator | flawed |
| `gjr_robust` | the same regression on the reference's noise- and jump-robust proxy | flawed (fixes the proxy only) |
| `whittle_point` | Whittle with a measurement-error term but point-sampled volatility (no daily integration) | flawed |
| `whittle_nonoise` | Whittle with daily integration but no measurement-error term | flawed |

`summarize_calibration.py` produces `calibration_table.md`.

## Chosen tolerance

**`|hurst − H| ≤ 0.10` on every one of the six hidden datasets** (`TOL_H` in
`tests/test_state.py`).

Signed error, mean ± s.d. over 60 replicates:

| Hidden set | H | reference | whittle_box | whittle_rk | gjr_rv5 | gjr_robust | whittle_point | whittle_nonoise |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.05 | +0.007 ± 0.024 | −0.008 ± 0.020 | −0.003 ± 0.027 | +0.083 ± 0.009 | **+0.142 ± 0.011** | **+0.200 ± 0.013** | −0.021 ± 0.011 |
| 2 | 0.09 | +0.007 ± 0.021 | −0.004 ± 0.017 | −0.006 ± 0.027 | +0.065 ± 0.010 | **+0.129 ± 0.009** | **+0.199 ± 0.013** | −0.016 ± 0.011 |
| 3 | 0.15 | +0.006 ± 0.024 | −0.005 ± 0.021 | −0.005 ± 0.031 | +0.023 ± 0.012 | **+0.109 ± 0.012** | **+0.192 ± 0.016** | −0.022 ± 0.012 |
| 4 | 0.25 | +0.004 ± 0.022 | −0.006 ± 0.024 | −0.002 ± 0.029 | −0.035 ± 0.012 | +0.069 ± 0.013 | **+0.149 ± 0.014** | −0.052 ± 0.012 |
| 5 | 0.40 | +0.003 ± 0.023 | +0.000 ± 0.024 | −0.001 ± 0.029 | **−0.112 ± 0.016** | +0.014 ± 0.013 | +0.084 ± 0.018 | **−0.104 ± 0.013** |
| 6 | 0.50 | +0.004 ± 0.036 | +0.004 ± 0.038 | +0.006 ± 0.044 | **−0.179 ± 0.017** | −0.040 ± 0.016 | +0.027 ± 0.024 | **−0.170 ± 0.014** |

Bold: the mean bias exceeds the tolerance.

P(all six hidden datasets pass in the same replicate), 60 replicates:

| Estimator | tol 0.08 | tol 0.09 | **tol 0.10** | tol 0.11 |
|---|---|---|---|---|
| reference | 98.3% | 100% | **100%** | 100% |
| whittle_box | 98.3% | 100% | **100%** | 100% |
| whittle_rk | 90.0% | 91.7% | **96.7%** | 100% |
| gjr_rv5 | 0% | 0% | **0%** | 0% |
| gjr_robust | 0% | 0% | **0%** | 0% |
| whittle_point | 0% | 0% | **0%** | 0% |
| whittle_nonoise | 0% | 0% | **0%** | 0% |

How the value was chosen:

- **Correct methods.** The largest error of the reference over all 360 hidden fits is 0.081
  and of `whittle_box` 0.085, both on hidden 6 (H = 0.5, the least informative case: the
  error s.d. is 0.036 there against 0.021–0.024 elsewhere). 0.10 leaves a margin above both.
  The realized-kernel variant uses a noisier proxy (s.d. 0.044 on hidden 6). It passes all six
  datasets in 58 of 60 replicates; both misses are on hidden 6, by at most 0.009.
- **Flawed methods.** Each fails at least one hidden dataset in every replicate. The smallest
  error each one achieves on the dataset where its bias shows is: `gjr_robust` 0.120 (hidden 1),
  `whittle_nonoise` 0.137 (hidden 6), `gjr_rv5` 0.143 (hidden 6), `whittle_point` 0.175
  (hidden 1). 0.10 lies below all of them.
- **Not tighter.** At 0.08 the reference itself fails 1 replicate in 60.
- **Not looser.** 0.11 would let the realized-kernel variant pass every replicate, but leaves
  only 0.01 of margin below `gjr_robust` on hidden 1.

**Oracle on the actual hidden files** (deterministic; the same in every Harbor run): errors
+0.025, +0.016, +0.016, −0.003, +0.001, +0.011 on hidden 1–6.

**Scientifically wrong just outside tolerance.** The at-the-money implied-volatility skew of a
rough model scales like T^(H−1/2). An error of 0.10 at the empirical H ≈ 0.1 changes that
exponent from −0.4 to −0.3, a different model for the whole term structure. At the other end,
the textbook regression reports H ≈ 0.32 on classical H = 0.5 volatility (hidden 6, error
−0.18): it calls a diffusive model rough, which is exactly the artefact under debate. The bar
rejects both and accepts estimator noise.

## Each trap, quantified

| Mistake | Fails on | Pass rate at 0.10 on those sets |
|---|---|---|
| textbook regression on 5-min RV (`gjr_rv5`) | hidden 5, 6 (too rough on smooth data) | 22%, 0% |
| noise-robust proxy, same regression (`gjr_robust`) | hidden 1, 2, 3 (too smooth on rough data) | 0%, 0%, 23% |
| measurement error modelled, integration ignored (`whittle_point`) | hidden 1–4 | 0% each |
| integration modelled, measurement error ignored (`whittle_nonoise`) | hidden 5, 6 | 37%, 0% |

## History

- Earlier drafts used 10 years of data; the reference s.d. of about 0.04 at H = 0.5 would have
  needed a tolerance near 0.11. Moving to 15 years (3780 days) brought it to 0.036.
- `TOL_H = 0.08` was a placeholder before this calibration; 60 replicates showed that the
  reference fails it 1 time in 60, so it was raised to 0.10.
