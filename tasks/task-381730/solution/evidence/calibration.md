# Tolerance calibration (v4)

**Ground truth source.** Everything is known by construction from the generator
(the seeded generator, kept in the author's repository). The branching matrix and spectral radius are the
generating parameters. The endogenous fraction is the realised share of recorded events whose
simulated parent exists. No expected value comes from the oracle.

**Procedure** (`calibrate.py`, raw rows in `calibration_runs.jsonl`, table in
`calibration_table.md`). Every parameter set was re-simulated with fresh seeds (seed
`1_000_003·(rep+1) + spec seed`, never the seed of the shipped file): fresh cell levels, event
draws and outages. Each dataset was fitted by the estimators below, which share their code with
`controls.py`, and three errors were recorded against that replicate's own truth:

- `maxA` = max_ij |A_hat − A|
- `rho` = ρ(A_hat) − ρ(A), stored signed
- `maxf` = max_i |f_hat_i − f_i|

The run has two stages: a first pass of 5–7 replicates per set with every estimator, then the
reference and the free-level fit extended to **20 replicates per hidden set** (the comparison the
tolerances rest on). Workers were single-threaded, with `PYTHONDONTWRITEBYTECODE=1`.

| Estimator | What it is | Role |
|---|---|---|
| `oracle` | `solution/estimate.py`: random-effect 15-minute levels integrated out (EM + 81-point quadrature), shared profile, exact truncated power-law kernel, recorded windows | reference |
| `fixed_effects` | the same model with the ~1560 cell levels as free parameters | the direct MLE: Neyman–Scott trap |
| `session_level` | one free level per session × shared profile (the v3 model) | ignores within-session regimes |
| `re_gamma` | the oracle with gamma instead of lognormal random effects | positive variant |
| `re_expmix` | random-effect levels, non-negative exponential-mixture kernel | mis-specified kernel; informational |

## Chosen tolerances: A 0.10, ρ 0.07, f 0.10 (unchanged from v3)

Hidden datasets, all fits pooled:

| Estimator | Fits | Worst maxA | Worst |Δρ| | Worst maxf | Datasets passed | All six pass, same replicate | Median signed Δρ per set |
|---|---|---|---|---|---|---|---|
| oracle | 120 | 0.092 | 0.049 | 0.091 | 100% | **100%** (20/20) | −0.008 … +0.010 |
| fixed_effects | 120 | 0.164 | 0.167 | 0.162 | 18.3% | **0%** (0/20) | −0.132 … −0.055 |
| session_level | 39 | 0.580 | 0.376 | 0.566 | 33.3% | 0% (0/5) | +0.046 … +0.315 |
| re_gamma | 39 | 0.098 | 0.051 | 0.096 | 100% | 100% (5/5) | −0.005 … +0.011 |
| re_expmix | 35 | 0.114 | 0.073 | 0.137 | 91.4% | 40% (2/5) | +0.003 … +0.053 |

How the values hold up:

- **Correct method.** The bars were set in v3 and were not tuned for v4. Over 120 hidden fits the
  reference never exceeds them; its largest errors are 0.092 (A) and 0.091 (f) on hidden 3, and
  0.049 (ρ). Every one of the 20 complete replicates passes all six hidden sets.
- **The trap.** The direct MLE with free levels is biased low in ρ on every hidden set (median
  −0.13 to −0.06) and fails at least one hidden set in all 20 replicates. It passes hidden 6
  (cyclic cross-excitation, weakest bias) and occasionally hidden 4; elsewhere it fails in every
  replicate.
- **The v3 model** (one level per session) over-estimates ρ by up to +0.38 and never passes all
  six.
- **Variants.** The gamma random-effect variant passes everywhere, so the verdict does not hinge
  on the lognormal prior. The exponential-mixture kernel contradicts the stated family; it
  passes most datasets but not reliably, so it is informational, not a positive control.

**Scientifically wrong just outside the bar.** The free-level fit reports ρ ≈ 0.34 for hidden 1
(true 0.45) and endogenous fractions about 0.12 too low: "a third of the flow is endogenous"
instead of "almost half". The ρ bar of 0.07 rejects that and accepts the reference's noise.

## History

- **v1** (exponential kernels, identical days) and **v2** (heavy-tailed kernels): both frontier
  models passed pass5.
- **v3** (market-wide session levels): passed pass5 as well; the bars 0.10 / 0.07 / 0.10 come
  from its 50-replicate calibration.
- **v4** (this version): activity levels on 15-minute cells, iid lognormal and stated in the
  instruction. pass5 broke at least one model (run #22563). This calibration was deepened for the
  human reviewer (2026-10-08) without touching the bars.
