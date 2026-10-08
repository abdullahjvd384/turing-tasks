# Tolerance calibration (v3)

**Ground truth source.** Everything is known by construction from the generator
(`authoring/provenance/generate_data.py`). The branching matrix and spectral radius are the
generating parameters. The endogenous fraction is the realised share of recorded events whose
simulated parent exists. No expected value comes from the oracle.

**Procedure** (`calibrate.py`, raw rows in `calibration_runs.jsonl`). Each of the 9 parameter
sets (3 dev, 6 hidden) was re-simulated with **50 fresh seeds**, giving 450 datasets with fresh
session levels, event draws and outages. Each dataset was fitted by six estimators that share
their code with `controls.py`, and three errors were recorded against that replicate's own
truth:

- `maxA` = max_ij |A_hat − A|
- `rho` = ρ(A_hat) − ρ(A), stored signed
- `maxf` = max_i |f_hat_i − f_i|

The six estimators:

| Estimator | What it is | What it gets wrong |
|---|---|---|
| `oracle` | session level × time-of-day shape, sum-of-exponentials kernel, recorded windows | (reference) |
| `shared_profile` | one time-of-day profile for all sessions (the v2 oracle) | ignores session activity levels |
| `exp_kernel` | oracle background, single-exponential kernel (profiled time scale) | heavy-tailed reaction times |
| `const` | constant background per instrument | intraday and day-level variation |
| `per_session` | a separate 13-bin profile for every session | over-flexible background |
| `gaps_ignored` | oracle model, outages treated as recorded time with no events | recording outages |

## Chosen tolerances: A 0.10, ρ 0.07, f 0.10

| Quantity | Tolerance | Oracle worst case, hidden datasets (300 fits) | Oracle p99 |
|---|---|---|---|
| branching-matrix entry | **0.10** | 0.084 | 0.075 |
| spectral radius (recomputed) | **0.07** | 0.054 | 0.050 |
| endogenous fraction | **0.10** | 0.083 | 0.077 |

| Estimator | P(passes all 6 hidden datasets) | Median signed error in ρ, hidden datasets |
|---|---|---|
| oracle | **100%** (50/50) | −0.016 … +0.010 |
| shared_profile | **0%** | **+0.135 … +0.573** |
| exp_kernel | **0%** | **−0.145 … −0.062** |
| const | 0% | +0.243 … +0.702 |
| gaps_ignored | 0% | +0.059 … +0.584 |
| per_session | 12% | −0.076 … +0.023 |

How the values were chosen:

- **Correct method.** Each tolerance sits about 0.016 above the oracle's worst error across all
  300 hidden-dataset fits.
- **Flawed methods.** Each of the four modelling mistakes fails at least one hidden dataset in
  every replicate. The two dominant ones have **opposite signs**:
  - Ignoring the session activity level inflates endogeneity, because busy days look like
    excitation.
  - An exponential kernel deflates it, because it misses the heavy tail.
  So an estimator cannot pass by being "roughly right" through cancelling errors on all six
  datasets.
- **Other correct methods.** Two structurally different correct estimators pass the real
  verifier (`control_results.json`):
  - EM / stochastic declustering with an iterative-proportional-fitting background;
  - L-BFGS with a continuous piecewise-linear profile and a 6-scale kernel.
  Their worst errors on the hidden data were 0.051 / 0.029 / 0.058.

**Scientifically wrong just outside tolerance.** Hidden dataset 1 has ρ = 0.454. The
shared-profile answer of about 0.80 describes a market close to critical, a qualitatively wrong
conclusion. The bar rejects it by a factor of five. An endogenous-fraction error of 0.10 is the
difference between "half of the flow is endogenous" and "40% is".

## History

- **v1** (exponential kernels, identical days): both frontier models passed.
- **v2** (heavy-tailed kernels, identical days): both frontier models passed again, because
  flexible-kernel MLE is standard practice.
- **v3** (this version): adds market-wide session activity levels (±35–55%), so the background
  is `level_s × shape_i(time of day)`. The instruction states that only the shape is shared
  across sessions. Recalibrated with 50 replicates per dataset.
