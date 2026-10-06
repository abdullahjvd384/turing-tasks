# Tolerance calibration

**Ground truth source.** Everything is known by construction from the generator
(`authoring/provenance/generate_data.py`). The branching matrix and spectral radius are the
generating parameters. The endogenous fraction is the realised share of recorded events whose
simulated parent exists. No expected value comes from the oracle.

**Procedure** (`calibrate.py`, raw rows in `calibration_runs.jsonl`). Each of the 9 parameter
sets (3 dev, 6 hidden) was re-simulated with **60 fresh seeds**, giving 540 datasets. Each
dataset was fitted by five estimators, and three errors were recorded against that replicate's
own truth:

- `maxA` = max_ij |A_hat − A|
- `rho` = ρ(A_hat) − ρ(A), stored signed
- `maxf` = max_i |f_hat_i − f_i|

The five estimators:

| Estimator | What it is |
|---|---|
| `oracle` | the reference solution: sum-of-exponentials kernel, shared time-of-day background, AIC over bins, recorded windows only |
| `exp_kernel` | **everything correct except a single-exponential kernel**, which is the approach both frontier models used in the first submission |
| `const` | the oracle kernel with a constant background |
| `per_session` | the oracle kernel with a separate 13-bin background for every session |
| `gaps_ignored` | the oracle model with outages treated as recorded time without events |

`summarize_calibration.py` produces `calibration_table.md`.

## Chosen tolerances

| Quantity | Tolerance | Oracle worst case, hidden datasets (360 fits) | Exponential-kernel fit: best case over 60 replicates |
|---|---|---|---|
| branching-matrix entry | **0.10** | 0.084 | 0.107 (hidden 6), 0.118 (hidden 2) |
| spectral radius (recomputed) | **0.075** | 0.062 (hidden 4) | 0.085–0.111 on hidden 1, 2, 3, 5, 6 |
| endogenous fraction | **0.12** | 0.105 (hidden 4) | 0.128 (hidden 2) |

| Estimator | P(passes all 6 hidden datasets in a replicate) |
|---|---|
| oracle | **100%** (60/60) |
| exp_kernel | **0%** |
| const | 0% |
| gaps_ignored | 0% |
| per_session | 40% (a milder mistake, reported but not used as a trap) |

How the values were chosen:

- **Correct method.** Every tolerance sits above the reference estimator's largest error over
  all 360 hidden-dataset fits.
- **Exponential kernel.** Every tolerance sits below the exponential fit's smallest error on
  the datasets where its bias shows. In every replicate, the exponential-kernel estimator fails
  the spectral-radius check on 5 of 6 hidden datasets. Its bias is **always negative**: it
  under-estimates the spectral radius by 0.06–0.13 (median), because a single exponential
  cannot hold the minutes-long tail of the power-law kernel. That is the documented reason
  exponential-kernel Hawkes fits understate market endogeneity (Hardiman, Bercot & Bouchaud
  2013).
- **Other correct methods.** Two structurally different correct estimators pass the real
  verifier (`control_results.json`):
  - EM / stochastic declustering on a different 5-scale grid;
  - L-BFGS on a 6-scale grid with a continuous piecewise-linear background.
  On the hidden data their worst errors were 0.055 / 0.049 / 0.073.

**Scientifically wrong just outside tolerance.** Hidden dataset 2 has ρ = 0.627. The
exponential-kernel answer of about 0.50 suggests a markedly less reflexive market and fails the
0.075 bar. A fraction error of 0.12 is the difference between "about 45% of flow is endogenous"
and "a third of flow is". The bar rejects that and accepts estimator noise.

## History

- **v1** (exponential kernels in the data): tolerances 0.15 / 0.12 / 0.16 were set with a
  zero-excitation hidden dataset that was very noisy. Both frontier models passed
  (`pass5RewardValidation` failed).
- **v2** (this version): heavy-tailed truncated-Lomax kernels in the data, a multi-timescale
  oracle, and hidden dataset 4 changed to weak excitation (ρ = 0.22). Recalibrated with 60
  replicates per dataset.
