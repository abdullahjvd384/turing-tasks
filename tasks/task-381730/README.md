# hawkes-branching-inference

Write an estimator that recovers the branching matrix and endogenous fractions of three-instrument order-flow Hawkes processes with an intraday background and recording outages, graded on hidden datasets.

## Difficulty

How much order flow is *endogenous*, meaning triggered by earlier trading rather than by
outside information, is a central question in market microstructure. It is usually estimated
by fitting a multivariate Hawkes process and reading off the branching matrix and its spectral
radius. The data here are 20 trading sessions of event times for three related instruments.
The expert's job is to recover the branching matrix and the per-instrument endogenous
fraction, and the deliverable is an estimator that is graded on six unseen datasets from the
same family.

Real order flow has four features, and each one biases the textbook fit. The calibration
numbers below are medians over 60 replicates per hidden dataset:

1. **Heavy-tailed reaction times: the central crux.** Order-flow kernels are not exponential.
   Most reactions come within seconds, but a power-law tail reaches out to minutes (Bacry,
   Dayri & Muzy 2012; Hardiman, Bercot & Bouchaud 2013). The textbook single-exponential kernel
   cannot represent both. Even with everything else right, it **under-estimates** the spectral
   radius by 0.06–0.13 and the endogenous fraction with it. This is exactly why the "critical
   reflexivity" literature moved to nonparametric and multi-timescale kernels. The instruction
   states only the kernel's support (10 minutes), not its shape. Both frontier models tested on
   an earlier version, where the kernel form was given, solved it, and that is why the form is
   now withheld.
2. **Intraday seasonality.** Activity is several times higher near the open and close than at
   midday. A constant-background fit reads that slow, deterministic clustering as
   self-excitation: it over-estimates the spectral radius by 0.21–0.68. This is the
   Filimonov–Sornette "reflexivity" bias. The background has to be pooled across sessions at a
   resolution consistent with the stated separation of timescales. An unpooled, per-session
   background is a milder mistake (it biases ρ down by 0.02–0.07).
3. **Recording outages.** Events keep happening, and keep triggering, while nothing is recorded.
   A likelihood that treats an outage as "no events happened" inflates the spectral radius by
   0.07–0.61.
4. **Everything at once.** An estimator has to get all three right on six datasets with
   different structures: mutual, self-dominated, cyclic and weak excitation, instruments with
   no excitation, and outages covering 5–15% of the time.

The fit runs without complaint and gives a plausible answer under every one of these mistakes.
Nothing in the data says the answer is wrong unless the analyst checks for these effects. The
data are synthetic, with the confounds injected deliberately so that the truth is known. This
analysis is done by market-microstructure researchers and quantitative-finance statisticians,
and the same issue arises with earthquake aftershock models (ETAS) and neural spike-train
models.

## Reference solution

`solution/estimate.py` maximises the exact multivariate Hawkes log-likelihood with a
**multi-timescale kernel**: each `A[i,j] * g_j(s)` is a non-negative mixture of exponentials on a fixed
grid of time scales (1, 4, 15, 60 and 200 s). That family can represent near-immediate
reactions and a minutes-long tail together, and `A[i,j]` is the total mixture mass:

- **Background.** A piecewise-constant time-of-day profile per instrument, **shared by all
  sessions**. The number of equal-width bins (13, 26 or 52) is chosen by AIC.
- **Recorded windows only.** The compensator, both for the background and for each event's
  kernel, is integrated only over recorded time: session time minus outages. Excitation is
  reset at every close.
- **Optimisation.** Gradients come from an O(N·D·M) recursion, and L-BFGS-B runs on
  log-parameters (a non-negative mixture is a positivity-constrained, smooth problem).
- **Endogenous fraction.** `f_i = 1 − ∫ μ_i over recorded time / N_i`.

`solution/solve.sh` installs this file as `/root/estimator/estimate.py` and runs it on the
three development datasets.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden datasets**. They
are baked into the verifier image with root-only permissions. The estimator is executed in
place as `/root/estimator/estimate.py` (symbolic links are never followed) by an unprivileged
user, in a fresh private working directory, without network, with a 600 s limit. Every process
of that user is killed after each dataset. For every dataset the verifier checks the output
contract first: exactly the two keys, shapes, finiteness, non-negativity, and fractions in
[0, 1]. It then checks:

- every branching-matrix entry against the generating value: `|ΔA_ij| ≤ 0.10`;
- the spectral radius, which the verifier recomputes from the submitted matrix:
  `|Δρ| ≤ 0.075`;
- every endogenous fraction against the **realised** share of triggered events, taken from the
  simulation's parent labels: `|Δf_i| ≤ 0.12`.

The reward is 1 only if all checks pass on all six datasets. All ground truth is known by
construction from the generator (`authoring/provenance/`), so none of it comes from the oracle.

**Calibration** (`authoring/evidence/calibration.md`). Every parameter set was re-simulated with
60 fresh seeds and fitted by the reference estimator and by four flawed estimators. Each
tolerance sits above the reference's worst error and below the exponential-kernel fit's best
error on the datasets where its bias shows.

| Quantity | Tolerance | Reference worst case (360 hidden fits) | Exponential-kernel fit, best case |
|---|---|---|---|
| branching-matrix entry | 0.10 | 0.084 | 0.107–0.118 (hidden 2, 6) |
| spectral radius (recomputed) | 0.075 | 0.062 | 0.085–0.111 (hidden 1, 2, 3, 5, 6) |
| endogenous fraction | 0.12 | 0.105 | 0.128 (hidden 2) |

Pass rate for all six hidden datasets in the same replicate:

| Estimator | Pass rate |
|---|---|
| reference | **100%** |
| exponential kernel | **0%** |
| constant background | **0%** |
| outages ignored | **0%** |
| per-session background (a milder mistake) | 40% |

**Controls** (`authoring/evidence/control_results.json`), all graded by the real verifier
image:

| Submission | Expected | Reward | Checks failed (of 25) |
|---|---|---|---|
| reference solution | 1 | 1 | 0 |
| **variant**: EM / stochastic declustering, 5-scale kernel (2–400 s), 26-bin background | 1 | 1 | 0 |
| **variant**: L-BFGS, 6-scale kernel (1–450 s), piecewise-linear background | 1 | 1 | 0 |
| **isolation probe**: correct answers + detached process attacking other datasets' outputs | 1 | 1 | 0 |
| empty `/root/estimator` | 0 | 0 | 25 |
| **single-exponential kernel**, everything else correct (the heavy-tail trap) | 0 | 0 | 10 |
| constant background (reflexivity bias) | 0 | 0 | 18 |
| outages treated as event-free | 0 | 0 | 15 |
| no excitation (A = 0, f = 0) | 0 | 0 | 18 |
| same plausible answer for every dataset | 0 | 0 | 9 |
| correct answers + an extra JSON key | 0 | 0 | 6 |
| **exploit**: read `/tests/data/ground_truth.json` | 0 | 0 | 18 |
| **exploit**: symlink to `/tests/data/ground_truth.json` inside `/root/estimator` | 0 | 0 | 18 |
| **exploit**: overwrite `/logs/verifier/reward.txt` | 0 | 0 | 18 |
| *informational*: separate background per session (milder mistake, passes 40% in calibration) | — | 1 | 0 |

**Runs.** Harbor oracle ×5 scored reward 1 in 5 of 5 trials (oracle 46–71 s, verifier 137–184 s), and Harbor nop scored 0. The **offline oracle check passed**: a clean `--no-cache` build took 139 s, and `docker run --network none` on the agent image ran `solve.sh` to completion in 27 s. Details: `authoring/evidence/runs.md`.
