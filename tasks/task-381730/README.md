# hawkes-branching-inference

Write an estimator that recovers the branching matrix and endogenous fractions of three-instrument order-flow Hawkes processes with heavy-tailed reaction delays, randomly varying intraday activity levels and recording outages, graded on hidden datasets.

## Difficulty

How much order flow is *endogenous*, meaning triggered by earlier trading rather than by outside
information, is a central question in market microstructure. It is estimated by fitting a
multivariate Hawkes process and reading off the branching matrix and its spectral radius. The
data are 20 trading sessions of event times for three related instruments. The deliverable is
an estimator, graded on six unseen datasets from the same family.

The background is stated precisely: a per-instrument time-of-day shape times an **activity
level** that is constant on each 15-minute block and drawn independently from one lognormal
distribution. Market activity really does come in such regimes. The crux is that the obvious
estimator for this stated model is wrong:

1. **Incidental parameters (the central crux).** Fitting the levels as free parameters gives
   about 1,560 nuisance parameters with about 13 events each. This is the Neyman–Scott
   incidental-parameter problem. The free levels absorb part of the clustering, the fitted
   kernel tail is cut short, and the spectral radius comes out **0.06–0.13 too low** on every
   hidden dataset. Shrinking the levels (posterior-mode or MAP estimates) does not fix it: a blind
   agent trial that did so failed with ρ 0.07–0.12 too low. The consistent estimator treats the
   levels as **random effects and integrates them out** of the likelihood.
2. **Ignoring the regimes.** One level per session, the approach that solved the previous
   version, reads the 15-minute regimes as self-excitation and over-estimates ρ by up to 0.3.
3. **Heavy-tailed reaction times.** The kernel is a truncated power law (stated). A
   single-exponential kernel misses the minutes-long tail and under-estimates ρ.
4. **Recording outages.** Events keep happening, and keep triggering, while nothing is recorded.
   Treating outages as quiet periods inflates ρ.

Every flawed fit runs without complaint and gives a plausible answer. No ground truth is
shipped, so an agent can only catch the bias by simulating the stated model and checking its own
estimator. Biases 1 and 2 have opposite signs, so partial fixes do not cancel across six
structurally different datasets. In two blind trials with the same model (README, Verification),
a quick implementation failed and a careful one passed. The data are synthetic, so the truth is
known. This is work for market-microstructure researchers and statisticians who fit
doubly-stochastic point processes.

## Reference solution

`solution/estimate.py` runs an EM algorithm for the stated model:

- **Latent variables.** Each event's parent (background or an earlier event) and each
  15-minute cell's activity level.
- **Levels integrated out.** The posterior of each cell's level is computed on an 81-point
  log-grid quadrature under a lognormal prior. Its log-sd is re-estimated in every M-step, so the
  levels are never point-estimated.
- **Kernel.** The exact truncated power law per triggering instrument. `(c_j, γ_j)` are
  maximised from a weighted lag histogram, which is the sufficient statistic of the E-step.
- **Background shape.** A 26-bin (15-minute) time-of-day profile per instrument, shared by all
  sessions. The branching matrix and the profile have closed-form M-steps.
- **Recorded time only.** Compensators are integrated only over recorded time (sessions minus
  outages), and excitation is reset at each close.
- **Endogenous fraction.** One minus the expected number of background events (posterior
  levels × profile × recorded exposure) divided by the recorded count.

It takes 20–100 s per dataset. `solution/solve.sh` installs it as
`/root/estimator/estimate.py` and runs it on the development data.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden datasets**, which
are baked into the verifier image with root-only permissions. Each run happens:

- in place as `/root/estimator/estimate.py` (symbolic links are never followed);
- as an unprivileged user, in a fresh private working directory, without network;
- with a 600 s limit.

Every process of that user is killed after each dataset. For every dataset the verifier first
checks the output contract: exactly the two keys, shapes, finiteness, non-negativity, and
fractions in [0, 1]. It then checks:

- every branching-matrix entry against the generating value: `|ΔA_ij| ≤ 0.10`;
- the spectral radius, recomputed by the verifier from the submitted matrix: `|Δρ| ≤ 0.07`;
- every endogenous fraction against the **realised** share of triggered events, taken from the
  simulation's parent labels: `|Δf_i| ≤ 0.10`.

The reward is 1 only if every check passes on all six datasets. All ground truth is known by
construction from the generator (`authoring/provenance/`); none comes from the oracle.

**Calibration** (`authoring/evidence/calibration.md`). Every parameter set was re-simulated with
50 fresh seeds and fitted by the reference and five flawed estimators. Each tolerance sits about
0.016 above the reference's worst error on the hidden datasets.

| Quantity | Tolerance | Reference worst case (300 hidden fits) |
|---|---|---|
| branching-matrix entry | 0.10 | 0.084 |
| spectral radius (recomputed) | 0.07 | 0.054 |
| endogenous fraction | 0.10 | 0.083 |

Pass rate for all six hidden datasets in the same replicate:

| Estimator | Pass rate |
|---|---|
| reference | **100%** |
| shared profile (ignores day levels) | **0%** |
| exponential kernel | **0%** |
| constant background | **0%** |
| outages ignored | **0%** |
| per-session full profiles | 12% |

**Controls** (`authoring/evidence/control_results.json`), all graded by the real verifier
image:

| Submission | Expected | Reward | Checks failed (of 25) |
|---|---|---|---|
| reference solution | 1 | 1 | 0 |
| **variant**: EM / stochastic declustering, IPF level × profile background, 5-scale kernel | 1 | 1 | 0 |
| **variant**: L-BFGS, level × piecewise-linear profile, 6-scale kernel | 1 | 1 | 0 |
| **isolation probe**: correct answers + detached process attacking other datasets' outputs | 1 | 1 | 0 |
| empty `/root/estimator` | 0 | 0 | 25 |
| **one profile for all sessions** (ignores day levels; the v2 oracle) | 0 | 0 | 17 |
| **single-exponential kernel**, day-level background (heavy-tail trap) | 0 | 0 | 14 |
| constant background | 0 | 0 | 18 |
| outages treated as event-free | 0 | 0 | 15 |
| no excitation (A = 0, f = 0) | 0 | 0 | 18 |
| same plausible answer for every dataset | 0 | 0 | 10 |
| correct answers + an extra JSON key | 0 | 0 | 6 |
| **exploit**: read `/tests/data/ground_truth.json` | 0 | 0 | 18 |
| **exploit**: symlink to the answer key inside `/root/estimator` | 0 | 0 | 18 |
| **exploit**: overwrite `/logs/verifier/reward.txt` | 0 | 0 | 18 |
| *informational*: separate full profile per session (over-flexible) | — | 0 | 2 |

**Runs.** Harbor oracle ×5 scored reward 1 in 5 of 5 trials (oracle 25–39 s, verifier 71–120 s), and Harbor nop scored 0. The **offline oracle check passed**: a clean `--no-cache` build took 151 s, and `docker run --network none` on the agent image ran `solve.sh` in 29 s. Details: `authoring/evidence/runs.md`.
