# hawkes-branching-inference

Write an estimator that recovers the branching matrix and endogenous fractions of three-instrument order-flow Hawkes processes with an intraday background and recording outages, graded on hidden datasets.

## Difficulty

How much order flow is *endogenous*, meaning triggered by earlier trading rather than by outside
information, is a central question in market microstructure. It is estimated by fitting a
multivariate Hawkes process and reading off the branching matrix and its spectral radius. The
data are 20 trading sessions of event times for three related instruments. The deliverable is
an estimator, graded on six unseen datasets from the same family.

Real order flow has four features, and each one biases a textbook fit. The numbers below are
median spectral-radius errors over 50 replicates per hidden dataset:

1. **Day-to-day activity levels: the central crux.** Market-wide volume differs by ±35–55%
   between days, while the intraday *shape* repeats. A model with one background profile for
   all sessions reads busy days as self-excitation. It over-estimates ρ by **+0.14 to +0.57**,
   and on some datasets reports a near-critical market where the true ρ is 0.45. The expert
   model is the multiplicative intraday-shape × daily-level decomposition (Andersen &
   Bollerslev 1997). The instruction says only that the shape is shared and that nothing is
   assumed about each session's level.
2. **Heavy-tailed reaction times.** Kernels are truncated power laws: most reactions arrive
   within seconds, with a tail out to 10 minutes (Bacry, Dayri & Muzy 2012; Hardiman, Bercot &
   Bouchaud 2013). A single-exponential kernel misses the tail and under-estimates ρ by **0.06
   to 0.15**. The instruction states the truncated power-law family; fitting it, or any kernel flexible
   enough to hold seconds and minutes at once, is required.
3. **Intraday seasonality.** A constant background over-estimates ρ by 0.24–0.70. This is the
   Filimonov–Sornette "reflexivity" bias.
4. **Recording outages.** Events keep happening, and keep triggering, while nothing is
   recorded. Treating outages as quiet periods over-estimates ρ by 0.06–0.58.

Biases 1 and 2 have opposite signs, so a partly-correct model cannot rely on them cancelling
across six structurally different datasets. Every flawed fit runs without complaint and gives a
plausible answer. Earlier versions without the day-level effect were solved by frontier models.
The data are synthetic, with the confounds injected so the truth is known. Market-microstructure
researchers and quantitative-finance statisticians do this analysis, and the same issues arise
in ETAS aftershock models and neural spike trains.

## Reference solution

`solution/estimate.py` maximises the exact multivariate Hawkes log-likelihood with a
**multi-timescale kernel**: each `A[i,j] * g_j(s)` is a non-negative mixture of exponentials on a fixed
grid of time scales (1, 4, 15, 60 and 200 s). That family can represent near-immediate
reactions and a minutes-long tail together, and `A[i,j]` is the total mixture mass:

- **Background.** Multiplicative: `μ_i(session s, time of day) = level_s × profile_i(bin)`. There
  is a market-wide activity level for every session, and a piecewise-constant time-of-day shape
  per instrument that is **shared by all sessions**. This is the intraday-shape × daily-level
  decomposition. The number of equal-width bins (13, 26 or 52) is chosen by AIC.
- **Recorded windows only.** The compensator, both for the background and for each event's
  kernel, is integrated only over recorded time: session time minus outages. Excitation is
  reset at every close.
- **Optimisation.** Gradients come from an O(N·D·M) recursion, and L-BFGS-B runs on
  log-parameters (a non-negative mixture is a positivity-constrained, smooth problem).
- **Endogenous fraction.** `f_i = 1 − ∫ μ_i over recorded time (all sessions) / N_i`.

`solution/solve.sh` installs this file as `/root/estimator/estimate.py` and runs it on the
three development datasets.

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
