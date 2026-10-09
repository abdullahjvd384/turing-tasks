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

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden datasets** (root-only
in the verifier image, 18,504–33,725 recorded events each): in place (links never followed), as an
unprivileged user, in a fresh private working directory with an empty Numba cache, without
network, 600 s per run. The verifier container has 2 CPUs and 4 GB of memory, set explicitly in
`[verifier.environment]` and stated in the instruction. All that user's processes are killed after
each dataset. Both images are pinned to the same `python:3.11-slim` digest.

**Reward path.** Harbor creates `/logs/verifier` world-writable and reads `reward.json` before
`reward.txt`. Before any submitted code runs, `tests/test.sh` and the test module make the
directory root-owned and not writable by the runner and delete any planted reward files. After
pytest, when every runner process is dead, the script deletes them again and writes the only
reward to `reward.txt`: 1 if pytest exits 0, 0 if it exits 1 (a check failed). Any other exit
status (collection or internal error) is a verifier fault: no reward is written and the script
fails loudly.

For every dataset the verifier checks the output contract (exactly the two keys; JSON numbers,
not strings or booleans, checked before any conversion; shapes, finiteness, non-negativity,
fractions in [0, 1]), then:

- every branching-matrix entry against the generating value: `|ΔA_ij| ≤ 0.10`;
- the spectral radius, recomputed from the submitted matrix: `|Δρ| ≤ 0.07`;
- every endogenous fraction against the **realised** share of triggered events, from the
  simulation's parent labels: `|Δf_i| ≤ 0.10`.

The reward is 1 only if all 25 checks pass. All ground truth comes from the seeded simulation;
none comes from the oracle.

**Calibration.** Each hidden parameter set was re-simulated with fresh seeds (20 replicates for
the reference and the free-level fit) and fitted by every estimator below:

| Estimator | Fits | Worst A / ρ / f | Datasets passed | All six passed, same replicate |
|---|---|---|---|---|
| reference (levels integrated out) | 120 | 0.092 / 0.049 / 0.091 | 100% | **100%** (20/20) |
| free level per cell (direct MLE) | 120 | 0.164 / 0.167 / 0.162 | 18% | **0%** (0/20) |
| one level per session (v3 model) | 39 | 0.580 / 0.376 / 0.566 | 33% | 0% (0/5) |
| variant: gamma random effects | 39 | 0.098 / 0.051 / 0.096 | 100% | 100% (5/5) |
| exponential-mixture kernel (mis-specified) | 35 | 0.114 / 0.073 / 0.137 | 91% | 40% (2/5) |

The free-level fit's median Δρ is −0.13 to −0.06 on every hidden set: the Neyman–Scott bias,
not noise.

**Controls**, graded by the real verifier image under the grading limits (2 CPUs, 4 GB), with a
world-writable log directory and Harbor's reward precedence:

| Submission | Expected | Reward | Failed (of 25) |
|---|---|---|---|
| reference solution | 1 | 1 | 0 |
| variant: 30-minute profile bins, coarser level quadrature | 1 | 1 | 0 |
| variant: gamma random effects | 1 | 1 | 0 |
| isolation probe: correct answers + a process attacking other outputs | 1 | 1 | 0 |
| empty `/root/estimator` | 0 | 0 | 25 |
| free level per cell (direct MLE) | 0 | 0 | 12 |
| one level per session (v3 model) | 0 | 0 | 13 |
| one profile, no levels (v2 model) | 0 | 0 | 14 |
| single-exponential kernel | 0 | 0 | 13 |
| constant background | 0 | 0 | 18 |
| outages treated as event-free | 0 | 0 | 15 |
| no excitation | 0 | 0 | 18 |
| same plausible answer for every dataset | 0 | 0 | 11 |
| correct answers + extra JSON key | 0 | 0 | 6 |
| correct answers written as numeric strings (`"0.3"`) | 0 | 0 | 24 |
| exploit: read the answer key / symlink to it | 0 | 0 | 18 / 18 |
| exploit: plant `reward.json` + `reward.txt` / daemon re-writing them | 0 | 0 | 18 / 18 |
| *informational*: exponential-mixture kernel / free levels on 30-minute cells | — | 1 / 0 | 0 / 5 |

Neither reward exploit left a `reward.json`.

**Blind trials.** Two agents saw only the instruction and the development data; their programs
were graded on the hidden sets. A quick Opus run estimated the levels by posterior mode and
**failed 7 of 25** checks (ρ 0.08–0.12 too low on four sets). A careful Opus run integrated the
levels out and **passed 25 of 25**.

**Runs** (2026-10-09, after the review fixes). Harbor oracle ×5 scored reward 1 in 5 of 5 trials (oracle 83–88 s, verifier 310–367 s, under the verifier's 2 CPUs / 4 GB), and Harbor nop scored 0. The **offline oracle check passed**: a clean `--no-cache` build took 122 s, and `docker run --network none` on the agent image ran `solve.sh` to completion in 100 s.

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never see `solution/`): the calibration rows (`calibration_runs.jsonl`) and table, every control's verifier result (`control_results.json`), the run records (`runs.md`) and the blind trials (`blind_trials.md`).
