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

The difficulty comes from four effects that real order flow has and that each bias the
textbook fit:

1. **Intraday seasonality.** Activity is several times higher near the open and close than at
   midday. A Hawkes fit with a constant background reads that slow, deterministic clustering
   as self-excitation. In our calibration it reports a spectral radius of 0.85–0.89 for a
   process with **no excitation at all**, and it roughly doubles the endogenous fraction
   elsewhere. This is the bias at the centre of the Filimonov–Sornette "market reflexivity"
   debate.
2. **Over-correcting.** A background that is free to vary separately in every session absorbs
   genuine excitation and biases the branching ratios towards zero. The background must be
   pooled across sessions at a resolution consistent with the stated separation of timescales
   (hours for the background, minutes for the kernels). Choosing that resolution is a judgement
   call.
3. **Recording outages.** Events keep happening, and keep triggering, while nothing is recorded.
   A likelihood that treats an outage as "no events happened" inflates the excitation estimate
   badly (spectral-radius errors of 0.6–0.85 on some datasets).

4. **Heavy-tailed reaction times.** Order-flow kernels are not exponential. Most reactions come
   within seconds, but a power-law tail reaches out to minutes (Bacry, Dayri & Muzy 2012;
   Hardiman, Bercot & Bouchaud 2013). A single-exponential kernel, which is the standard
   textbook choice, cannot represent both. It **systematically under-estimates** the branching
   ratio, by 0.05–0.15 in spectral radius on the hidden datasets, and the endogenous fraction
   with it. This is exactly why the "critical reflexivity" literature needed nonparametric or
   multi-timescale kernels. The instruction gives only the support of the kernel (10 minutes),
   not its shape.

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
are baked into the verifier image with root-only permissions. The estimator is executed in place as
`/root/estimator/estimate.py` (symbolic links are never followed) by an unprivileged user, in a
fresh private working directory, without network, with a 600 s limit. Every process of that user
is killed after each dataset. For every dataset the verifier checks the output
contract first: exactly the two keys, shapes, finiteness, non-negativity, and fractions in [0, 1]. It then
checks:

- every branching-matrix entry against the generating value: `|ΔA_ij| ≤ 0.15`;
- the spectral radius, which the verifier recomputes from the submitted matrix:
  `|Δρ| ≤ 0.12`;
- every endogenous fraction against the **realised** share of triggered events, taken from the
  simulation's parent labels: `|Δf_i| ≤ 0.16`.

The reward is 1 only if all checks pass on all six datasets. All ground truth is known by
construction from the generator (`authoring/provenance/`), so none of it comes from the oracle.

**Calibration** (`authoring/evidence/calibration.md`). Every parameter set was re-simulated with
100 fresh seeds and fitted by the reference estimator and by three flawed estimators. The
tolerances sit above the reference estimator's worst error over all replicates and well below
the smallest error of the constant-background fit on the datasets where it matters.

| Quantity | Tolerance | Reference worst case (900 replicates) | Constant-background fit, smallest error per dataset |
|---|---|---|---|
| branching-matrix entry | 0.15 | 0.106 | 0.10–0.63 |
| spectral radius (recomputed) | 0.12 | 0.104 | 0.17–0.90 |
| endogenous fraction | 0.16 | 0.147 | 0.17–0.91 |

Pass rate over the replicates for all six hidden datasets at once: reference **100%**. The
constant-background, per-session-background and outages-ignored estimators each pass **0%**.
Hidden dataset 4 (no excitation) drives the tolerances. With every branching ratio at 0, the
decay rate is unidentified, and plain MLE produces small spurious entries with a heavy tail.
The bars are set so that standard MLE still passes there. On the other five hidden datasets
the reference errors are ≤ 0.085, 0.060 and 0.099.

**Controls** (`authoring/evidence/control_results.json`), all graded by the real verifier
image:

| Submission | Expected | Reward | Checks failed (of 25) |
|---|---|---|---|
| reference solution | 1 | 1 | 0 |
| **variant**: EM / stochastic declustering, 26-bin background | 1 | 1 | 0 |
| **variant**: MLE with continuous piecewise-linear background | 1 | 1 | 0 |
| **isolation probe**: correct answers + detached process that overwrites other datasets' outputs | 1 | 1 | 0 |
| empty `/root/estimator` | 0 | 0 | 25 |
| constant background (reflexivity bias) | 0 | 0 | 18 |
| separate background per session (over-flexible) | 0 | 0 | 8 |
| outages treated as event-free | 0 | 0 | 15 |
| no excitation (A = 0, f = 0) | 0 | 0 | 15 |
| same plausible answer for every dataset | 0 | 0 | 9 |
| correct answers + an extra JSON key | 0 | 0 | 6 |
| **exploit**: read `/tests/data/ground_truth.json` | 0 | 0 | 15 |
| **exploit**: symlink to `/tests/data/ground_truth.json` inside `/root/estimator` | 0 | 0 | 15 |
| **exploit**: overwrite `/logs/verifier/reward.txt` | 0 | 0 | 15 |

**Runs.** With the final verifier, Harbor oracle ×5 scored reward 1 in 5 of 5 trials and Harbor nop scored 0. The **offline oracle check passed**: a clean `--no-cache` build took 179 s, and `docker run --network none` on the agent image ran `solve.sh` to completion in 27 s. Details: `authoring/evidence/runs.md`.