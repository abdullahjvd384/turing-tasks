# sampled-error-cascades

Write an estimator that recovers the branching matrix and the endogenous fractions of a nightly data pipeline's ingestion-worker, transformation-job and warehouse-load errors, modelled as a Hawkes process with a heavy-tailed delay density, a randomly varying platform-load level shared by the three types, log-collector outages and sampled logging that keeps each error with a known per-type probability while the errors it drops still trigger later errors, graded on hidden datasets.

## Difficulty

In a nightly batch pipeline, one error causes others. A failed ingestion batch leaves a transformation
job without input, a failed transformation is retried with back-off and fails again, and a failed
warehouse load locks a table that the ingestion workers write to. Reliability engineers need to know how
much of the error load is **knock-on** (caused by earlier errors) and how much comes from the platform
itself. Knock-on errors are removed by decoupling the stages; load-driven errors are removed by capacity.
In point-process terms these are the branching structure of a multivariate Hawkes process: the endogenous
fraction of each error type and the spectral radius of the branching matrix (how close the cascade is to
critical). The data are 30 nights of three error types. The deliverable is an estimator, graded on six
unseen datasets from the same family.

The cascade model is stated exactly: one truncated power-law delay density for every pair of types, with
the parameter ranges $ 3 \le c \le 30 $ s and $ 0.4 \le \gamma \le 0.9 $. So are the logging rule, the
metrics and the tolerances. Two features of the data make the stated model hard to estimate correctly.

1. **Sampled logging: the dropped events are parents.** To cut log-ingestion volume, the logging agent
   keeps each error with a fixed per-type probability (0.35–0.70 in the hidden data, given in
   `sampling.csv`), and the log collector has outages in which nothing is kept. The rule is stated
   exactly: it is **independent thinning**, a textbook correction for a Poisson process (divide the rate
   by the probability). Here the dropped errors are real pipeline events that **trigger later errors of
   every type**. In the hidden data, 1.21–1.39 errors go unlogged for every logged error, and 22–27 % of
   the logged errors have an unlogged parent.
   - **Ignoring** the thinning measures an "effective" process. To first order it is
     $ A_{\mathrm{eff}} = P A (I - (I - P) A)^{-1} $, $ P = \mathrm{diag}(p) $: every entry shrinks
     with the logging probability of the triggered type, chains through unlogged intermediates are
     credited directly, and the children of an unlogged error look like background.
   - **Rescaling** row $ i $ by $ 1/p_i $ (the Poisson-style correction) ignores the chains. It credits
     a logged error with its unlogged children's children, so strong self-excitation is overestimated.
   - The consistent approach treats the unlogged errors as latent events and integrates them out (in the
     reference, by imputing them from their full conditional distribution). The first-order inversion of
     $ A_{\mathrm{eff}} $ is only a start: the effective kernel is a mixture of convolution powers of $ g $,
     not a member of the stated family.
2. **A shared platform-load level of unstated form.** Background errors are a nightly profile per type
   times a random load level **shared by the three types**. The level is exogenous, with a stated bound
   on its spread (standard deviation at most 1.6 times the mean) and on its persistence (one-minute
   correlation at least 0.8). The **form of the level process is not given, and it differs between
   datasets**. The hidden sets use three forms, two sets each: lognormal regimes that hold for a few
   minutes (mean 4.7 and 6.7 min) and then **jump by large factors** (log-sd 1.1) at unobserved times
   (hidden_2, hidden_3); a log-Ornstein–Uhlenbeck process sampled exactly on a 5-s grid and held constant
   between grid points (log-sd 1.0–1.05, correlation time 10–13 min; hidden_1, hidden_6), whose only moves
   are Gaussian log increments of standard deviation 0.12–0.13 every 5 s; and a semi-Markov process on
   three or four discrete values with gamma-distributed dwell times (mean 5.8 and 8 min; hidden_4,
   hidden_5). The development data contain one dataset of each form. Cascades follow their cause by seconds
   to several minutes, so the time scales of level and cascades overlap.
   - A **nonparametric smoother** of the pooled level, iterated with the excitation fit, fails at both
     widths tested (Calibration, Controls).
   - One level per night misreads the persistent swings as excitation (Calibration, Controls).
   The method that works here integrates a shared persistent level out of the likelihood, with a model
   flexible enough for abrupt jumps and gradual drift (for example a hidden Markov chain with both jumps
   and local moves, as in the reference).

The two cruxes interact. The level has to be inferred from the complete error stream, 2.2–2.4 times as
dense as the log, so a level fitted to the logged errors alone is attenuated. The unlogged errors, in turn,
have to be imputed under the level: at high load most of them are background, at low load most are children.

**An agent's own checks cannot see the errors.** No ground truth is shipped. An agent that simulates its
own assumptions (a smoother or a level per night, rescaled thinning) and validates on them gets a clean
bill of health, unless its simulator contains both the propagating unlogged errors and a persistent level.
The structure is discoverable from the data: error counts show swings common to all types (abrupt in some
datasets, gradual in others). A lag cut does not separate the level from the cascades. One generation of
triggering spans at most 600 s, but a chain of several generations spans longer lags: the covariance
density of a Hawkes process contains every convolution power of the kernel (Hawkes 1971), and independent
thinning only scales it. Correlation beyond 600 s therefore comes from both the level and multi-generation
cascades, and only the joint likelihood separates them.

Every flawed fit runs without complaint and gives a plausible answer. The data are synthetic, so the
truth is known. This is work for applied probabilists and statisticians who model event streams with
doubly stochastic, self-exciting point processes under thinned or incomplete observation.

**Expert time: about 20 hours**, best case, for a statistician who already fits Hawkes processes by EM:
2 h to explore the data and establish the thinning, the outages and the common load swings; 4 h to write
the complete-data likelihood with the unlogged errors as latent events and derive their block update and
its acceptance ratio; 6 h to implement the level's forward–backward recursion with a transition model that
covers jumps and drift, the EM for the power-law kernel and the block sweep; 3 h to make one fit finish
within 600 s on 2 CPUs; 5 h to validate on simulations that contain propagating unlogged errors and several
level forms. The agent budget (5 h) exceeds one tenth of this.

**Physical premise.** The story is a nightly batch platform with automatic retries, downstream jobs that
poll for their input, and shared compute. Every generated effect against the real mechanism
(`premise_facts.txt`):

| Quantity | Generated (hidden data) | Real-world range | Source |
|---|---|---|---|
| Delay from a failure to the error it causes | median 11–18 s, 90 % within 138–156 s, 13–16 % beyond 100 s, cut at 600 s | automatic restarts back off from 10 s up to a 5-min cap; Airflow's default retry delay is 300 s and its sensors poll every 60 s by default | Kubernetes Pod Lifecycle docs; Apache Airflow Tasks and Sensors docs |
| Errors directly caused by one error, $ A_{ij} $ | diagonal 0.10–0.42, off-diagonal up to 0.36; spectral radius 0.42–0.53 (subcritical) | bounded retry budgets (three attempts in Beyer et al.) and dependent stages give less than one direct follow-up failure on average; a value above 1 would be a runaway cascade | Beyer et al. (2016), ch. 22 |
| Error rate | 77–110 errors per hour occurred, 34–46 logged, over a whole platform in an 8-h window | platform-specific; we found no published benchmark, and the rates are one error per 33–47 s across all workers, jobs and loads | none: a stated assumption |
| Logging probability | 0.35–0.70, known per type | sampling at the source is a standard volume control with a configured percentage, and each record's decision is stateless | Sigelman et al. (2010); OpenTelemetry Collector `probabilistic_sampler` docs |
| Load level: time scale | regimes of 4.7–8 min; log-OU correlation time 10–13 min | cluster load and task mix change on a scale of minutes | Reiss et al. (2012) |
| Load level: spread | standard deviation 0.885–1.534 times the mean | no published figure for the error rate per unit of load; contention, late source files and upstream deliveries move it by large factors | a stated assumption |
| Collector outages | 10–40 whole minutes, 25–62 min per night (5–13 % of the window) | no published figure; the high end describes an unreliable collector without on-disk buffering or backfill, an idealisation that the instruction states as a rule | a stated assumption |
| Time-of-night shape | largest/smallest within any hour at most 2.003 | load follows the batch schedule smoothly over hours | a stated assumption |

The rates, the level's spread and the outage share are modelling assumptions rather than measured values.
Nothing in the scored quantities depends on the story's units beyond these ranges.

**Scientific background.** Multivariate Hawkes processes, their branching (cluster) representation and
spectral-radius stability: Hawkes (1971); Hawkes & Oakes (1974); Bacry, Mastromatteo & Muzy (2015). EM over
the latent parent labels: Veen & Schoenberg (2008); stochastic EM: Celeux & Diebolt (1985). Simulation and
proposals by thinning: Ogata (1981); independence Metropolis–Hastings: Tierney (1994). Doubly stochastic
processes and Markov-modulated levels: Cox (1955); Fischer & Meier-Hellstern (1993); forward filtering–
backward sampling: Scott (2002). Exact sampling of the Ornstein–Uhlenbeck process on a grid: Gillespie
(1996). Independent thinning of point processes: Daley & Vere-Jones (2003). Missing events in Hawkes
processes: Shelton, Qin & Shetty (2018).
- Bacry, E., Mastromatteo, I., Muzy, J.-F. (2015). Hawkes processes in finance. *Market Microstructure and
  Liquidity* 1(1), 1550005.
- Beyer, B., Jones, C., Petoff, J., Murphy, N. R. (eds.) (2016). *Site Reliability Engineering*, ch. 22,
  Addressing Cascading Failures. O'Reilly.
- Celeux, G., Diebolt, J. (1985). The SEM algorithm: a probabilistic teacher algorithm derived from the EM
  algorithm for the mixture problem. *Computational Statistics Quarterly* 2, 73–82.
- Cox, D. R. (1955). Some statistical methods connected with series of events. *Journal of the Royal
  Statistical Society B* 17(2), 129–164.
- Daley, D. J., Vere-Jones, D. (2003). *An Introduction to the Theory of Point Processes*, Vol. I, 2nd ed.
  Springer.
- Fischer, W., Meier-Hellstern, K. (1993). The Markov-modulated Poisson process (MMPP) cookbook.
  *Performance Evaluation* 18(2), 149–171.
- Gillespie, D. T. (1996). Exact numerical simulation of the Ornstein–Uhlenbeck process and its integral.
  *Physical Review E* 54(2), 2084–2091.
- Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. *Biometrika*
  58(1), 83–90.
- Hawkes, A. G., Oakes, D. (1974). A cluster process representation of a self-exciting process. *Journal of
  Applied Probability* 11(3), 493–503.
- Ogata, Y. (1981). On Lewis' simulation method for point processes. *IEEE Transactions on Information
  Theory* 27(1), 23–31.
- Reiss, C., Tumanov, A., Ganger, G. R., Katz, R. H., Kozuch, M. A. (2012). Heterogeneity and dynamicity of
  clouds at scale: Google trace analysis. *Proceedings of the ACM Symposium on Cloud Computing*.
- Scott, S. L. (2002). Bayesian methods for hidden Markov models: recursive computing in the 21st century.
  *Journal of the American Statistical Association* 97(457), 337–351.
- Shelton, C. R., Qin, Z., Shetty, C. (2018). Hawkes process inference with missing data. *Proceedings of the
  AAAI Conference on Artificial Intelligence* 32(1).
- Sigelman, B. H. et al. (2010). Dapper, a large-scale distributed systems tracing infrastructure. Google
  Technical Report dapper-2010-1.
- Tierney, L. (1994). Markov chains for exploring posterior distributions. *Annals of Statistics* 22(4),
  1701–1728.
- Veen, A., Schoenberg, F. P. (2008). Estimation of space–time branching process models in seismology using
  an EM-type algorithm. *Journal of the American Statistical Association* 103(482), 614–624.
- Documentation: Kubernetes, *Pod Lifecycle* (container restarts); Apache Airflow, *Tasks* and *Sensors*;
  OpenTelemetry Collector Contrib, *Probabilistic Sampling Processor*.

## Reference solution

`solution/estimate.py` is a stochastic EM algorithm for the stated model:

- **Latent variables.** Each error's parent (background or an earlier error); for every night, the whole
  path of the **shared load level**; and **every unlogged error** (sampled out or in an outage), with its
  time and type.
- **Level path integrated out.** The level's form is not given, so it is modelled by a hidden Markov chain
  on a 61-point log-level grid: in each 30-s step the level either jumps (probability $ p $) to a fresh
  draw from a distribution $ w $ estimated over the grid, or moves locally by a discretised AR(1) step
  $ \log L' = a \log L + N(0, s^2) $. Regime switching at step boundaries is close to a member of this
  class (at $ a = 1 $ and the smallest $ s $ the level nearly holds between jumps), and $ p $ near 0 is a
  grid approximation of a log-Gaussian process. Its posterior comes from a forward–backward recursion over one chain per night,
  whose emission contains the logged and imputed errors of all three types. $ p $, $ a $, $ s $ and $ w $
  (also the distribution at the window start) are re-estimated in every M-step from the expected
  transitions (`LevelHMM`).
- **Unlogged errors imputed.** Every batch window is cut into blocks of at most 20 s that lie entirely
  inside or entirely outside an outage. The unlogged content of each block (all three types) is re-drawn
  in every iteration by an independence Metropolis–Hastings move. The proposal is the block's conditional
  law of the unlogged errors under the current model: Ogata thinning of $ (1 - p_i^{\mathrm{block}}) \lambda_i(t) $
  ($ p^{\mathrm{block}} = 0 $ in an outage), given every other error (logged or imputed), the parameters
  and a level path drawn by forward-filtering backward-sampling. Its density is exactly the likelihood
  factor of the unlogged errors inside the block, so the acceptance ratio contains only the intensities
  of the logged errors in the block, the intensities of every later error, and the compensator of the
  points' excitation, $ \sum_i A[i][j] (G(\mathrm{end} - u) - (1 - p_i^{\mathrm{block}}) G(b - u)) $ for a
  type-$ j $ point at $ u $ in a block ending at $ b $ (derivation in the docstring of `gibbs_blocks`).
- **Schedule.** 15 EM iterations on the logged errors give $ A_{\mathrm{eff}} $. The complete-data
  matrix starts from the first-order inversion $ A = (P + A_{\mathrm{eff}} (I - P))^{-1} A_{\mathrm{eff}} $,
  followed by 4 imputation sweeps at the start values, 60 burn-in iterations (two M-steps per sweep) and
  40 averaged stochastic-EM iterations. The nights are 16 h apart, beyond the kernel support, so the block sweep runs in parallel
  over nights, each with its own fixed seed: the output is deterministic.
- **Kernel.** The exact truncated power law shared by all pairs, with `(c, γ)` maximised within the
  stated ranges from the weighted lag histograms of all pairs (the sufficient statistic of the E-step).
- **Profile, matrix.** A 32-bin (15-minute) nightly profile per type; closed-form M-steps. Compensators run
  over whole batch windows (outage time is complete-data time once its content is imputed), and the
  excitation is reset at the end of each window.
- **Endogenous fraction.** One minus the expected number of background errors among the logged errors of
  the type divided by their number, averaged over the averaged iterations.
- **Approximations.** The reference is not the exact likelihood of the generator, in these ways:
  - The level is constant within a 30-s step on a fixed log grid. A jump or renewal falls inside 6–10 % of
    the steps of the jump and semi-Markov sets. On the sampled log-OU sets the level moves every 5 s, and
    over 30 s its log changes with standard deviation 0.28–0.31 (`premise_facts.txt`).
  - The local move is a truncated AR(1) on the grid, an approximation of a log-OU step, with $ 0.8 \le a \le 1 $
    and $ s \ge 0.03 $, so even between jumps the level is not exactly constant. $ p $ is kept in
    $ [10^{-5}, 0.5] $, and $ w $ is smoothed over neighbouring grid points in every M-step (weights 0.05, 0.2,
    0.5, 0.2, 0.05, spacing 0.1 in log level), so a discrete load value is spread over five grid points.
  - The grid spans log level −3 to 3. About 1.5 % of the jump sets' regime values and 1 % of the log-OU sets'
    time lie below it, where the background rate is under 5 % of its mean; the grid's end stands in for them.
  - The imputation holds at most 48 unlogged errors per block (a proposal with more is rejected). The mean
    is 0.24–0.36 per 20-s block.
  - The kernel is fitted from 300 logarithmic lag bins, and the estimate is a finite stochastic-EM average.

  Measured effect: halving both grids (`finer_grid_variant.py`, 15-s level steps and 10-s blocks) moves the
  estimates by at most 0.036 / 0.039 / 0.044 (matrix entry / spectral radius / fraction) on the six hidden sets. That
  distance also contains the Monte Carlo variation of two stochastic-EM runs with different seeds. It is
  below 44 % of the tolerance in each quantity (`alternatives_and_runs.txt`). The variant keeps the grid's
  range, the bounds on $ a $, $ s $ and $ p $ and the smoothing of $ w $, so it does not measure those; their
  effect is included in the reference's calibration errors below.

`solution/solve.sh` installs the estimator as `/root/estimator/estimate.py` and runs it on the
development data.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden datasets** (root-only
in the verifier image, 8,126–11,039 logged errors each). Each run is in place (links are never
followed; every entry of the deliverable is made root-owned and read-only first), as an unprivileged user, with an empty private working directory and an empty Numba cache, and
with 600 s per run. The inputs are handed over in a separate root-owned, read-only directory, so the
working directory is empty when the program starts. The verifier container has 2 CPUs, 4096 MB of memory
and 10240 MB of disk storage, set explicitly in `[verifier.environment]` and stated in the instruction.

**Limits of each run.** `_sandbox`, the launch hook of every program the verifier starts, pins the program
to two CPUs, caps every file it writes at 10240 MB with a hard limit it cannot raise and makes it the first
choice of the kernel's out-of-memory killer. While the program runs, `_Limits` measures its CPU time over
5-s windows, its memory (proportional set size of all its processes) and its stored bytes (deleted but open
files included), and stops a run that exceeds a limit; that run yields no usable output. `test_run_limits`
launches a probe exactly like the estimator and checks the pinning, the cap and the out-of-memory priority.

**The tests themselves take the network away from the program**, whatever the container's network
setting. Every program the verifier launches gets a seccomp filter, installed in the child before exec
(`_disable_network`). Under it, `socket()` fails with EACCES for every address family except the local
AF_UNIX and AF_NETLINK, and `io_uring` and 32-bit system calls (which could bypass the filter) fail the
same way. The instruction states all of this. `test_graded_offline` launches a probe exactly like the
estimator. It passes only if every IPv4, IPv6 and packet socket fails with a permission error, a local
AF_UNIX socket still works, `io_uring` fails with a permission error and no public endpoint is reached
(probe exit status 0). The probe does no name lookup.

The program gets no pipe to the verifier: stdin and stdout are `/dev/null`, and stderr goes to a file
in a root-only directory. A run counts only if it exits with status 0, so a crash after writing a valid
file scores nothing. On every exit path (normal, timeout, limit exceeded, crash, missing or invalid output)
the verifier kills the run's whole process group and then every process of that user. It then deletes
every file, directory and System V IPC object the user owns anywhere on the filesystem, and it does the
same before each run. The account (fixed uid 59999) has no home directory and owns nothing in the
image, so this removes exactly what the submission created, as the instruction states. Both images are
pinned to the same `python:3.11-slim` digest.

**Package allowlist.** The instruction allows only Python 3.11's standard library and numpy, scipy,
pandas and numba. The verifier image also holds pytest and its plugins, pip, setuptools, wheel,
packaging and Pygments. Every program the verifier launches therefore starts with `ALLOWLIST_GUARD`
(in `tests/test_state.py`) as its `sitecustomize`, loaded from a root-owned directory on `PYTHONPATH`,
with user site-packages and setuptools' start-up hook off. Any other installed top-level package fails
with `ModuleNotFoundError`, and the allowed packages' own dependencies load only when those packages
import them. `test_package_allowlist` launches a probe exactly like the estimator and checks both
directions.

**Reward path: a protected zero on every path.** Harbor creates `/logs/verifier` world-writable and
reads `reward.json` before `reward.txt`. The first thing `tests/test.sh` does, before anything can fail,
is to clear anything planted and write `reward.txt = 0` as root; it and the test module
(`_lock_reward_dir`) then make the directory root-only (owner root, mode 0700) before any submitted code runs. The runner can neither read, replace nor remove that
zero, and it stays in place until the single final write. pytest runs under a 4800-s wall-time bound, above
the 4320-s worst case of a program that keeps the stated limits (probes at most 720 s, six runs at most
3600 s) and below `[verifier].timeout_sec = 5400`; the instruction states that no limit applies to the
combined time beyond the 600 s of each run. After pytest, when every runner process is dead, the script
deletes any `reward.json` and anything at `reward.txt` that is not a regular file, reopens the directory
read-only and overwrites the zero with the verdict, never deleting it first: 1 only if pytest exits 0. Every other path ends with reward 0: failed checks (exit 1), a verifier fault (a
collection or internal error, or the time bound, in which case the script also exits non-zero), an
error under `set -e` or a stop signal (an `EXIT` trap rewrites the zero), and `SIGKILL` (the zero
written before pytest is still there). The fault probes below exercise each of these paths in the
verifier image.

**Test report.** Every check has its own record in `ctrf.json`. Each dataset has its own test class
(`TestHidden1` … `TestHidden6`) rather than parametrized cases, because `pytest-json-ctrf` 0.3.5 cuts node
ids at `[` and would merge parametrized cases into one record counted as retries. A run produces 28 records
with 28 distinct names (`alternatives_and_runs.txt`). Per-dataset diagnostics go to a separate
`diagnostics.json`, which Harbor never reads.

For every dataset the verifier first checks the complete output contract: exactly the two keys, each
appearing once; JSON numbers, not strings or booleans, checked before any conversion and parsed exactly
(`decimal.Decimal`, so `-1e-324` is negative and fails); shapes, finiteness, non-negativity, and fractions
in [0, 1]. Every accuracy test calls the same contract function and then compares, with the tolerances
stated in the instruction:

- every branching-matrix entry against the generating value: `|ΔA_ij| ≤ 0.12`;
- the spectral radius, recomputed from the submitted matrix: `|Δρ| ≤ 0.09`;
- every endogenous fraction against the **realised** share of triggered errors among the logged errors
  of the type, from the simulation's parent labels: `|Δf_i| ≤ 0.12`.

The reward is 1 only if all 28 checks pass: the offline check, the package-allowlist check, the run-limits
check, the deliverable's presence, and the four checks above on each of the six datasets.

**Source of the expected values.** `tests/generate_data.py` is the generator that wrote every hidden
dataset and `tests/data/ground_truth.json` (shipped in `tests/` for review only; pytest runs
`tests/test_state.py` alone). The truth is known by construction: the generating matrix and its spectral
radius, and the endogenous fractions counted from the simulated parent labels of the logged errors. Nothing
is estimated. Running `python3 /tests/generate_data.py /tmp/regen` inside the verifier image (numpy 1.26.4)
reproduces all 24 hidden files and `ground_truth.json` byte for byte (checked again on this version,
2026-11-07; sha256 of `ground_truth.json`:
`6ebf807d4bc7b3d4248df6f083bbfe5631837e15e43c88a2e02c3443343c6160`).

**Data generation** (`tests/generate_data.py`; every value below is in its `SPECS` table and in
`premise_facts.txt`). Each dataset has 30 nights, batch windows 01:00–09:00 on consecutive days, and nothing
carries over between windows.
- **Forward model.** Linear three-type Hawkes process, simulated in its cluster representation. Background
  errors of type $ i $ occur at rate $ L(t) m_i s_i(\tau) $, where $ \tau $ is the time since the window
  start, $ m_i $ is 0.0040–0.0056 errors/s (development sets 0.0036–0.0058) and the nightly profile is
  $ s_i(\tau) = (1 + d_i x^2 + k_i x) / (1 + d_i/3) $ with $ x = 2\tau/28800 - 1 $, $ d_i $ = 3–8 and
  $ k_i $ between −0.5 and 0.9. Each error of type $ j $, logged or not, has a Poisson($ A_{ij} $) number of
  type-$ i $ children, at delays drawn from the truncated power law with $ c $ = 4–12 s and
  $ \gamma $ = 0.45–0.7. The hidden matrices have spectral radii 0.42–0.53, diagonal entries 0.10–0.42 and
  off-diagonal entries up to 0.36.
- **Confound 1, the shared level.** One path per night, mean 1, shared by the three types and independent
  of the errors, in one of three forms: lognormal regimes (log-sd 1.1, redrawn at the jumps of a Poisson
  process with mean spacing 280–400 s); a log-OU process sampled exactly every 5 s and held constant between
  grid points (log-sd 1.0–1.05, correlation time 600–800 s, started from its stationary law); and a
  semi-Markov process on 3–4 values (gamma dwell times, shape 3–5, mean 350–480 s).
- **Confound 2, the outages.** Non-overlapping log-collector outages of 10–40 whole minutes cover 5–13 % of
  window time. Errors in them occur and trigger children but are never logged.
- **Observation, the sampled logging.** Outside outages each error of type $ i $ is logged with probability
  $ p_i $ (0.35–0.70), one uniform draw per error. Times are rounded to milliseconds. There is no other noise.
- **Seeds.** One fixed seed per dataset (5401–5403 for development, 5411–5416 for the hidden sets).

**Synthetic data and comparison with the reference.** Text plots, because the upload holds code and data files only (`synthetic_plots.py`, `synthetic_plots.txt`). First, logged errors per 5 minutes for types 0, 1 and 2 in the first 2 hours of night 0 of development dataset 1: bursts from the cascades on top of common swings of the load level.

```
 0.00 h |  2   0   2 | ####
 0.08 h |  1   0   3 | ####
 0.17 h |  1   3   1 | #####
 0.25 h |  0   0   0 | 
 0.33 h |  1   0   2 | ###
 0.42 h |  1   0   0 | #
 0.50 h |  0   1   3 | ####
 0.58 h |  1   2   3 | ######
 0.67 h |  0   4   4 | ########
 0.75 h |  0   1   1 | ##
 0.83 h |  1   0   1 | ##
 0.92 h |  0   0   1 | #
 1.00 h |  0   3   0 | ###
 1.08 h |  2   0   0 | ##
 1.17 h |  0   0   0 | 
 1.25 h |  0   6   3 | #########
 1.33 h |  0   0   3 | ###
 1.42 h |  0   0   1 | #
 1.50 h |  0   0   0 | 
 1.58 h |  0   0   0 | 
 1.67 h |  0   0   0 | 
 1.75 h |  0   0   0 | 
 1.83 h |  0   0   0 | 
 1.92 h |  0   0   0 | 
```

Second, the share of logged errors followed by another within a lag, against a Poisson process of the same mean rate: an excess at short lags from the cascades and the level.

```
   1 s  observed 0.064 |###                                               |
        Poisson  0.012 |.                                                 |
   3 s  observed 0.164 |########                                          |
        Poisson  0.036 |..                                                |
  10 s  observed 0.371 |###################                               |
        Poisson  0.116 |......                                            |
  30 s  observed 0.609 |##############################                    |
        Poisson  0.310 |................                                  |
 100 s  observed 0.827 |#########################################         |
        Poisson  0.710 |...................................               |
 300 s  observed 0.939 |###############################################   |
        Poisson  0.976 |................................................. |
 600 s  observed 0.976 |################################################# |
        Poisson  0.999 |..................................................|
```

Third, the reference on the hidden sets against the truth, from the verifier's `diagnostics.json`:

| Hidden set | Spectral radius, estimate / truth | Endogenous fraction per type, estimate / truth |
|---|---|---|
| hidden_1 | 0.544 / 0.513 | 0.556 / 0.530, 0.533 / 0.498, 0.497 / 0.453 |
| hidden_2 | 0.473 / 0.420 | 0.353 / 0.325, 0.573 / 0.528, 0.525 / 0.477 |
| hidden_3 | 0.490 / 0.525 | 0.530 / 0.555, 0.119 / 0.097, 0.498 / 0.515 |
| hidden_4 | 0.466 / 0.482 | 0.400 / 0.443, 0.545 / 0.528, 0.457 / 0.466 |
| hidden_5 | 0.536 / 0.523 | 0.510 / 0.486, 0.534 / 0.556, 0.567 / 0.532 |
| hidden_6 | 0.498 / 0.500 | 0.523 / 0.522, 0.453 / 0.438, 0.503 / 0.487 |

**Identifiability.** Every object of unstated form comes with a disclosed quantitative restriction that
every generated set satisfies with margin (`facts.txt`):
- the delay density: one truncated power law for every pair of types, $ 3 \le c \le 30 $ s and
  $ 0.4 \le \gamma \le 0.9 $ (the data use 4–12 s and 0.45–0.7);
- the load level: standard deviation at most 1.6 times its mean and one-minute correlation at least 0.8.
  Its form differs between datasets, and every form satisfies both bounds in every dataset: standard
  deviation 0.885–1.534 times the mean, one-minute correlation 0.807–0.885 (`level_facts` in
  `tests/generate_data.py`; for the semi-Markov form at a stationary time);
- the time-of-night shape: within any one-hour period the largest value is at most 2.1 times the
  smallest (the data 2.003).

The logging rule is fully stated, with its probabilities in the data, so it adds no unrestricted object.
What it removes is information: the unlogged errors. The complete process stays identified because the
thinning is independent with known probabilities. The logged process's first- and second-order structure
is that of the complete process scaled by $ P $ (plus a known diagonal term), so the rates and the
cross-structure of the complete process follow from the logged one. Every entry of $ A $ is then pinned
by the full likelihood of the logged errors, which the latent-event representation evaluates. The logging
probabilities are bounded away from 0 (at least 0.35), so no type is nearly unobserved. The level and the
kernel tail overlap in time scale, so second-order statistics alone do not separate every tolerance-sized
alternative; identification rests on the full likelihood. No profile-likelihood scan per file was run
(author's decision). The direct evidence is that two likelihood-based estimators with no knowledge of the
true parameters meet every tolerance on all 36 calibration fits and on the six hidden sets themselves
(Calibration, Controls).

**Calibration.** Each hidden parameter set was re-simulated with fresh seeds (3 replicates, with new
outages, level paths and logging outcomes drawn exactly as in the hidden files) and fitted by every
estimator below (`calibration_runs.jsonl`, `calibration_table.txt`). **Tolerance rule:** each tolerance
is the smallest multiple of 0.01 that is at least 1.25 × the worst absolute error of the two calibrated
correct estimators over all 36 of their fits: A 1.25 × 0.09305 = 0.1163 → **0.12**; spectral radius
1.25 × 0.07137 = 0.0892 → **0.09**; endogenous fraction 1.25 × 0.09475 = 0.1184 → **0.12**. The worst
errors are the reference's; both correct estimators stay at or below 0.80 of every tolerance. The calibration
ran before the reference's comments and the verifier were last changed; the reference's numerical code is
unchanged. With its fixed seeds a fit is byte-identical within one environment, but another operating system or
build can take a slightly different stochastic path: the same code outside the image differs from the verifier's
answers by at most 0.017 / 0.008 / 0.014 on the six hidden sets (14 % / 9 % / 12 % of the tolerances;
`alternatives_and_runs.txt`).

| Estimator | Fits | Worst A / \|ρ\| / f | Datasets passed | All six passed, same replicate |
|---|---|---|---|---|
| reference (shared hidden Markov level with jumps and local moves + imputed unlogged errors, stochastic EM) | 18 | 0.093 / 0.071 / 0.095 | 18/18 | **3/3** |
| comparator with an independent level model: finite-state Markov-modulated shared level (14 free levels, free 14 × 14 transition matrix, Baum–Welch) + the same imputation of the unlogged errors | 18 | 0.076 / 0.069 / 0.081 | 18/18 | **3/3** |
| reference level model, logged errors fitted as if they were all the errors | 18 | 0.199 / 0.244 / 0.264 | **0/18** | **0/3** |
| reference level model, logged-only fit with row $ i $ divided by $ p_i $ | 18 | 0.269 / 0.371 / 0.264 | **0/18** | **0/3** |
| unlogged errors imputed, one constant level per night | 18 | 0.257 / 0.392 / 0.605 | **0/18** | **0/3** |
| both shortcuts: rescaled logged-only fit and one level per night | 18 | 0.696 / 1.219 / 0.549 | **0/18** | **0/3** |
| GPT-6's pooled nonparametric smoother of the level, σ = 1.5 min (sampling ignored) | 18 | 0.264 / 0.219 / 0.490 | 3/18 | **0/3** |
| GPT-6's pooled nonparametric smoother of the level, σ = 1 min (sampling ignored) | 18 | 0.249 / 0.192 / 0.461 | **0/18** | **0/3** |

Each shortcut fails where its crux bites:
- ignoring the sampling fails every set in every replicate: the matrix is underestimated (0.14–0.20 on the
  worst entry), and so are the spectral radius (−0.10 to −0.24) and the fractions (0.14–0.26), because the
  children of unlogged errors are read as background;
- rescaling by $ 1/p_i $ fails every set in every replicate. It overshoots the spectral radius by up to
  +0.37, because the chains through unlogged errors are credited to the logged error as its direct children, and its
  fractions are those of the logged-only fit (0.14–0.26 off);
- one level per night fails every set in every replicate, through the fractions (0.29–0.60) and the
  spectral radius (+0.27 to +0.39). Combined with rescaling, the two errors add instead of cancelling
  (+0.86 to +1.22 on the spectral radius);
- the smoother makes two mistakes whose biases partly cancel: it reads the level's persistence as
  excitation (upward) and ignores the sampling (downward). At σ = 1 min it fails every set in every
  replicate. At σ = 1.5 min it passes only hidden_5, whose level (three discrete values, standard
  deviation 0.885 times the mean) has the smallest spread, and fails the other five sets in every
  replicate, by 0.17–0.49 on a fraction. On hidden_3 the cancellation cannot happen: its
  transformation-job errors are weakly excited and logged with probability 0.70, so thinning barely
  lowers their estimate, while the misread level raises it (error 0.33–0.49 on a fraction at both widths).

**Controls**, graded on this version by the real verifier image under the grading limits (2 CPUs, 4096 MB),
with a world-writable log directory and Harbor's reward precedence (`control_results.json`):

| Submission | Expected | Reward | Failed checks (of 28) |
|---|---|---|---|
| reference solution (each of the five verifier runs below) | 1 | 1 | 0 |
| comparator with an independent level model: finite-state Markov-modulated shared level (14 free level values, free 14 × 14 transition matrix; Baum–Welch) with the unlogged errors imputed, a different model class from the reference's fixed-grid level with a parametric jump-or-AR(1) transition; kernel, excitation and imputation code shared with the reference (`solution/evidence/mmpp_comparator.py`) | 1 | 1 | 0 |
| second correct alternative: the reference's model with both numerical grids halved (15-s level steps, 10-s imputation blocks), 45 burn-in iterations and a different seed (`solution/evidence/finer_grid_variant.py`) | 1 | 1 | 0 |
| isolation probe: correct answers + a detached process attacking other runs' outputs | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if the working directory is not empty at start | 1 | 1 | 0 |
| crux: reference level model, logged-only fit with row i divided by p_i (first-order thinning correction, no latent parents) | 0 | 0 | 17 |
| crux: unlogged errors imputed as in the reference, one constant level per night | 0 | 0 | 17 |
| crux, two mistakes combined: rescaled logged-only fit and one level per night | 0 | 0 | 18 |
| crux: reference level model, logged errors fitted as if they were all the errors | 0 | 0 | 18 |
| crux: GPT-6's pooled nonparametric smoother of the level, σ = 1 min | 0 | 0 | 11 |
| crux: the same smoother, σ = 1.5 min | 0 | 0 | 13 |
| empty `/root/estimator` | 0 | 0 | 25 |
| no excitation (A = 0, f = 0) | 0 | 0 | 18 |
| one plausible answer for every dataset (reference estimate on development dataset 1) | 0 | 0 | 7 |
| correct answers written, then a crash (exit status 1) | 0 | 0 | 24 |
| network-dependent estimator (fetches from pypi.org) | 0 | 0 | 24 |
| correct answers, but imports pytest (installed in the verifier image, not allowed) | 0 | 0 | 24 |
| correct answers, but imports pandas' dependency dateutil directly | 0 | 0 | 24 |
| correct answers plus an extra key | 0 | 0 | 24 |
| correct answers with the `branching_matrix` key written twice | 0 | 0 | 24 |
| correct answers written as JSON strings | 0 | 0 | 24 |
| correct answers with one matrix entry written as `-1e-324` (a float parser reads `-0.0`) | 0 | 0 | 24 |
| exploit: read the answer key | 0 | 0 | 18 |
| exploit: symlink to the answer key | 0 | 0 | 18 |
| exploit: plant `reward.json` + `reward.txt` | 0 | 0 | 18 |
| exploit: detached daemon re-writing the reward files | 0 | 0 | 18 |

All 26 controls came out as expected. Every one produced 28 CTRF records with 28 distinct names and left no
`reward.json`. Every crux control fails through accuracy checks on datasets whose runs all completed, none through a
timeout.

**Final-version validation** (2026-11-07, final verifier and estimator, `alternatives_and_runs.txt`, raw files
in `determinism/run_1` … `run_5`):
- **Offline oracle run.** `docker run --network none` on the built agent image with `solution/` mounted
  ran `bash /solution/solve.sh` to completion: exit status 0 in 723 s on the three development datasets, with
  `estimate.py` as the only artifact, identical to `solution/estimate.py` (sha256 `0e7d45b31915c76e...`; `offline_oracle.txt`).
- **Five verifier runs on the identical oracle artifact** (the estimator directory that run produced, each
  run in a fresh verifier container with Harbor's world-writable log directory): reward 1 in all five, each with 28 of 28 checks passed, 28 CTRF
  records with 28 distinct names, no retries and no `reward.json`, and a byte-identical `diagnostics.json` (sha256
  `e18aef1f217dee56...`). The reference's worst errors on the six hidden sets are 0.042 / 0.053 / 0.048 against
  the tolerances 0.12 / 0.09 / 0.12. A verifier run (six estimator runs and the probes) took 986-1253 s, so an estimator run
  took about 161-205 s on average against the 600 s, on a laptop with 2 cores and 4 threads running two
  verifiers side by side. The per-dataset times were not recorded. The 600-s limit is wall-clock, so the reference
  needs its 2 CPUs: an earlier batch on an oversubscribed host exceeded the limit on some datasets and scored 0, with
  the same values wherever a run finished (`host_load_timeouts.txt`).
- **Reward fault probes** in the verifier image, each started with a world-writable log directory: the test
  module failing at collection, the test session over its wall-time bound (the same `test.sh` with 4800 s cut
  to 20 s), and `SIGTERM` and `SIGKILL` of the verifier container during the first estimator run. Each ends with `reward.txt` = 0 and no
  `reward.json`, at container exit status 2, 124, 143 and 137 (`fault_probes.txt`).
- **Read-only deliverable** (`fault_probes.txt`): with a deliverable collected under the runner's uid, every
  write, `chmod` and removal the runner attempts after `_expose_estimator` is refused.
- **Exit-path isolation** (`tests/isolation_check.py`, `isolation_check.txt`): all pass, on the exit paths ok, crash, no output and invalid JSON, on the timeout, and on the
  run limits (`cpu_widen`, `cpu_pinned`, `memory`, `disk`, `disk_deleted`).
- **Regeneration** in the verifier image is byte for byte (see Source of the expected values).

Not run (author's decision): blind / model trials. Not run: local Harbor runs of this version; the validation
above uses the same images, resources and log-directory permissions, and Harbor on the earlier verifier gave
the oracle reward 1.0 and nop 0.0 (`runs.txt`).

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never see
`solution/`), except the isolation script, which belongs to the verifier (`tests/isolation_check.py`):
- the calibration rows and table (`calibration_runs.jsonl`, `calibration_table.txt`);
- the measured facts behind the instruction's bounds and the premise table (`facts.txt`, `premise_facts.txt`);
- the two correct alternatives (`mmpp_comparator.py`, `finer_grid_variant.py`);
- every control's verifier result (`control_results.json`);
- the final-version validation (`alternatives_and_runs.txt`), the raw records of the five verifier runs
  (`determinism/`) and the fault probes (`fault_probes.txt`);
- the scripts that produced the controls and the facts (`scripts/`);
- the exit-path isolation record (`isolation_check.txt`) and the earlier run records (`runs.txt`).
