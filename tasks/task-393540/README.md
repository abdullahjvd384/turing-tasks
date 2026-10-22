# batch-pipeline-sampled-error-cascades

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
   keeps each error with a fixed per-type probability (head sampling; 0.35–0.70 in the hidden data,
   given in `sampling.csv`), and the log collector has outages in which nothing is kept. The rule is
   stated exactly: it is **independent thinning**, a textbook correction for a Poisson process (divide
   the rate by the probability). Here the dropped errors are real pipeline events that **trigger later
   errors of every type**. In the hidden data, 1.21–1.39 errors go unlogged for every logged error, and
   22–27 % of the logged errors have an unlogged parent.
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
   (hidden_2, hidden_3); a continuous log-Ornstein–Uhlenbeck diffusion with no jumps (log-sd 1.0–1.05,
   correlation time 10–13 min; hidden_1, hidden_6); and a semi-Markov process on three or four discrete
   values with gamma-distributed dwell times (mean 5.8 and 8 min; hidden_4, hidden_5). The development
   data contain one dataset of each form. Cascades follow their cause by seconds to several minutes, so
   the time scales of level and cascades overlap.
   - A **nonparametric smoother** of the pooled level has no good window, whatever its width. This is the
     program a frontier model wrote for a sibling task, iterated with the excitation fit (Calibration,
     Controls).
   - One level per night misreads the persistent jumps as excitation (Calibration, Controls); block levels
     and per-type levels fail the same way on the sibling tasks `hawkes-shared-activity-branching` and
     `contact-centre-repeat-demand`.
   Only a shared persistent level, integrated out of the likelihood with a model that covers every form in
   the data (abrupt jumps and gradual drift), separates load swings from cascades (for example a hidden
   Markov chain with both jumps and local moves, as in the reference).

The two cruxes interact. The level has to be inferred from the complete error stream, about twice as dense
as the log, so a level fitted to the logged errors alone is attenuated. The unlogged errors, in turn, have
to be imputed under the level: at high load most of them are background, at low load most are children.

**An agent's own checks cannot see the errors.** No ground truth is shipped. An agent that simulates its
own assumptions (a smoother or a level per night, rescaled thinning) and validates on them gets a clean
bill of health, unless its simulator contains both the propagating unlogged errors and a persistent level.
The structure is discoverable from the data: error counts show abrupt shifts common to all types, and
correlation at lags beyond the 600-s kernel support can only come from the level.

Every flawed fit runs without complaint and gives a plausible answer. The data are synthetic, so the
truth is known. This is work for applied probabilists and statisticians who model event streams with
doubly stochastic, self-exciting point processes under thinned or incomplete observation.

## Reference solution

`solution/estimate.py` is a stochastic EM algorithm for the stated model:

- **Latent variables.** Each error's parent (background or an earlier error); for every night, the whole
  path of the **shared load level**; and **every unlogged error** (sampled out or in an outage), with its
  time and type.
- **Level path integrated out.** The level's form is not given, so it is modelled by a hidden Markov chain
  on a 61-point log-level grid that contains the usual forms of a persistent random level: in each 30-s
  step the level either jumps (probability $ p $) to a fresh draw from a **free** distribution $ w $ over
  the grid, or moves locally by a discretised AR(1) step $ \log L' = a \log L + N(0, s^2) $. Pure regime
  switching (any jump distribution, a few discrete values included), a continuous log-Gaussian diffusion
  ($ p = 0 $) and mixtures are all members. Its posterior comes from a forward–backward recursion over one
  chain per night, whose emission contains the logged and imputed errors of all three types. $ p $, $ a $,
  $ s $ and $ w $ (also the distribution at the window start) are re-estimated in every M-step from the
  expected transitions (`LevelHMM`).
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
  followed by 4 imputation sweeps at the start values, 60 burn-in and 40 averaged stochastic-EM
  iterations. The nights are 16 h apart, beyond the kernel support, so the block sweep runs in parallel
  over nights, each with its own fixed seed: the output is deterministic.
- **Kernel.** The exact truncated power law shared by all pairs, with `(c, γ)` maximised within the
  stated ranges from the weighted lag histograms of all pairs (the sufficient statistic of the E-step).
- **Profile, matrix.** A 32-bin (15-minute) nightly profile per type; closed-form M-steps. Compensators run
  over whole batch windows (outage time is complete-data time once its content is imputed), and the
  excitation is reset at the end of each window.
- **Endogenous fraction.** One minus the expected number of background errors among the logged errors of
  the type divided by their number, averaged over the averaged iterations.

`solution/solve.sh` installs the estimator as `/root/estimator/estimate.py` and runs it on the
development data.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden datasets** (root-only
in the verifier image, 8,126–11,039 logged errors each). Each run is in place (links are never
followed), as an unprivileged user, with an empty private working directory and an empty Numba cache, and
with 600 s per run. The inputs are handed over in a separate root-owned, read-only directory, so the
working directory is empty when the program starts. The verifier container has 2 CPUs, 4096 MB of memory
and 10240 MB of disk storage, set explicitly in `[verifier.environment]` and stated in the instruction.

**The tests themselves take the network away from the program**, whatever the container's network
setting. Every program the verifier launches gets a seccomp filter, installed in the child before exec
(`_disable_network`). Under it, `socket()` fails with EACCES for every address family except the local
AF_UNIX and AF_NETLINK, and `io_uring` and 32-bit system calls (which could bypass the filter) fail the
same way. Nothing else is restricted, and the instruction states all of this. `test_graded_offline`
launches a probe exactly like the estimator. It passes only if every IPv4, IPv6 and packet socket fails
with a permission error, a local AF_UNIX socket still works, `io_uring` fails with a permission error
and no public endpoint is reached (probe exit status 0). The probe does no name lookup.

The program gets no pipe to the verifier: stdin and stdout are `/dev/null`, and stderr goes to a file
in a root-only directory. A run counts only if it exits with status 0, so a crash after writing a valid
file scores nothing. On every exit path (normal, timeout, crash, missing or invalid output) the
verifier kills the run's whole process group and then every process of that user. It then deletes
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

**Reward path.** Harbor creates `/logs/verifier` world-writable and reads `reward.json` before
`reward.txt`. Before any submitted code runs, `tests/test.sh` and the test module make the directory
**root-only** (owner root, mode 0700; `_lock_reward_dir` asserts both before the first run), so the runner
can neither list, read, write nor traverse it, and they delete any planted reward files. It stays root-only
for the whole of pytest. After pytest, `test.sh` kills any process of the runner account that is still alive
(none is expected: every run already ends that way), deletes the reward paths again, reopens the directory
for reading only (0755, still owned and writable by root alone) so that Harbor can collect the reward, and
writes the only reward to `reward.txt`: 1 if pytest exits 0, 0 if it exits 1. Any other exit status is a
verifier fault: no reward is written and the script fails loudly.

For every dataset the verifier first checks the complete output contract: exactly the two keys, each
appearing once; JSON numbers, not strings or booleans, checked before any conversion and parsed exactly
(`decimal.Decimal`, so `-1e-324` is negative and fails); shapes, finiteness, non-negativity, and fractions
in [0, 1]. Every accuracy test calls the same contract function and then compares, with the tolerances
stated in the instruction:

- every branching-matrix entry against the generating value: `|ΔA_ij| ≤ 0.12`;
- the spectral radius, recomputed from the submitted matrix: `|Δρ| ≤ 0.09`;
- every endogenous fraction against the **realised** share of triggered errors among the logged errors
  of the type, from the simulation's parent labels: `|Δf_i| ≤ 0.12`.

The reward is 1 only if all 27 checks pass: the offline check, the package-allowlist check, the
deliverable's presence, and the four checks above on each of the six datasets.

**Source of the expected values.** `tests/generate_data.py` is the generator that wrote every hidden
dataset and `tests/data/ground_truth.json` (shipped in `tests/` for review only; pytest runs
`tests/test_state.py` alone). It simulates each dataset from a fixed seed with the cluster (branching)
representation and one shared load path per night, removes the errors that fall in outages, and then
keeps each remaining error of type $ i $ with probability $ p_i $ (one uniform draw per error). The truth
is therefore known by construction: the generating matrix and its spectral radius, and the endogenous
fractions counted from the simulated parent labels of the logged errors. Nothing is estimated. Running
`python3 /tests/generate_data.py /tmp/regen` inside the verifier image (numpy 1.26.4) reproduces all 24
hidden files and `ground_truth.json` byte for byte (checked 2026-10-20; sha256 of `ground_truth.json`:
`6ebf807d4bc7b3d4248df6f083bbfe5631837e15e43c88a2e02c3443343c6160`).

**Identifiability.** Every object of unstated form comes with a disclosed quantitative restriction that
every generated set satisfies with margin (`facts.txt`):
- the delay density: one truncated power law for every pair of types, $ 3 \le c \le 30 $ s and
  $ 0.4 \le \gamma \le 0.9 $ (the data use 4–12 s and 0.45–0.7);
- the load level: standard deviation at most 1.6 times its mean and one-minute correlation at least 0.8.
  Its form differs between datasets (jump regimes, log-OU diffusion, semi-Markov discrete values), and
  every form satisfies both bounds in every dataset: standard deviation 0.885–1.534 times the mean,
  one-minute correlation 0.807–0.885 (`level_facts` in `tests/generate_data.py`; exact for the jump and
  OU forms, a lower bound for the semi-Markov form);
- the time-of-night shape: within any one-hour period the largest value is at most 2.1 times the
  smallest (the data 2.003).

The logging rule is fully stated, with its probabilities in the data, so it adds no unrestricted object.
What it removes is information: the unlogged errors. The complete process stays identified because the
thinning is independent with known probabilities. The logged process's first- and second-order structure
is that of the complete process scaled by $ P $ (plus a known diagonal term), so the rates and the
cross-structure of the complete process follow from the logged one. Every entry of $ A $ is then pinned
by the full likelihood of the logged errors, which the latent-event representation evaluates exactly. The
logging probabilities are bounded away from 0 (at least 0.35), so no type is nearly unobserved. As on the
sibling tasks, the level and the kernel tail overlap in time scale, so second-order statistics alone do
not separate every tolerance-sized alternative; identification rests on the full likelihood. The direct
evidence is that two full-likelihood estimators with no knowledge of the true parameters meet every
tolerance on all 36 calibration fits and on the six hidden sets themselves (Calibration, Controls). They
are the reference and a structurally independent comparator with a different model class for the level.

**Calibration.** Each hidden parameter set was re-simulated with fresh seeds (3 replicates, with new
outages, level paths and logging outcomes drawn exactly as in the hidden files) and fitted by every
estimator below (`calibration_runs.jsonl`, `calibration_table.txt`). **Tolerance rule:** each tolerance
is the smallest multiple of 0.01 that is at least 1.25 × the worst absolute error of the two correct
estimators over all 36 of their fits: A 1.25 × 0.0931 = 0.1163 → **0.12**; spectral radius
1.25 × 0.0714 = 0.0892 → **0.09**; endogenous fraction 1.25 × 0.0947 = 0.1184 → **0.12**. The worst
errors are the reference's; both correct estimators stay at or below 0.79 of every tolerance.

| Estimator | Fits | Worst A / \|ρ\| / f | Datasets passed | All six passed, same replicate |
|---|---|---|---|---|
| reference (shared hidden Markov level with jumps and local moves + imputed unlogged errors, stochastic EM) | 18 | 0.093 / 0.071 / 0.095 | 18/18 | **3/3** |
| structurally independent: finite-state Markov-modulated shared level (14 free levels, free 14 × 14 transition matrix, Baum–Welch) + the same imputation of the unlogged errors | 18 | 0.076 / 0.069 / 0.081 | 18/18 | **3/3** |
| reference level model, logged errors fitted as if they were all the errors | 18 | 0.199 / 0.244 / 0.264 | **0/18** | **0/3** |
| reference level model, logged-only fit with row $ i $ divided by $ p_i $ | 18 | 0.269 / 0.371 / 0.264 | **0/18** | **0/3** |
| unlogged errors imputed, one constant level per night | 18 | 0.257 / 0.392 / 0.605 | **0/18** | **0/3** |
| both shortcuts: rescaled logged-only fit and one level per night | 18 | 0.696 / 1.219 / 0.549 | **0/18** | **0/3** |
| GPT-6's pooled nonparametric smoother of the level, σ = 1.5 min (sampling ignored) | 18 | 0.264 / 0.219 / 0.490 | 3/18 | **0/3** |
| GPT-6's pooled nonparametric smoother of the level, σ = 1 min (sampling ignored) | 18 | 0.249 / 0.192 / 0.461 | **0/18** | **0/3** |

The comparator first used a single switching probability with a learned jump distribution (no gradual
moves). On the two log-OU sets it was much worse than the reference (up to 0.132 on the spectral radius
and 0.146 on a fraction), which would have widened the tolerances through the rule. A general free
transition matrix lets it follow gradual drift as well as jumps, and it is the version shipped and graded.

Each shortcut fails where its crux bites:
- ignoring the sampling fails every set in every replicate: the matrix is underestimated (0.14–0.20 on the
  worst entry), and so are the spectral radius (−0.10 to −0.24) and the fractions (0.14–0.26), because the
  children of unlogged errors are read as background;
- rescaling by $ 1/p_i $ fails every set in every replicate. It overshoots the spectral radius by up to
  +0.37, because the chains through unlogged errors are credited to the logged error twice, and its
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

The reference's errors on the six shipped hidden sets themselves are at most 0.038 / 0.060 / 0.053
(A / ρ / f).

**Controls**, graded by the real verifier image under the grading limits (2 CPUs, 4096 MB), with a
world-writable log directory and Harbor's reward precedence (`control_results.json`):

| Submission | Expected | Reward | Failed checks (of 27) |
|---|---|---|---|
| reference solution | 1 | 1 | 0 |
| structurally independent correct method: finite-state Markov-modulated shared level (14 free level values, free 14 × 14 transition matrix; Baum–Welch) with the unlogged errors imputed, a different model class from the reference's fixed-grid level with a parametric jump-or-AR(1) transition (`solution/evidence/mmpp_comparator.py`) | 1 | 1 | 0 |
| isolation probe: correct answers + a detached process attacking other runs' outputs | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if the working directory is not empty at start | 1 | 1 | 0 |
| crux: reference level model, logged-only fit with row i divided by p_i (first-order thinning correction, no latent parents) | 0 | 0 | 17 |
| crux: unlogged errors imputed as in the reference, one constant level per night | 0 | 0 | 17 |
| crux, two mistakes combined: rescaled logged-only fit and one level per night | 0 | 0 | 18 |
| crux: reference level model, logged errors fitted as if they were all the errors | 0 | 0 | 18 |
| crux: GPT-6's pooled nonparametric smoother of the level (sibling task), σ = 1 min | 0 | 0 | 11 |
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

Every control is as expected and none left a `reward.json`. The independent comparator passes all 27 checks
with a model of the level that the reference does not use, so the tolerances admit correct methods other
than the reference. Every control that skips a crux fails on the real hidden sets: ignored sampling fails
18 checks, rescaled sampling 17, one level per night
17, the two together 18, and the smoother 11 and
13 at its two widths.

**Runs** (2026-10-20/21, the verifier as uploaded). The controls were graded from WSL on a 4-thread laptop.
In a first pass, another task's verifier ran on the same machine and pushed the reference, comparator and
one-level-per-night runs past the 600-s limit; those three were re-graded (two at a time, while a Harbor run
was going on, so the machine was still fully loaded). The reference then took 1598 s for all six hidden
sets (266 s per set on average, against the 600-s limit per run). Every crux control fails through
its accuracy checks, none through a timeout. Other checks:
- **Exit-path isolation** passed on every path (ok, crash, no output, invalid JSON, timeout): no live
  runner process, file or IPC object was left, and output was used only on exit 0
  (`isolation_check.txt`).
- **Regeneration** in the verifier image is byte for byte (see Source of the expected values).
- **Determinism**: two runs of the reference on the same data give byte-identical output.

**Harbor** (local Docker, final code): oracle reward 1.0 with no exception (28 min 22 s including
`solve.sh` on the three development datasets); nop agent reward 0.0.

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never see
`solution/`):
- the calibration rows and table (`calibration_runs.jsonl`, `calibration_table.txt`);
- the measured facts behind the instruction's bounds (`facts.txt`);
- the independent comparator (`mmpp_comparator.py`);
- every control's verifier result (`control_results.json`);
- the run records (`runs.txt`);
- the exit-path isolation check (`isolation_check.py`, `isolation_check.txt`).
