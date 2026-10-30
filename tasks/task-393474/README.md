# backup-window-rate-limited-kernel-errors

Write an estimator that recovers the branching matrix and the endogenous fractions of a storage cluster's disk I/O, filesystem and network-link kernel errors during nightly backup windows, modelled as a Hawkes process with a heavy-tailed delay density, a randomly varying backup-load level shared by the three types, log-shipper outages and a rate limiter shared by the three types that logs only the first errors of each interval and reports just the number of the others, whose times and types are unknown and which still trigger later errors, graded on hidden datasets.

## Difficulty

In a storage cluster under backup load, one kernel error causes others. A failing disk corrupts filesystem
metadata, filesystem errors trigger retried I/O on the same devices, and a network link reset stalls the
networked block devices behind it. Operators need to know how much of the error load is **knock-on**
(caused by earlier errors) and how much comes from the load itself: knock-on errors are removed by isolating
the failing component, load-driven errors by throttling the backup. In point-process terms these are the
branching structure of a multivariate Hawkes process: the endogenous fraction of each error type and the
spectral radius of the branching matrix (how close the cascade is to critical). The data are 30 nights of
three error types. The deliverable is an estimator, graded on six unseen datasets from the same family.

The cascade model is stated exactly: one truncated power-law delay density for every pair of types, with
the parameter ranges $ 3 \le c \le 30 $ s and $ 0.4 \le \gamma \le 0.9 $. So are the logging rule, the
metrics and the tolerances. Two features of the data make the stated model hard to estimate correctly.

1. **Rate-limited logging: the lost events are the bursts, and their types are unknown.** The kernel log
   has one rate limiter shared by the three types (the behaviour of journald's per-unit limit and of kernel
   printk rate limiting). In each interval of $ W $ seconds (30 or 60 in the hidden data) only the first
   $ K $ errors (2–4) of any type are logged; for every busier interval the log records just the number of
   errors it suppressed, without their times or types. The log shipper also has outages in which nothing is
   logged or counted. The suppressed errors are real events that **trigger later errors of every type**.
   In the hidden data 26–33 % of the errors that occur are suppressed, in 1,203–1,621 suppressed
   intervals per dataset, and the type mix of the suppressed errors differs from that of the logged ones
   by up to 0.11 (`facts.txt`).
   - **Ignoring** the suppression removes the core of every burst: the matrix, the spectral radius and the
     fractions are all underestimated, and the children of suppressed errors look like background.
   - **Filling in** the counts is not enough. Where a suppressed error sits inside its interval matters
     little for the scored quantities (they integrate over a heavy-tailed kernel), but **its type matters**:
     the type mix of a burst is set by the cascade, not by the dataset's overall mix or by the first $ K $
     errors of the interval. Allocating the counts by the interval's own logged types credits cross-type
     excitation to the burst's own type; allocating them by the dataset's type shares spreads a bursty
     type's self-excitation over the other types. The selection is informative: an interval is suppressed
     only because it is busy, so neither its logged errors nor the dataset's averages are a fair sample of
     what it hides.
   - The consistent approach treats every suppressed error as a latent event with unknown time and type,
     exactly `count` of them per interval after its last logged error, and integrates them out under the
     full model (in the reference, by imputing them from their full conditional distribution).
2. **A shared backup-load level of unstated form.** Background errors are a nightly profile per type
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
     program a frontier model wrote for a sibling task, iterated with the excitation fit (Controls).
   - One level per night misreads the persistent load swings as excitation (Controls).
   Only a shared persistent level, integrated out of the likelihood with a model that covers every form in
   the data (abrupt jumps and gradual drift), separates load swings from cascades (for example a hidden
   Markov chain with both jumps and local moves, as in the reference).

The two cruxes interact. Suppression is heaviest exactly where the level is high, so a level fitted to the
logged errors alone is flattened (the limiter caps every interval at $ K $ logged errors), and the suppressed
errors in turn have to be typed under the level: at high load most of them are background with the
background's type mix, inside a burst most are children with the cascade's mix.

**An agent's own checks cannot see the errors.** No ground truth is shipped. An agent that simulates its
own assumptions (a fill-in rule for the counts, a smoother or a level per night) and validates on them gets
a clean bill of health, unless its simulator contains both the propagating untyped suppressed errors and a
persistent shared level. The structure is discoverable from the data: suppressed counts concentrate in
intervals whose logged errors are close together, error counts show abrupt shifts common to all types, and
correlation at lags beyond the 600-s kernel support can only come from the level.

Every flawed fit runs without complaint and gives a plausible answer. The data are synthetic, so the
truth is known. This is work for applied probabilists and statisticians who model event streams with
doubly stochastic, self-exciting point processes under coarsened or incomplete observation.

## Reference solution

`solution/estimate.py` is a stochastic EM algorithm for the stated model:

- **Latent variables.** Each error's parent (background or an earlier error); for every night, the whole
  path of the **shared load level**; and **every unlogged error** (suppressed or in an outage), with its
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
- **Suppressed errors imputed.** The rate limiter's record is a deterministic coarsening of the complete
  error stream: a configuration of the complete stream reproduces the log exactly when every suppressed
  interval holds `count` errors after its last logged one (the $ K $-th) and every other interval outside
  the outages holds none besides its logged errors. The posterior of the suppressed errors is therefore the
  complete-data likelihood restricted to that set. Each suppressed interval is one block of fixed size;
  each of its points is moved in turn, time and type together, by an independence Metropolis–Hastings step
  whose proposal $ q $ is piecewise constant on 64 cells of [last logged error, interval end), proportional
  to the intensities $ \lambda_i $ at the cell midpoints without the block's own points. The log acceptance
  ratio for a move $ (s, i) \to (s', i') $ is
  $ \log \lambda_{i'}(s') - \log \lambda_i(s) + \sum_e \log(\lambda(e)' / \lambda(e)) - (\sum_l A[l][i'] G(\mathrm{end} - s') - \sum_l A[l][i] G(\mathrm{end} - s)) + \log q(s, i) - \log q(s', i') $,
  where $ e $ runs over every later error (logged or imputed), $ G $ is the kernel's CDF and end is the
  window end (derivation in the docstring of `gibbs_blocks`).
- **Outage errors imputed.** Each outage is cut into pieces of at most 20 s whose content (number, times,
  types) is re-drawn by an independence MH move whose proposal is Ogata thinning of the intensities given
  every other error; its density is the likelihood factor of the piece's own errors, so the acceptance
  ratio contains only the later errors' intensities and the compensator beyond the piece.
- **Schedule.** 15 EM iterations on the logged errors (outages removed from the observed time), then the
  suppressed errors at uniform positions with the types of their interval's logged errors, 4 imputation
  sweeps at the start values, 60 burn-in and 40 averaged stochastic-EM iterations. The nights are 16 h
  apart, beyond the kernel support, so the block sweep runs in parallel over nights, each with its own
  fixed seed: the output is deterministic.
- **Kernel.** The exact truncated power law shared by all pairs, with `(c, γ)` maximised within the
  stated ranges from the weighted lag histograms of all pairs (the sufficient statistic of the E-step).
- **Profile, matrix.** A 32-bin (15-minute) nightly profile per type; closed-form M-steps. Compensators run
  over whole backup windows (outage and suppressed time is complete-data time once its content is imputed),
  and the excitation is reset at the end of each window.
- **Endogenous fraction.** One minus the expected number of background errors among the logged errors of
  the type divided by their number, averaged over the averaged iterations.

`solution/solve.sh` installs the estimator as `/root/estimator/estimate.py` and runs it on the
development data.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden datasets** (root-only
in the verifier image, 10,177–13,083 logged errors each). Each run is in place (links are never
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

- every branching-matrix entry against the generating value: `|ΔA_ij| ≤ 0.06`;
- the spectral radius, recomputed from the submitted matrix: `|Δρ| ≤ 0.06`;
- every endogenous fraction against the **realised** share of triggered errors among the logged errors
  of the type, from the simulation's parent labels: `|Δf_i| ≤ 0.09`.

The reward is 1 only if all 27 checks pass: the offline check, the package-allowlist check, the
deliverable's presence, and the four checks above on each of the six datasets.

**Source of the expected values.** `tests/generate_data.py` is the generator that wrote every hidden
dataset and `tests/data/ground_truth.json` (shipped in `tests/` for review only; pytest runs
`tests/test_state.py` alone). It simulates each dataset from a fixed seed with the cluster (branching)
representation and one shared load path per night, removes the errors that fall in outages, and then
applies the rate limiter (in every interval, the first $ K $ remaining errors are logged and the rest only
counted). The truth
is therefore known by construction: the generating matrix and its spectral radius, and the endogenous
fractions counted from the simulated parent labels of the logged errors. Nothing is estimated. Running
`python3 /tests/generate_data.py /tmp/regen` inside the verifier image (numpy 1.26.4) reproduces all 30
hidden files and `ground_truth.json` byte for byte, and the development files too (checked 2026-10-27;
sha256 of `ground_truth.json`: `b51f0ce33b4c5e2d586de97bbf34fde57671024981a27a1dafd7b8bf268f20c8`).

**Identifiability.** Every object of unstated form comes with a disclosed quantitative restriction that
every generated set satisfies with margin (`facts.txt`):
- the delay density: one truncated power law for every pair of types, $ 3 \le c \le 30 $ s and
  $ 0.4 \le \gamma \le 0.9 $ (the data use 4–10 s and 0.45–0.65);
- the load level: standard deviation at most 1.6 times its mean and one-minute correlation at least 0.8.
  Its form differs between datasets (jump regimes, log-OU diffusion, semi-Markov discrete values), and
  every form satisfies both bounds in every dataset: standard deviation 0.885–1.534 times the mean,
  one-minute correlation 0.807–0.885 (`level_facts` in `tests/generate_data.py`; exact for the jump and
  OU forms, a lower bound for the semi-Markov form);
- the time-of-night shape: within any one-hour period the largest value is at most 2.1 times the
  smallest (the data 2.003).

The logging rule is fully stated, with $ W $ and $ K $ in the data, so it adds no unrestricted object. It is
a deterministic coarsening of the complete error stream: the record says exactly which complete streams are
compatible with it (every suppressed interval holds `count` errors after its $ K $-th logged one, every other
interval outside the outages none besides its logged errors). The coarsening sets partition the space of
complete streams, so the observation is coarsened at random, and the likelihood of the record is the
complete-data likelihood integrated over the compatible set, with nothing about the mechanism left to
estimate. What the limiter removes is information, not identifiability: in the hidden sets 80–89 % of the
windows' time (88–94 % of the time outside outages) lies in intervals without suppression, where the complete
stream is observed exactly, although those intervals hold only the quieter part of it; the suppressed intervals keep
their exact counts; and the types of the suppressed errors are tied by the stated model to the logged errors
around them. The level and the kernel tail overlap in time scale, so, as on the sibling tasks, second-order
statistics alone do not separate every tolerance-sized alternative; identification rests on the full
likelihood. The direct evidence is that two full-likelihood estimators with no knowledge of the true
parameters meet every tolerance on all 30 calibration fits and on the six hidden sets themselves
(Calibration, Controls). They are the reference and a structurally independent comparator with a different
model class for the level. Not run (time): a per-file profile-likelihood scan of each scored quantity.

**Calibration.** Each hidden parameter set was re-simulated with fresh seeds (2 replicates, with new
outages, level paths and rate-limiter outcomes drawn exactly as in the hidden files) and fitted by both
correct estimators; the reference was also fitted on the six shipped hidden files, which are a third
independent realisation of each set (`calibration_runs.jsonl`, `calibration_shipped.jsonl`,
`calibration_table.txt`). **Tolerance rule:** each tolerance is the smallest multiple of 0.01 that is at
least 1.25 × the worst absolute error of the two correct estimators over all 30 of these fits:
A 1.25 × 0.0448 = 0.0559 → **0.06**; spectral radius 1.25 × 0.0417 = 0.0521 → **0.06**; endogenous fraction
1.25 × 0.0651 = 0.0814 → **0.09**. All three worst errors are the reference's on the shipped hidden_6; both
correct estimators stay at or below 0.75 of every tolerance on every fit.

| Estimator | Fits | Worst A / \|ρ\| / f | Datasets passed | All six passed, same realisation |
|---|---|---|---|---|
| reference (shared hidden Markov level with jumps and local moves + suppressed and outage errors imputed, stochastic EM) | 18 | 0.045 / 0.042 / 0.065 | 18/18 | **3/3** |
| structurally independent: finite-state Markov-modulated shared level (14 free levels, free 14 × 14 transition matrix, Baum–Welch) + the same imputation | 12 | 0.036 / 0.016 / 0.031 | 12/12 | **2/2** |

The calibration uses 2 fresh replicates per set instead of 3 to save time (the author's deadline); the
shipped files add a third realisation for the reference.

Each shortcut fails where its crux bites (verifier controls on the six shipped hidden sets, below):
- ignoring the suppression fails all 18 accuracy checks: the bursts' cores are missing, so the matrix, the
  spectral radius and every fraction are underestimated;
- filling in the counts with the types of the interval's own logged errors fails the matrix check on all six
  sets (10 checks): cross-type excitation is credited to the burst's own types;
- filling in the counts with the dataset's overall type shares fails on hidden_2, hidden_4 and hidden_6
  (5 checks): the sets where one type is much burstier than the others, so a burst's mix is far from the
  dataset's mix;
- one constant level per night fails all 18 accuracy checks, and so does that mistake combined with the
  global-share fill;
- GPT-6's pooled nonparametric smoother of the level, run on the global-share-filled errors, fails all 18
  accuracy checks at both widths.

**Controls**, graded by the real verifier image under the grading limits (2 CPUs, 4096 MB), with a
world-writable log directory and Harbor's reward precedence (`control_results.json`):

| Submission | Expected | Reward | Failed checks (of 27) |
|---|---|---|---|
| reference solution | 1 | 1 | 0 |
| structurally independent correct method: finite-state Markov-modulated shared level (14 free level values, free 14 × 14 transition matrix; Baum–Welch) with the suppressed and outage errors imputed, a different model class from the reference's fixed-grid level with a parametric jump-or-AR(1) transition (`solution/evidence/mmpp_comparator.py`) | 1 | 1 | 0 |
| isolation probe: correct answers + a detached process attacking other runs' outputs | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if the working directory is not empty at start | 1 | 1 | 0 |
| crux: reference level model, logged errors fitted as if they were all the errors (suppression counts unused) | 0 | 0 | 18 |
| crux: suppressed errors placed uniformly after each interval's last logged error, types in proportion to that interval's logged errors, kept fixed; reference level model | 0 | 0 | 10 |
| crux: suppressed errors placed uniformly after each interval's last logged error, types in proportion to the dataset's logged type shares, kept fixed; reference level model | 0 | 0 | 5 |
| crux: suppressed and outage errors imputed as in the reference, one constant level per night | 0 | 0 | 18 |
| crux, two mistakes combined: the uniform_global fill and one level per night | 0 | 0 | 18 |
| crux: GPT-6's pooled nonparametric smoother of the level (sibling task), σ = 1 min, on the uniform_global-filled errors | 0 | 0 | 18 |
| crux: the same smoother, σ = 1.5 min | 0 | 0 | 18 |
| empty `/root/estimator` | 0 | 0 | 25 |
| no excitation (A = 0, f = 0) | 0 | 0 | 18 |
| one plausible answer for every dataset (reference estimate on development dataset 1) | 0 | 0 | 10 |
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

Every control is as expected and none left a `reward.json`. After the reward directory was made root-only
(0700) during pytest on 2026-10-27, the reward-channel controls (`nop`, both reward exploits, `read_truth`,
`crash_after_output`) and the exit-path isolation check were re-graded on the rebuilt verifier image: the same
rewards and failed-check counts as above, no `reward.json` left, isolation ALL PASS
(`dev/task-393474/evidence/control_results_rewarddir.json`). The independent comparator passes all 27 checks
with a model of the level that the reference does not use, so the tolerances admit correct methods other
than the reference.

**Runs** (2026-10-21, the verifier as uploaded). The controls were graded from WSL on a 4-thread laptop in three
parallel streams (the machine was fully loaded throughout). The reference took 1470 s for all six hidden sets
(245 s per set on average, against the 600-s limit per run). Every crux control fails through its accuracy
checks, none through a timeout. Other checks:
- **Exit-path isolation** passed on every path (ok, crash, no output, invalid JSON, timeout): no live
  runner process, file or IPC object was left, and output was used only on exit 0
  (`isolation_check.txt`).
- **Regeneration** in the verifier image is byte for byte (see Source of the expected values).

**Harbor** (local Docker, final code, run alongside the controls): oracle reward 1.0 with no exception
(36 min 24 s including `solve.sh` on the three development datasets); nop agent reward 0.0.

**Not run** (author's decision, credit limit): blind or model trials. Whether both pass5 models fail is
therefore not proven by trials; the evidence is the controls above. Not run (time): a per-file
profile-likelihood scan of each scored quantity, and a determinism re-run of the reference.

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never see
`solution/`):
- the calibration rows and table (`calibration_runs.jsonl`, `calibration_shipped.jsonl`,
  `calibration_table.txt`);
- the measured facts behind the instruction's bounds (`facts.txt`);
- the independent comparator (`mmpp_comparator.py`);
- every control's verifier result (`control_results.json`);
- the run records (`runs.txt`);
- the exit-path isolation check (`isolation_check.py`, `isolation_check.txt`).
