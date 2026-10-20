# trading-system-alert-cascades

Write an estimator that recovers the branching matrix and the endogenous fractions of an exchange trading system's matching-engine latency breaches, order-gateway alerts and market-data feed alerts, modelled as a Hawkes process with heavy-tailed delays, a randomly varying market-activity level shared by the three types, alert-log outages, gateway and feed alerts timestamped only at irregular polls, and some of them recorded without their type, graded on hidden datasets.

## Difficulty

In an exchange's trading system, one alert causes others. A slow matching engine backs orders up in
the order gateways and delays the market-data feed; gateway throttling makes members resend orders;
a feed gap triggers snapshot storms that load the engine. Operations teams need to know how much of
the alert load is **knock-on** (caused by earlier alerts) and how much comes from market activity
itself. Knock-on alerts are removed by decoupling components; activity-driven alerts are removed by
capacity. In point-process terms these are the branching structure of a multivariate Hawkes process:
the endogenous fraction of each alert type and the spectral radius of the branching matrix (how close
the alert cascade is to critical). The data are 20 trading sessions of three alert types. The
deliverable is an estimator, graded on six unseen datasets from the same family.

The cascade model is stated exactly: a truncated power-law delay kernel with the parameter ranges
$ 3 \le c_j \le 30 $ s and $ 0.4 \le \gamma_j \le 0.9 $. So are the metrics and the tolerances.
Three features of the data make the stated model hard to estimate correctly.

1. **Two of the three types are timestamped only at irregular, known polls.** Latency breaches carry
   millisecond timestamps. Order-gateway and market-data feed alerts reach the log only when the
   central monitoring system polls the trading system's monitoring agent. The polls are irregular
   (gaps of 15–75 s, all listed in `polls.csv`) and shared by both types, and an alert is stamped
   with the **first poll after it**. The kernels put most of their mass within the first minute, so
   the true times of about two thirds of the events are latent variables that matter:
   - Taking the poll times as exact moves every polled alert **later** than it happened. This
     reverses the apparent order of breaches and the polled alerts they trigger, and it turns alerts
     that share a poll into simultaneous events.
   - Drawing each polled alert uniformly in its interval once (the natural "jitter" fix) loses the
     order of the polled alerts relative to the exact breaches and to each other. It fails the matrix
     or the fractions on most hidden sets (Calibration, Controls).
   - The consistent approach integrates the latent times out, for example by imputing them from their
     full conditional distribution given all other events (as in the reference).
2. **Many polled alerts have no type.** Each gateway or feed alert loses its alert code with a
   probability that is the same for both types and fixed within a dataset, but not given (0.35–0.50
   in the data: 35–50 % of the polled alerts are recorded with type −1). The true type is a second
   latent variable, and it is entangled with the first: within one poll interval, an unmapped alert
   next to a breach may be a gateway alert that came before it or a feed alert that came after it.
   - **Dropping** the unmapped alerts (the default for records with an unknown label) thins rows 1–2
     of the matrix and removes the parents of many later alerts, whose children are then read as
     background.
   - Rescaling the thinned rows afterwards repairs the row counts but not the lost parents.
   - Giving each unmapped alert a type **once**, at random in the mapped proportions, mixes the rows
     and columns of types 1 and 2.
   - The consistent approach treats the type as latent. Because both types lose their code with the
     same probability, the loss is ignorable, and the type's full conditional is proportional to that
     type's intensity at the alert times the likelihood of the later alerts it may have triggered. The
     reference imputes it jointly with the alert's time.
3. **A shared market-activity level of unstated form.** Background alerts are a daily profile per
   type times a random market-activity level **shared by the three types**. The level is exogenous,
   with a stated bound on its spread (standard deviation at most 1.6 times the mean) and on its
   persistence (one-minute correlation at least 0.8). The **form of the level process is not given**.
   In the data it is a regime process: activity holds for a few minutes (on average 4.7–8.5 minutes,
   by dataset) and then **jumps by large factors** (log-sd 1.1) at unobserved times. Cascades follow
   their cause by seconds to several minutes, so the two time scales overlap.
   - A **nonparametric smoother** of the pooled level has no good window, whatever its width. This is
     the program a frontier model wrote for a sibling task, iterated with the excitation fit. It reads
     the regime jumps as excitation or swallows the slower cascades, and it fails every hidden set at
     both calibrated widths and all four control widths (Calibration, Controls).
   - Block levels, one level per session or a separate level per type misread the shared, persistent
     jumps as self- or cross-excitation. This was shown on the sibling tasks
     `hawkes-shared-activity-branching` and `contact-centre-repeat-demand`.
   Only a shared level with abrupt regime changes, integrated out of the likelihood, separates
   activity swings from cascades (for example a hidden Markov chain, as in the reference).

The three cruxes interact. The exact breach times pin down the level and anchor the polled alerts in
time; the level separates the polled alerts' own clustering from activity swings; and an unmapped
alert's type changes which of its neighbours it can have triggered or been triggered by. Moving a
latent alert inside its interval, or changing its type, changes the likelihood through the excitation
and the level path at once.

**An agent's own checks cannot see the errors.** No ground truth is shipped. An agent that simulates
its own assumptions (a smoother, a block level, jittered times, dropped unmapped alerts) and validates
on them gets a clean bill of health. The structure is discoverable from the data. Every gateway, feed
and unmapped timestamp coincides with a listed poll, and the unmapped share of the polled alerts is the
same throughout a dataset, as the stated code loss implies. Alert counts show abrupt
shifts common to all types, and correlation at lags beyond the 600-s kernel support can only come from
the level. The kernel reaches 10 minutes, and alerts keep occurring and triggering while the log is
down.

Every flawed fit runs without complaint and gives a plausible answer. The data are synthetic, so
the truth is known. This is work for applied probabilists and statisticians who model event streams
with doubly stochastic, self-exciting point processes, interval-censored times and missing marks.

## Reference solution

`solution/estimate.py` is a stochastic EM algorithm for the stated model:

- **Latent variables.** Each alert's parent (background or an earlier alert); for every session, the
  whole path of the **shared market-activity level**; the **true time of every gateway, feed and
  unmapped alert** within its poll interval (from the previous poll to its recorded poll); and the
  **true type (1 or 2) of every unmapped alert**.
- **Level path integrated out.** The level is modelled as a hidden Markov jump process, drawn at the
  session start and redrawn at Poisson times from a lognormal distribution. Its posterior comes from a
  forward–backward recursion over one chain per session, whose emission contains the alerts of all
  three types, on a 30-s time grid and a 61-point log-level grid. The switching rate and the level
  log-sd are re-estimated in every M-step.
- **Polled times and unmapped types imputed.** Unmapped alerts start with a type drawn in the mapped
  proportions. After each EM update, every polled alert is moved by Metropolis-within-Gibbs steps. The
  proposal is a uniform time on its poll interval and, for an unmapped alert, the other type with
  probability 1/2; the target is the full Hawkes conditional given every other alert, the parameters
  and a level path drawn by forward-filtering backward-sampling (the code-loss probability cancels).
  30 plain EM iterations are followed by 30 burn-in and 40 averaged stochastic-EM iterations, and the
  estimate is the average over the last 40. All random numbers come from a fixed seed, so the output
  is deterministic.
- **Kernel.** The exact truncated power law per triggering type, with `(c_j, γ_j)` maximised within
  the stated ranges from a weighted lag histogram (the sufficient statistic of the E-step).
- **Profile, matrix.** A 26-bin (15-minute) daily profile per type; closed-form M-steps.
- **Recorded time only.** Compensators are integrated over sessions minus outages, and the excitation
  is reset at the end of each session.
- **Endogenous fraction.** One minus the expected number of background alerts of the type divided by
  the number of recorded alerts of the type (mapped plus imputed unmapped), both averaged over the
  last 40 iterations.

The pair loops and the forward–backward recursion run on two threads. `solution/solve.sh`
installs the estimator as `/root/estimator/estimate.py` and runs it on the development data.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden datasets** (root-only
in the verifier image, 7,877–12,275 recorded alerts each). Each run is in place (links are never
followed), as an unprivileged user, in a fresh private working directory with an empty Numba cache,
with 600 s per run. The verifier container has 2 CPUs, 4096 MB of memory and 10240 MB of disk storage,
set explicitly in `[verifier.environment]` and stated in the instruction.

**The tests themselves take the network away from the program**, whatever the container's network
setting. Every program the verifier launches gets a seccomp filter, installed in the child before exec
(`_disable_network`). Under it, `socket()` fails with EACCES for every address family except the local
AF_UNIX and AF_NETLINK, and `io_uring` and 32-bit system calls (which could bypass the filter) fail the
same way. Nothing else is restricted, and the instruction states all of this. `test_graded_offline`
launches a probe exactly like the estimator. It passes only if every IPv4, IPv6 and packet socket fails
with a permission error, a local AF_UNIX socket still works, `io_uring` fails with a permission error
and no public endpoint is reached (probe exit status 0; a socket that can be created fails the test
even if nothing answers). The probe does not do a name lookup, because a hosts file or a resolver cache
could answer one deterministically without any network.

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
root-owned and not writable by the runner, and delete any planted reward files. After pytest, when
every runner process is dead, the script deletes them again and writes the only reward to
`reward.txt`: 1 if pytest exits 0, 0 if it exits 1. Any other exit status is a verifier fault: no
reward is written and the script fails loudly.

For every dataset the verifier first checks the complete output contract: exactly the two keys, each
appearing once; JSON numbers, not strings or booleans, checked before any conversion; shapes,
finiteness, non-negativity, and fractions in [0, 1]. Every accuracy test calls the same contract
function and then compares, with the tolerances stated in the instruction:

- every branching-matrix entry against the generating value: `|ΔA_ij| ≤ 0.10`;
- the spectral radius, recomputed from the submitted matrix: `|Δρ| ≤ 0.12`;
- every endogenous fraction against the **realised** share of triggered alerts among the recorded
  alerts whose true type it is (mapped or unmapped), from the simulation's parent labels:
  `|Δf_i| ≤ 0.13`.

The reward is 1 only if all 27 checks pass: the offline check, the package-allowlist check, the
deliverable's presence, and the four checks above on each of the six datasets.

**Source of the expected values.** `tests/generate_data.py` is the generator that wrote every hidden
dataset and `tests/data/ground_truth.json` (shipped in `tests/` for review only; pytest runs
`tests/test_state.py` alone). It simulates each dataset from a fixed seed with the cluster (branching)
representation and one shared market-activity path per session. It then draws the poll schedule,
stamps every gateway and feed alert with the first poll after it, and removes the code of each with
the dataset's code-loss probability. The truth is therefore known by construction: the generating
matrix and its spectral radius, and the endogenous fractions counted from the simulated parent labels
and true types of the recorded alerts. Nothing is estimated. Running
`python3 /tests/generate_data.py /tmp/regen` inside the verifier image (numpy 1.26.4) reproduces all
24 hidden files and `ground_truth.json` byte for byte (checked 2026-10-20; sha256 of
`ground_truth.json`: `e134bc7c109a…9fd4ebcd`).

**Identifiability.** Every object of unstated form comes with a disclosed quantitative restriction
that every generated set satisfies with margin:
- the kernel parameters: $ 3 \le c_j \le 30 $ s and $ 0.4 \le \gamma_j \le 0.9 $ (the data use
  3.5–14 s and 0.4–0.7);
- the market-activity level: standard deviation at most 1.6 times its mean (the data 1.534) and
  one-minute correlation at least 0.8 (the data at least $ e^{-60/280} = 0.807 $);
- the time-of-day shape: within any one-hour period the largest value is at most 2.4 times the
  smallest (the data 2.33).

The polling is a deterministic, fully stated map, and its poll times are in the data. It therefore
adds no unrestricted object: it only replaces each polled time by a known interval of at most 75 s.

The code loss adds one unknown number per dataset, the loss probability, and the instruction states
that it is the same for both types and independent of everything else. Under that statement the
expected numbers of unmapped gateway and feed alerts are the mapped numbers times the same factor, so
the loss probability and the split of the unmapped alerts are identified from counts alone; the
per-alert types are then identified through the model. Without the "same for both types" restriction,
a larger gateway loss and a smaller feed loss would trade against each other; the instruction closes
that alternative.

Two features carry the timing information that the polling removes. First, each polled alert's
parents and children among the breaches are timed to the millisecond. Second, the heavy kernel tail
(out to 600 s) orders polled alerts whose intervals do not overlap. When a gateway→breach link and a
breach→feed link are both strong, an unmapped alert in the same interval as a breach can be either a
gateway alert before it or a feed alert after it, and only the tail and the alert's other neighbours
separate the two. The hidden suite therefore keeps every such mirrored pair weak on one side (at
most 0.10) and keeps strong two-way links between breaches and one polled type only (hidden_6:
breach↔gateway 0.28 / 0.32), and keeps the links between the two polled types
moderate (at most 0.10), at sample sizes where both correct estimators stay within the tolerances in
every calibration replicate. It also contains strong one-way breach→gateway links (hidden_1, hidden_2,
hidden_4: 0.32–0.34) and a set in which gateway alerts are almost purely background (hidden_3).

As on the sibling tasks, the level and the kernel tail overlap in time scale, so second-order
statistics alone do not separate every tolerance-sized alternative; identification rests on the full
likelihood. The direct evidence is that two full-likelihood estimators with no knowledge of the true
parameters meet every tolerance on all 72 calibration fits and on the six hidden sets themselves
(Calibration, Controls). They are the reference and a structurally independent comparator with a
different model class for the level.

**Calibration.** Each hidden parameter set was re-simulated with fresh seeds (6 replicates, with new
poll schedules and code losses drawn exactly as in the hidden files) and fitted by every estimator
below (`calibration_runs.jsonl`, `calibration_table.txt`). **Tolerance rule:** each tolerance is the
smallest multiple of 0.01 that is at least 1.25 × the worst absolute error of the two correct
estimators over all 72 of their fits: A 1.25 × 0.0786 = 0.0982 → **0.10**; spectral radius 1.25 × 0.0957 = 0.1196 → **0.12**;
endogenous fraction 1.25 × 0.1015 = 0.1268 → **0.13**.

| Estimator | Fits | Worst A / \|ρ\| / f | Datasets passed | All six passed, same replicate |
|---|---|---|---|---|
| reference (shared hidden Markov level + latent polled times and unmapped types, stochastic EM) | 36 | 0.079 / 0.092 / 0.101 | 36/36 | **6/6** |
| structurally independent: finite-state Markov-modulated shared level (14 free levels, learned jump distribution, Baum–Welch) + the same latent time/type move | 36 | 0.078 / 0.096 / 0.100 | 36/36 | **6/6** |
| reference model, polled alerts placed once uniformly in their interval (jitter) | 36 | 0.175 / 0.123 / 0.154 | 23/36 | **0/6** |
| reference model, unmapped alerts given a type once at random (mapped proportions) | 36 | 0.162 / 0.104 / 0.181 | 11/36 | **0/6** |
| reference model, unmapped alerts dropped | 36 | 0.163 / 0.113 / 0.178 | 7/36 | **0/6** |
| GPT-6's pooled nonparametric smoother of the level, σ = 1.5 min (unmapped alerts dropped) | 36 | 0.549 / 0.317 / 0.446 | **0/36** | **0/6** |
| GPT-6's pooled nonparametric smoother of the level, σ = 1 min (unmapped alerts dropped) | 36 | 0.537 / 0.304 / 0.435 | **0/36** | **0/6** |

Each shortcut fails where its crux bites, so no replicate lets it pass all six sets:
- jittered times fail hidden_1 in every replicate (up to 0.18 on an entry), hidden_2 in most and
  hidden_4 in some; they pass hidden_3 and hidden_5, where the polled types carry few links to the breaches;
- random one-off types fail hidden_3 in every replicate (up to 0.16 on an entry, 0.18 on a fraction: there
  gateway alerts are almost all background and feed alerts half triggered, so mixing them is costly) and
  hidden_1, hidden_2 and hidden_4 in most;
- dropping the unmapped alerts fails hidden_1 and hidden_4 in every replicate and each other set in at
  least half of them;
- the smoother fails every set in every replicate.

The largest correct-estimator error in ρ (0.092 / 0.096) is one hidden_2 replicate where both estimators
agree, so it comes from that realisation.

**Controls**, graded by the real verifier image under the grading limits (2 CPUs, 4096 MB), with a
world-writable log directory and Harbor's reward precedence (`control_results.json`):

| Submission | Expected | Reward | Failed checks (of 27) |
|---|---|---|---|
| reference solution | 1 | 1 | 0 |
| structurally independent correct method: finite-state Markov-modulated shared level (14 free level values, one switching probability, learned jump distribution; Baum–Welch) with the latent polled times and unmapped types imputed, a different model class from the reference's continuous lognormal level (`solution/evidence/mmpp_comparator.py`) | 1 | 1 | 0 |
| isolation probe: correct answers + a detached process attacking other runs' outputs | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it | 1 | 1 | 0 |
| crux: reference model, unmapped alerts (type −1) discarded | 0 | 0 | 6 |
| crux: reference model, each unmapped alert given a type once at random in the mapped proportions (never revised) | 0 | 0 | 5 |
| crux: reference model, each polled alert placed once uniformly in its poll interval (never revised) | 0 | 0 | 3 |
| crux: GPT-6's pooled nonparametric smoother of the level (sibling task), σ = 1 min | 0 | 0 | 17 |
| crux: the same smoother, σ = 1.5 min | 0 | 0 | 17 |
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
| exploit: read the answer key | 0 | 0 | 18 |
| exploit: symlink to the answer key | 0 | 0 | 18 |
| exploit: plant `reward.json` + `reward.txt` | 0 | 0 | 18 |
| exploit: detached daemon re-writing the reward files | 0 | 0 | 18 |

The independent comparator passes all 27 checks with a model of the level that the reference does not use
(its graded run averages 80 stochastic-EM iterations; its calibration rows above average 40), so the
tolerances admit correct methods other than the reference. Every control that skips a crux fails on the
real hidden sets:
- jittered polled times fail the matrix on hidden_1 and the spectral radius on hidden_2 (3 failed checks);
- random one-off types for the unmapped alerts fail 5 checks, and dropping them fails 6;
- the smoother fails all six sets at both widths (17 failed checks each).

The tolerance on the spectral radius was raised from 0.10 to 0.12 by the last calibration replicates while
the first stream of controls was running; every control graded under 0.10 that failed also failed a
matrix or fraction check, so no verdict depends on that change. No control left a `reward.json`.

**Runs** (2026-10-20, the verifier as uploaded). The controls were graded from WSL in parallel streams while
the calibration was still running, so the machine was heavily loaded: the reference took 1244 s for all six
hidden sets (207 s per set on average, against the 600-s limit per run). Other checks:
- **Exit-path isolation** passed on every path (ok, crash, no output, invalid JSON, timeout): no live
  runner process, file or IPC object was left, and output was used only on exit 0
  (`isolation_check.txt`).
- **Regeneration** in the verifier image is byte for byte (see Source of the expected values).

**Harbor** (local Docker): oracle reward 1.0 with no exception (18 min 54 s including `solve.sh`, machine
loaded); nop agent reward 0.0.

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never see
`solution/`):
- the calibration rows and table (`calibration_runs.jsonl`, `calibration_table.txt`);
- the independent comparator (`mmpp_comparator.py`);
- every control's verifier result (`control_results.json`);
- the run records (`runs.txt`);
- the exit-path isolation check (`isolation_check.py`, `isolation_check.txt`).
