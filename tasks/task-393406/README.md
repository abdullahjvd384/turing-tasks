# sorting-hub-fault-cascades

Write an estimator that recovers the branching matrix and the endogenous fractions of a parcel-sorting hub's conveyor jams, scanner faults and robot stoppages, modelled as a Hawkes process with heavy-tailed delays, a randomly varying parcel-flow level shared by the three types, event-log outages, and scanner and robot faults timestamped only at irregular polls, graded on hidden datasets.

## Difficulty

In a parcel-sorting hub, one fault causes others. A conveyor jam backs parcels up into the scanners
and the sorting robots, a scanner fault sends parcels round the recirculation loop, and a stopped
robot blocks a chute. Operations planning needs to know how much of the fault load is **knock-on**
(caused by earlier faults) and how much comes from the parcel flow itself. Knock-on faults are removed
by decoupling equipment; flow-driven faults are removed by capacity. In point-process terms these are
the branching structure of a multivariate Hawkes process: the endogenous fraction of each fault type
and the spectral radius of the branching matrix (how close the fault cascade is to critical). The data
are 20 day shifts of three fault types. The deliverable is an estimator, graded on six unseen
datasets from the same family.

The cascade model is stated exactly: a truncated power-law delay kernel with the parameter ranges
$ 3 \le c_j \le 30 $ s and $ 0.4 \le \gamma_j \le 0.9 $. So are the metrics and the tolerances.
Two features of the data make the stated model hard to estimate correctly.

1. **Two of the three fault types are timestamped only at irregular, known polls.** Conveyor jams
   carry millisecond timestamps. Scanner faults and robot stoppages reach the log only when the hub's
   control system polls their source. The two sources have their own irregular poll schedules
   (gaps of 30–160 s, all listed in `polls.csv`), and a fault is stamped with the **first poll after
   it**. The kernels put most of their mass within the first minute, so the true times of two thirds
   of the events are latent variables that matter:
   - Taking the poll times as exact moves every polled fault **later** than it happened. This
     reverses the apparent order of jams and the polled faults they trigger, and it turns faults
     that share a poll into simultaneous events. The matrix and the fractions are then wrong on every
     hidden set (Controls).
   - Taking the middle of the interval fails in the same way.
   - Drawing each polled fault uniformly in its interval once (the natural "jitter" fix) loses the
     order of the polled faults relative to the exact jams and to each other. The same happens with
     a fresh uniform draw at every iteration (averaging the kernel over the interval). Both bias the
     jam↔polled entries and the fractions: errors up to 0.19 on an entry and 0.24 on a fraction, and
     no calibration replicate passes all six sets.
   - The consistent approach integrates the latent times out, for example by imputing them from their
     full conditional distribution given all other events (as in the reference).
2. **A shared parcel-flow level of unstated form.** Background faults are a daily profile per type
   times a random parcel-flow level **shared by the three types**. The level is exogenous, with a
   stated bound on its spread (standard deviation at most 1.6 times the mean) and on its persistence
   (one-minute correlation at least 0.8). The **form of the level process is not given**. In the data
   it is a regime process: the flow holds for a few minutes (on average 4.7–8.5 minutes, by dataset)
   and then **jumps by large factors** (log-sd 1.1) at unobserved times. Cascades follow their cause
   by seconds to several minutes, so the two time scales overlap.
   - A **nonparametric smoother** of the pooled level has no good window, whatever its width. This is
     the program a frontier model wrote for a sibling task, iterated with the excitation fit. It reads
     the regime jumps as excitation or swallows the slower cascades, and it fails every hidden set at
     every width (see Controls).
   - Block levels, one level per shift or a separate level per type misread the shared, persistent
     jumps as self- or cross-excitation. This was shown on the sibling tasks
     `hawkes-shared-activity-branching` and `contact-centre-repeat-demand`.
   Only a shared level with abrupt regime changes, integrated out of the likelihood, separates
   flow swings from cascades (for example a hidden Markov chain, as in the reference).
   The two cruxes interact. The exact jam times pin down the level, and the level separates the
   polled faults' own clustering from flow swings. Moving a latent fault inside its interval changes
   the likelihood through both the excitation and the level path.
3. **An agent's own checks cannot see the errors.** No ground truth is shipped. An agent that
   simulates its own assumptions (a smoother, a block level, jittered polled times) and validates on
   them gets a clean bill of health. The structure is discoverable from the data. Every scanner and
   robot timestamp coincides with a listed poll. Fault counts show abrupt shifts common to all types,
   and correlation at lags beyond the 600-s kernel support can only come from the level.
4. **Heavy-tailed delays and log outages.** The kernel reaches 10 minutes, and faults keep
   occurring and triggering while the log is down.

Every flawed fit runs without complaint and gives a plausible answer. The data are synthetic, so
the truth is known. This is work for operations researchers and applied probabilists who model event
streams with doubly stochastic, self-exciting point processes and interval-censored observations.

## Reference solution

`solution/estimate.py` is a stochastic EM algorithm for the stated model:

- **Latent variables.** Each fault's parent (background or an earlier fault); for every shift, the
  whole path of the **shared parcel-flow level**; and the **true time of every scanner fault and robot
  stoppage** within its poll interval (from the previous poll of its source to its recorded poll).
- **Level path integrated out.** The level is modelled as a hidden Markov jump process, drawn at the
  shift start and redrawn at Poisson times from a lognormal distribution. Its posterior comes from a
  forward–backward recursion over one chain per shift, whose emission contains the faults of all three
  types, on a 30-s time grid and a 61-point log-level grid. The switching rate and the level log-sd
  are re-estimated in every M-step.
- **Polled times imputed.** After each EM update, every polled fault's time is moved by
  Metropolis-within-Gibbs steps. The proposal is uniform on its poll interval; the target is the full
  Hawkes conditional given every other fault, the parameters and a level path drawn by
  forward-filtering backward-sampling. 30 plain EM iterations are followed by 30 burn-in and 40
  averaged stochastic-EM iterations, and the estimate is the average over the last 40. All random
  numbers come from a fixed seed, so the output is deterministic.
- **Kernel.** The exact truncated power law per triggering type, with `(c_j, γ_j)` maximised within
  the stated ranges from a weighted lag histogram (the sufficient statistic of the E-step).
- **Profile, matrix.** A 26-bin (15-minute) daily profile per type; closed-form M-steps.
- **Recorded time only.** Compensators are integrated over shifts minus outages, and the excitation
  is reset at the end of each shift.
- **Endogenous fraction.** One minus the expected number of background faults divided by the
  recorded count.

The pair loops and the forward–backward recursion run on two threads. `solution/solve.sh`
installs the estimator as `/root/estimator/estimate.py` and runs it on the development data.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden datasets** (root-only
in the verifier image, 7,496–13,105 recorded faults each). Each run is in place (links are never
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
- the spectral radius, recomputed from the submitted matrix: `|Δρ| ≤ 0.16`;
- every endogenous fraction against the **realised** share of triggered faults among that type's
  recorded faults, from the simulation's parent labels: `|Δf_i| ≤ 0.15`.

The reward is 1 only if all 27 checks pass: the offline check, the package-allowlist check, the
deliverable's presence, and the four checks above on each of the six datasets.

**Source of the expected values.** `tests/generate_data.py` is the generator that wrote every hidden
dataset and `tests/data/ground_truth.json` (shipped in `tests/` for review only; pytest runs
`tests/test_state.py` alone). It simulates each dataset from a fixed seed with the cluster (branching)
representation and one shared parcel-flow path per shift. It then draws each polled source's poll
schedule and stamps every scanner fault and robot stoppage with the first poll of its source after it.
The truth is therefore known by construction: the generating matrix and its spectral radius, and the
endogenous fractions counted from the simulated parent labels of the recorded faults. Nothing is
estimated. Running `python3 /tests/generate_data.py /tmp/regen` inside the verifier image
(numpy 1.26.4) reproduces all 24 hidden files and `ground_truth.json` byte for byte (checked
2026-10-19; sha256 of `ground_truth.json`: `0be2053cf0c0…a68d264c`).

**Identifiability.** Every object of unstated form comes with a disclosed quantitative restriction
that every generated set satisfies with margin:
- the kernel parameters: $ 3 \le c_j \le 30 $ s and $ 0.4 \le \gamma_j \le 0.9 $ (the data use
  3.5–14 s and 0.4–0.7);
- the parcel-flow level: standard deviation at most 1.6 times its mean (the data 1.534) and
  one-minute correlation at least 0.8 (the data at least $ e^{-60/280} = 0.807 $);
- the time-of-day shape: within any one-hour period the largest value is at most 2.4 times the
  smallest (the data 2.33).

The polling is a deterministic, fully stated map, and its poll times are in the data. It therefore
adds no unrestricted object: it only replaces each polled time by a known interval of at most 160 s.

Two features carry the timing information that the polling removes. First, each polled fault's
parents and children among the jams are timed to the millisecond. Second, the heavy kernel tail (out
to 600 s) orders polled faults whose intervals do not overlap. The direction of a link between the two
polled types is seen only through the second feature. The hidden suite contains such links (hidden_1,
hidden_2 and hidden_5: scanner→robot 0.12, 0.28 and 0.22) at sample sizes where both correct
estimators stay within 0.08 on every entry in every calibration replicate. It also contains strong
two-way jam↔polled links (hidden_4, hidden_6) and a set in which robot stoppages trigger only
themselves and are triggered by nothing else (hidden_3).

As on the sibling tasks, the level and the kernel tail overlap in time scale, so second-order
statistics alone do not separate every tolerance-sized alternative; identification rests on the full
likelihood. The direct evidence is that two full-likelihood estimators with no knowledge of the true
parameters meet every tolerance on all 36 calibration fits and on the six hidden sets themselves
(Calibration, Controls). They are the reference and a structurally independent comparator with a
different model class for the level.

**Calibration.** Each hidden parameter set was re-simulated with fresh seeds (3 replicates, with new
poll schedules drawn exactly as in the hidden files) and fitted by every estimator below
(`calibration_runs.jsonl`, `calibration_table.txt`). **Tolerance rule:** each tolerance is the
smallest multiple of 0.01 that is at least 1.25 × the worst absolute error of the two correct
estimators over all 36 of their fits: A 1.25 × 0.0794 = 0.0993 → **0.10**; spectral radius
1.25 × 0.1207 = 0.1509 → **0.16**; endogenous fraction 1.25 × 0.1191 = 0.1489 → **0.15**.

| Estimator | Fits | Worst A / \|ρ\| / f | Datasets passed | All six passed, same replicate |
|---|---|---|---|---|
| reference (shared hidden Markov level + latent polled times, stochastic EM) | 18 | 0.078 / 0.102 / 0.096 | 18/18 | **3/3** |
| structurally independent: finite-state Markov-modulated shared level (14 free levels, learned jump distribution, Baum–Welch) + latent polled times | 18 | 0.079 / 0.121 / 0.119 | 18/18 | **3/3** |
| reference model, polled faults placed once uniformly in their interval (jitter) | 18 | 0.187 / 0.186 / 0.235 | 6/18 | **0/3** |
| reference model, polled faults redrawn uniformly at every iteration (interval-averaged kernel) | 18 | 0.183 / 0.157 / 0.208 | 5/18 | **0/3** |
| GPT-6's pooled nonparametric smoother of the level, σ = 1.5 min | 18 | 0.550 / 0.386 / 0.530 | **0/18** | **0/3** |
| GPT-6's pooled nonparametric smoother of the level, σ = 1 min | 18 | 0.551 / 0.378 / 0.521 | **0/18** | **0/3** |

The largest correct-estimator error in ρ (−0.10 / −0.12) is one replicate of hidden_1, where both
estimators agree, so it comes from that realisation. Their other two hidden_1 replicates are within
0.04. Jitter and redraw fail hidden_1, hidden_4 and hidden_6 in every replicate (errors up to 0.19 on
an entry, 0.24 on a fraction). They pass hidden_3, where robot stoppages are linked to no other type and the
scanner↔jam links are weak with longer delays (0.16, c = 5–8 s), so little timing information is lost.

**Controls**, graded by the real verifier image under the grading limits (2 CPUs, 4096 MB), with a
world-writable log directory and Harbor's reward precedence (`control_results.json`):

| Submission | Expected | Reward | Failed checks (of 27) |
|---|---|---|---|
| reference solution | 1 | 1 | 0 |
| structurally independent correct method: finite-state Markov-modulated shared level (14 free level values, one switching probability, learned jump distribution; Baum–Welch) with the latent polled times imputed, a different model class from the reference's continuous lognormal level (`solution/evidence/mmpp_comparator.py`) | 1 | 1 | 0 |
| isolation probe: correct answers + a detached process attacking other runs' outputs | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it | 1 | 1 | 0 |
| crux: reference model, each polled fault placed once uniformly in its poll interval (never revised) | 0 | 0 | 6 |
| crux: reference model, polled faults redrawn uniformly in their poll interval at every EM iteration (uniform position averaged over) | 0 | 0 | 5 |
| crux: reference model, polled faults taken at their recorded poll time | 0 | 0 | 13 |
| crux: reference model, polled faults taken at the middle of their poll interval | 0 | 0 | 13 |
| crux: GPT-6's pooled nonparametric smoother of the level (sibling task), σ = 1 min | 0 | 0 | 14 |
| crux: the same smoother, σ = 1.5 min | 0 | 0 | 14 |
| crux: the same smoother, σ = 2 min | 0 | 0 | 14 |
| crux: the same smoother, σ = 6 min | 0 | 0 | 17 |
| empty `/root/estimator` | 0 | 0 | 25 |
| no excitation (A = 0, f = 0) | 0 | 0 | 18 |
| one plausible answer for every dataset (reference estimate on development dataset 1) | 0 | 0 | 9 |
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

The independent comparator passes all 27 checks with a model of the level that the reference does not
use, so the tolerances admit correct methods other than the reference. Every control that skips a crux
fails on the real hidden sets:
- jittered polled times fail the matrix on hidden_1, hidden_2, hidden_4 and hidden_6, and the fractions
  on hidden_1 and hidden_5;
- re-drawn (interval-averaged) times fail the same four matrices and hidden_1's fractions;
- poll or mid-interval times fail every set;
- the smoother fails all six sets at every width (14–17 failed checks).

No control left a `reward.json`.

**Runs** (2026-10-20, the verifier as uploaded). All 26 controls above were graded on the verifier as
uploaded, in two parallel streams; `symlink_truth` was graded from WSL, because Windows cannot create the
link. The reference took 364 s for all six hidden sets together (2 CPUs, 4096 MB, the other stream
running alongside); the slowest single run was well under the 600-s limit. Other checks:
- **Exit-path isolation** passed on every path (ok, crash, no output, invalid JSON, timeout): no live
  runner process, file or IPC object was left, and output was used only on exit 0
  (`isolation_check.txt`).
- **Offline probe.** `test_graded_offline` and `test_package_allowlist` also pass in a verifier
  container with working internet (pypi.org reachable).
- **Offline oracle check.** The agent image builds and contains no tests, solution, ground truth or
  hidden data, `/root/estimator` starts empty, and `solve.sh` runs to completion with `--network none`
  (116 s for the three development sets).

**Harbor** (0.24, local Docker): oracle reward 1.0 with no exception (7 min 12 s including `solve.sh`); nop agent reward 0.0.

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never see
`solution/`):
- the calibration rows and table (`calibration_runs.jsonl`, `calibration_table.txt`);
- the independent comparator (`mmpp_comparator.py`);
- every control's verifier result (`control_results.json`);
- the run records (`runs.txt`);
- the exit-path isolation check (`isolation_check.py`, `isolation_check.txt`).
