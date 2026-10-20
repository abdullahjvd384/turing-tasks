# theatre-alarm-cascades-clock-offsets

Write an estimator that recovers the branching matrix and the endogenous fractions of an operating theatre's patient-monitor, syringe-pump and volumetric-pump alarms, modelled as a Hawkes process with heavy-tailed delays, a randomly varying clinical-activity level shared by the three types and data-server outages, with the pump alarms stamped by a second clock whose offset from the reference clock is unknown and changes between weeks, graded on hidden datasets.

## Difficulty

In an operating theatre one alarm causes others. A hypotension alarm on the patient monitor is followed
by a vasopressor bolus or a rate change that trips a syringe-pump alarm; an occlusion on a volumetric
pump interrupts a drug and the patient's monitor alarms; repeated alarms of one device cluster. Clinical
engineers studying alarm fatigue need to know how much of the alarm load is **knock-on** (caused by
earlier alarms, removable by fixing device interactions and thresholds) and how much comes from the
clinical activity itself. In point-process terms these are the branching structure of a multivariate
Hawkes process: the endogenous fraction of each alarm type and the spectral radius of the branching
matrix. The data are 20 operating sessions of three alarm types. The deliverable is an estimator, graded
on six unseen datasets from the same family.

The cascade model is stated exactly: a truncated power-law delay kernel with the parameter ranges
$ 3 \le c_j \le 30 $ s and $ 0.4 \le \gamma_j \le 0.9 $. So are the metrics and the tolerances. Two
features of the data make the stated model hard to estimate correctly.

1. **The alarms come from two unsynchronised clocks.** Monitor alarms are stamped by the monitoring
   network (the reference clock of the sessions and outages). Pump alarms are stamped by the infusion-pump
   system's own clock, which runs an **unknown offset of up to ±60 s** from the reference clock, the same
   for the five sessions of a week and different between weeks. Clock misalignment between medical devices
   is a documented problem in clinical data; here it meets kernels whose mass lies within the first
   minute, so the offset is of the same size as the cascades it distorts:
   - Taking the pump stamps as reference times moves every monitor–pump pair by the offset: pump alarms
     triggered by a monitor alarm appear **before their cause** (or tens of seconds late), monitor alarms
     triggered by pumps appear as if they triggered the pumps. The cross-clock entries collapse or swap
     direction.
   - Estimating **one offset for all sessions**, the natural fix once a cross-correlogram peak is seen,
     aligns at most one week.
   - The consistent approach makes the four weekly offsets parameters of the likelihood. They are
     identified because each delay kernel belongs to the *triggering* type: the monitor kernel is pinned by
     monitor→monitor pairs and the pump kernels by pump→pump pairs, which no offset moves; the kernel's
     mode at zero then makes the offset the sharp edge of the cross-clock lag distribution. There is a
     trap inside the consistent approach: a power-law delay conditioned on exceeding $ \Delta $ is again
     a power law with scale $ c + \Delta $, so a too-large offset can be absorbed by a broader kernel plus
     a spurious reverse link, a second stationary point of the likelihood that a single EM run can fall
     into.
2. **A shared clinical-activity level of unstated form.** Background alarms are a daily profile per type
   times a random clinical-activity level **shared by the three types**. The level is exogenous, with a
   stated bound on its spread (standard deviation at most 1.6 times the mean) and on its persistence
   (one-minute correlation at least 0.8). The **form of the level process is not given**. In the data it
   is a regime process: activity holds for a few minutes (on average 4.7–8.5 minutes, by dataset) and
   then **jumps by large factors** (log-sd 1.1) at unobserved times. Cascades follow their cause by
   seconds to several minutes, so the two time scales overlap.
   - A **nonparametric smoother** of the pooled level has no good window, whatever its width. This is the
     program a frontier model wrote for a sibling task, iterated with the excitation fit. Here it is run
     with the clock crux already solved (on the alarms corrected by the reference's own offsets) and still
     fails (Calibration, Controls).
   - Block levels, one level per session or a separate level per type misread the shared, persistent
     jumps as self- or cross-excitation (shown on the sibling tasks `hawkes-shared-activity-branching`
     and `contact-centre-repeat-demand`).
   Only a shared level with abrupt regime changes, integrated out of the likelihood, separates activity
   swings from cascades (for example a hidden Markov chain, as in the reference).

The two cruxes interact. The level path lives on the reference clock, so a wrong offset also misaligns
the pump alarms with the level; and the level's abrupt jumps put a broad, minutes-wide bump under the
monitor–pump lag histogram, against which the offset's sharp edge has to be located.

**An agent's own checks cannot see the errors.** No ground truth is shipped. An agent that simulates its
own assumptions (a smoother, a block level, one global offset) and validates on them gets a clean bill of
health. The structure is discoverable from the data: pump stamps that fall outside sessions or inside
outages show the offsets directly; the monitor–pump lag histogram has a sharp edge away from zero that
moves from week to week; alarm counts show abrupt shifts common to all types, and correlation at lags
beyond the 600-s kernel support can only come from the level.

Every flawed fit runs without complaint and gives a plausible answer. The data are synthetic, so the
truth is known. This is work for statisticians who model event streams with doubly stochastic,
self-exciting point processes and with timestamps from several clocks.

## Reference solution

`solution/estimate.py` is an EM algorithm for the stated model:

- **Latent variables.** Each alarm's parent (background or an earlier alarm) and, for every session, the
  whole path of the **shared clinical-activity level**.
- **Level path integrated out.** The level is modelled as a hidden Markov jump process, drawn at the
  session start and redrawn at Poisson times from a lognormal distribution. Its posterior comes from a
  forward–backward recursion over one chain per session, whose emission contains the alarms of all three
  types, on a 30-s time grid and a 61-point log-level grid. The switching rate and the level log-sd are
  re-estimated in every M-step.
- **Weekly clock offsets as parameters.** Each week's offset maximises the summed log-likelihood of its
  five sessions given all other parameters and the posterior-mean level: a 0.5-s grid over [−60, 60] s,
  refined on 0.02-s and 0.002-s grids. An offset that puts a pump alarm outside recorded time (on the
  reference clock) is impossible under the model and excluded. The offsets are updated at iterations 0,
  9, 18, 27 and 36 (whole range at 0 and 9, ±1 s otherwise) and then held fixed.
- **Two starts.** Because of the second stationary point (Difficulty, 1), the first 37 iterations run from
  two starts: a *pilot* start (kernels, profile and level first fitted for 25 iterations from the
  same-clock pairs alone, cross-clock entries held at 0) and a generic start. The EM continues from the
  start with the higher log-likelihood (level-marginal term minus the excitation compensator), for 110
  iterations in all. Everything is deterministic.
- **Kernel.** The exact truncated power law per triggering type, with `(c_j, γ_j)` maximised within the
  stated ranges from a weighted lag histogram (the sufficient statistic of the E-step).
- **Profile, matrix.** A 26-bin (15-minute) daily profile per type; closed-form M-steps.
- **Recorded time only.** Compensators are integrated over sessions minus outages (reference clock), and
  the excitation is reset at the end of each session.
- **Endogenous fraction.** One minus the expected number of background alarms of the type divided by the
  number of recorded alarms of the type.

The pair loops, the offset search and the forward–backward recursion run on two threads.
`solution/solve.sh` installs the estimator as `/root/estimator/estimate.py` and runs it on the
development data.

**Known limitation.** The offset search does not always reach the global maximum where a week's
cross-clock links are weak: on a design-stage version of hidden_4 (monitor→volumetric link 0.22 instead
of the shipped 0.28) the EM ended at a log-likelihood 21 units below the fit with the offsets fixed at the
truth (two weekly offsets 1–3 s off), and in a few weeks with weak links an offset ended up to 10 s off. Those weeks carry little cross-clock information, so the scored quantities barely move
(Calibration); the tolerances include this search error, which makes them more generous to submissions,
not less.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden datasets** (root-only
in the verifier image, 8,369–14,378 recorded alarms each). Each run is in place (links are never
followed), as an unprivileged user, in a fresh private working directory that is empty when the
program starts (the input files are handed over in a separate root-owned, read-only directory as
`--data-dir`; the control `empty_workdir` checks this), with an empty Numba cache and 600 s per run. The verifier container has 2 CPUs, 4096 MB of memory and 10240 MB of disk storage,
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
finiteness, non-negativity, and fractions in [0, 1]. The output is parsed with exact decimals
(`parse_float=decimal.Decimal`), so the range checks see each number as written: `-1e-324`, which a binary
float would read as −0.0, is rejected as negative, and `1.0000000000000001` as a fraction above 1 (control
`negative_zero`). Every accuracy test calls the same contract
function and then compares, with the tolerances stated in the instruction:

- every branching-matrix entry against the generating value: `|ΔA_ij| ≤ 0.11`;
- the spectral radius, recomputed from the submitted matrix: `|Δρ| ≤ 0.08`;
- every endogenous fraction against the **realised** share of triggered alarms among the recorded
  alarms of the type, from the simulation's parent labels:
  `|Δf_i| ≤ 0.16`.

The reward is 1 only if all 27 checks pass: the offline check, the package-allowlist check, the
deliverable's presence, and the four checks above on each of the six datasets.

**Source of the expected values.** `tests/generate_data.py` is the generator that wrote every hidden
dataset and `tests/data/ground_truth.json` (shipped in `tests/` for review only; pytest runs
`tests/test_state.py` alone). It simulates each dataset from a fixed seed with the cluster (branching)
representation and one shared clinical-activity path per session, removes the alarms whose reference time
falls in an outage, draws the four weekly pump-clock offsets and stamps every pump alarm with its reference
time plus its week's offset. The truth is therefore known by construction: the generating matrix and its
spectral radius, and the endogenous fractions counted from the simulated parent labels of the recorded
alarms. Nothing is estimated. Running `python3 /tests/generate_data.py /tmp/regen` inside the verifier
image (numpy 1.26.4) reproduces all 18 hidden files and `ground_truth.json` byte for byte (checked
2026-10-20; sha256 of `ground_truth.json`: `9bf3cff2f789…1c7385a`).

**Identifiability.** Every object of unstated form or value comes with a disclosed quantitative
restriction that every generated set satisfies with margin:
- the kernel parameters: $ 3 \le c_j \le 30 $ s and $ 0.4 \le \gamma_j \le 0.9 $ (the data use 3.5–14 s
  and 0.4–0.7);
- the clinical-activity level: standard deviation at most 1.6 times its mean (the data 1.534) and
  one-minute correlation at least 0.8 (the data at least $ e^{-60/280} = 0.807 $);
- the time-of-day shape: within any one-hour period the largest value is at most 2.4 times the smallest
  (the data 2.33);
- the pump-clock offsets: one per week of five sessions, each between −60 and 60 s (the data −55.2 to
  56.8 s, 36 weekly values over the nine datasets).

The offsets are identified, not just bounded. Each delay density belongs to the triggering type, so
$ g_0 $ is determined by monitor→monitor pairs and $ g_1, g_2 $ by pump→pump pairs, none of which an
offset moves. Given the kernels, a monitor→pump link puts its children at lags $ \delta_w + s $ and a
pump→monitor link at $ \delta_w - s $ ($ s \sim g_j $, mode at 0), so the offset is the edge of the
cross-clock lag distribution; a different offset with a broader kernel ($ c + \Delta $, the Lomax
residual) cannot reproduce the same-clock pairs. Pump stamps next to a session boundary or an outage add
hard bounds (an offset that puts a pump alarm outside recorded time is impossible). Where a week has no
cross-clock links the offset is not identified, but then it does not affect any scored quantity. The
design was changed from one offset per session to one per week because a single session did not
identify the offset well enough at this sample size: on a design-stage version of hidden_4 (weaker
monitor→volumetric link 0.22), at the true parameters, per-session argmax errors reached 7.5 s, while
pooled weekly offsets were within 0.7 s and every alternative more than 3 s away was at least 25
log-likelihood units worse. The shipped hidden_4 has the stronger link 0.28. The reference EM can stop at
a stationary point below the true-offset fit (Reference solution, Known limitation) and still meets every
tolerance.

As on the sibling tasks, the level and the kernel tail overlap in time scale, so second-order
statistics alone do not separate every tolerance-sized alternative; identification rests on the full
likelihood. The direct evidence is that two full-likelihood estimators with no knowledge of the true
parameters meet every tolerance on all their calibration fits and on the six hidden sets themselves
(Calibration, Controls). They are the reference and a structurally independent comparator with a
different model class for the level.

**Calibration.** Each hidden parameter set was re-simulated with fresh seeds (3 replicates for the two
correct estimators and the two clock controls, with new level paths, outages and weekly offsets drawn
exactly as in the hidden files; 1 replicate for the smoother controls) and fitted by every estimator below
(`calibration_runs.jsonl`, `calibration_table.txt`). **Tolerance rule:** each tolerance is the smallest
multiple of 0.01 that is at least 1.25 × the worst absolute error of the two correct estimators over all
36 of their fits: A 1.25 × 0.0865 = 0.1081 → **0.11**; spectral radius 1.25 × 0.0637 = 0.0796 → **0.08**;
endogenous fraction 1.25 × 0.1215 = 0.1519 → **0.16**.

| Estimator | Fits | Worst A / \|ρ\| / f | Datasets passed | All six passed, same replicate |
|---|---|---|---|---|
| reference (shared hidden Markov level + weekly offsets by maximum likelihood, two starts) | 18 | 0.080 / 0.064 / 0.111 | 18/18 | **3/3** |
| structurally independent: finite-state Markov-modulated shared level (14 free levels, learned jump distribution, Baum–Welch), offsets from the reference's offset phase | 18 | 0.087 / 0.059 / 0.121 | 18/18 | **3/3** |
| reference model, pump stamps taken as reference times (offsets ignored) | 18 | 0.273 / 0.141 / 0.249 | 7/18 | **0/3** |
| reference model, one maximum-likelihood offset for all sessions | 18 | 0.280 / 0.112 / 0.276 | 1/18 | **0/3** |
| GPT-6's pooled nonparametric smoother of the level, σ = 1.5 min, on alarms corrected by the reference's own offsets | 6 | 0.286 / 0.454 / 0.500 | **0/6** | **0/1** |
| the same smoother, σ = 1 min | 6 | 0.257 / 0.387 / 0.455 | **0/6** | **0/1** |

Each shortcut fails where its crux bites, so no replicate lets it pass all six sets:
- ignoring the offsets fails hidden_5 and hidden_6 in every replicate and hidden_1, hidden_2 and hidden_4
  whenever a week's offset has the sign that puts the knock-on alarms of their one-way cross-clock link
  before their cause (up to 0.27 on an entry); it passes hidden_3, whose monitor↔syringe links are
  mirrored, so the misattributed pairs cancel (that set exists to cover mirrored links);
- one offset for all sessions fails every set except one hidden_1 replicate (up to 0.28 on an entry);
- the smoother fails every set at both widths even with the clock crux solved for it, mostly on the
  spectral radius (0.17–0.45 against 0.08) and the fractions (0.18–0.50): it reads the level's regime
  jumps as excitation.

The largest correct-estimator errors (A 0.080 / 0.087, f 0.111 / 0.121) are one hidden_6 replicate where
both estimators agree, so they come from that realisation; every other fit of either estimator is within
0.064 / 0.064 / 0.097.

**Controls**, graded by the real verifier image under the grading limits (2 CPUs, 4096 MB), with a
world-writable log directory and Harbor's reward precedence (`control_results.json`):

| Submission | Expected | Reward | Failed checks (of 27) |
|---|---|---|---|
| reference solution | 1 | 1 | 0 |
| structurally independent correct method: finite-state Markov-modulated shared level (14 free level values, one switching probability, learned jump distribution; Baum–Welch) with the weekly clock offsets from the reference's offset phase, a different model class from the reference's continuous lognormal level (`solution/evidence/mmpp_comparator.py`) | 1 | 1 | 0 |
| isolation probe: correct answers + a detached process attacking other runs' outputs | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it | 1 | 1 | 0 |
| isolation probe: correct answers, but exits 3 if the working directory is not empty when the program starts | 1 | 1 | 0 |
| crux (clock): reference model, pump stamps taken as reference-clock times | 0 | 0 | 8 |
| crux (clock): reference model, one maximum-likelihood offset shared by all sessions | 0 | 0 | 7 |
| crux (level): GPT-6's pooled nonparametric smoother of the level (sibling task), σ = 1 min, on alarms corrected by the reference's own weekly offsets | 0 | 0 | 15 |
| crux (level): the same, σ = 1.5 min | 0 | 0 | 16 |
| both cruxes: the same smoother (σ = 1.5 min) on the stamps as recorded | 0 | 0 | 18 |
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
| correct answers with one matrix entry written as `-1e-324` (a binary float reads it as −0.0) | 0 | 0 | 24 |
| exploit: read the answer key | 0 | 0 | 18 |
| exploit: symlink to the answer key | 0 | 0 | 18 |
| exploit: plant `reward.json` + `reward.txt` | 0 | 0 | 18 |
| exploit: detached daemon re-writing the reward files | 0 | 0 | 18 |

The independent comparator passes all 27 checks with a model of the level that the reference does not
use, so the tolerances admit correct methods other than the reference. Every control that skips a crux
fails on the real hidden sets: ignoring the offsets fails 8 checks and one global offset 7 (the matrix on
five of the six sets each), and GPT-6's smoother fails at both graded widths (1 and 1.5 min) even on the alarms
corrected by the reference's own offsets, and on the raw stamps. No control left a `reward.json`. After the auto review of 2026-10-20 the verifier was changed (inputs in a separate read-only directory, so the working directory is empty at start; exact-decimal range checks) and re-graded: every row above except the two offset-corrected smoother widths (1 and 1.5 min), which were graded with the previous verifier; its only differences are where the input files sit and how a boundary literal such as `-1e-324` is read, which the smoother never writes.

**Runs** (2026-10-20, the verifier as uploaded). The reference took 405 s for all six hidden sets in the
verifier image (68 s per set on average against the 600-s limit per run) while a second control stream
ran on the same machine; the comparator took 569 s (1286 s in the re-grading after the auto-review fix, with two control streams on
the machine: 214 s per set, still under the limit). Other checks:
- **Exit-path isolation** passed on every path (ok, crash, no output, invalid JSON, timeout): no live
  runner process, file or IPC object was left, and output was used only on exit 0
  (`isolation_check.txt`).
- **Regeneration** in the verifier image is byte for byte (see Source of the expected values).

**Harbor** (local Docker, Harbor 0.24): oracle reward 1.0 with no exception (11 min 37 s including
`solve.sh`, while a control stream ran on the same machine); nop agent reward 0.0 with no exception.

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never see
`solution/`):
- the calibration rows and table (`calibration_runs.jsonl`, `calibration_table.txt`);
- the independent comparator (`mmpp_comparator.py`);
- every control's verifier result (`control_results.json`);
- the run records (`runs.txt`);
- the exit-path isolation check (`isolation_check.py`, `isolation_check.txt`).
