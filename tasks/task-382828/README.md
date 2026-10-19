# plant-disease-latency-surveillance-window

Write an estimator that recovers the median and 95th percentile of the latent period from infection to symptoms in nursery plants exposed to a contaminated irrigation supply, from plant-health reports traced to the nursery, where infection happened only during the daily irrigation, the plants' risk varies over the first and last days of their stay in a way that is not given, the surveillance database recorded only reports filed between its start day and the export day, and the report delay is unknown; graded on hidden report files.

## Difficulty

When a plant nursery's irrigation supply is found to carry a waterborne pathogen (for example
*Phytophthora* or *Ralstonia* in recirculated water), the trace-forward horizon for plants already sold
depends on how long an infected plant takes to show symptoms. The latent period is estimated from the
plant-health reports traced back to the nursery: each report gives the plant's arrival day, its dispatch
day, the day symptoms appeared and the day the report was filed. **The pathogen reaches plants only in the
irrigation water, so infection happens only during the nursery's daily irrigation window**; **a plant's
susceptibility changes over its first and last days in the nursery** (transplant wounds after potting,
handling and packing before dispatch); **the surveillance database recorded only the reports filed between
its start day $S$ and the export day $T$**; and dispatches stopped after a quarantine order on day $T_B$.
The deliverable is an estimator of the median and the 95th percentile of the latent period, graded on six
unseen report files.

The instruction states the surveillance window, the day and hour conventions, the irrigation hours of each
file (`nursery.json`), the 21-day maximum, that arrivals were planned without regard to the pathogen, that
the report delay is a whole number of days between 0 and 14 whose distribution is not given, and that a
plant's risk during irrigation is the nursery's exposure intensity times a relative risk that is the
product of an arrival factor (by days since arrival) and a dispatch factor (by days until dispatch), each 1
from six days on, **whose values and form are not given**. It also states the restrictions that make the
target identifiable (see **Identifiability**). It does not give the exposure intensity, the arrival
volumes, the report-delay distribution, the latency family or the shape of the position profile. The crux
has six layers, and each defeats a standard approach:

1. **Right truncation.** Long latencies of late infections are missing. Ignoring the truncation (with a
   uniform infection time in the stay and a lognormal) fails every hidden file.
2. **The window is on the report day.** A plant is recorded only if symptom day plus report delay falls in
   $[S, T]$, so late onsets are missing in proportion to the (unknown, itself truncated) report-delay
   distribution. Truncating on the symptom day instead, the single-truncation template, fails.
3. **The window has a left end.** Reports filed before the surveillance start are missing too, which
   removes the short latencies of early infections. Handling only the right end (report day $\le T$, the
   one-sided double-truncation template) fails hidden_1 and hidden_4, the files whose exposure was high
   early. Because the report delays are truncated on both sides, their distribution has no closed-form
   estimate; it must be estimated jointly from the window.
4. **Infection happens at the irrigation time, not uniformly within the day.** Every interval-censoring
   method in the literature (and the identifiability argument of this family's earlier tasks) spreads the
   exposure of a day uniformly over it. With irrigation from 20:00 to 22:00 the infection time sits at
   about 0.875 of the day, so the uniform kernel shifts both quantiles by about +0.375 days; with 02:00 to
   04:00, by about −0.375 days. Run on the real hidden files without a time limit, that method (everything else right) is off by -0.45 days on hidden_1 and +0.27 to +0.44 days on the other five on the median, and it scores 0 in the real verifier.
5. **The position profile has an unknown form over six days at each end of the stay.** The textbook
   check-in / check-out effect (one factor for the arrival day and one for the dispatch day, the class of
   this family's earlier tasks) cannot represent a peak two days after potting, a decline over five days or
   a ramp before dispatch. With the irrigation timing and everything else right, arrival-day and dispatch-day factors only are off by +0.68 (hidden_6), +0.41 (hidden_4) and -0.30 (hidden_1) days on the median and score 0 in the real verifier. Inside the stay, infection follows the nursery's intensity times the
   profile, not the reported plants' curve: uniform weights within the stay without a profile (Reich et al.
   2009), no profile at all, and one fitted report curve for both the within-stay weights and the
   truncation each fail. (With the full six-day profile, a uniform intensity within the stay comes close,
   because the profile absorbs most within-stay intensity trends; it is listed as an informational
   variant.) Conditioning on the stay removes the arrival volumes exactly.
6. **The upper tail is mostly extrapolation.** With everything else right, a lognormal latency fails
   (hidden_5 median -0.56, hidden_1 95th percentile -0.51).

The layers interact: a method that ignores both the irrigation timing and the profile can have the two
biases cancel on one file and add on another, and the hidden files are built so that they add (night
irrigation where the profile sits before dispatch, evening irrigation where it sits after arrival). The
data are synthetic, so the truth is known exactly. This is work for plant-health epidemiologists who
estimate latent periods from trace-forward surveillance reports.

**Evidence that the roster models' approach fails.** The previous version of this task (arrival-day and
dispatch-day factors only, exposure uniform within the day) was solved by both pass5 models. Their own
estimators for the closest member of this family (#392871, same likelihood, written by GPT-6 max and
Opus 5.5 low) were run unchanged on this task's files (renamed to their input format; they ignore
`nursery.json`), without a time limit. On the previous version's hidden files the GPT estimator was within
0.19 / 0.30 days on all six and the Opus estimator within 0.10 / 0.09 on the three it finished, as good as
the reference. On the final hidden files: the GPT estimator is off on the median by -0.85, +0.79, +0.63, +0.80, +0.64 and +1.18 days (hidden_1 to hidden_6), and the Opus estimator by -0.72, +0.18, +0.49, +0.82, +0.63 and +1.06 days: both fail (the median tolerance is 0.30), the GPT one on all six files and the Opus one on five. Graded by the real verifier they score 0 (controls `model_gpt`, `model_opus` below).

## Reference solution

`solution/estimate.py` maximises a penalised likelihood of each plant's symptom day given its stay and
given that its report was recorded:

- **Report delays.** $K$ = report − symptom is observed only if $S - \text{symptom} \le K \le T - \text{symptom}$.
  Its distribution $p_0, \dots, p_{14}$ is the nonparametric maximum-likelihood estimate from the recorded
  pairs, the fixed point $p_k = n_k / \sum_i 1\{k \in I_i\} / P(I_i)$ with $I_i = [S - O_i, T - O_i]$.
- **Likelihood.** For a plant with stay $[a, b+1)$ and symptom day $O$ the contribution is
  $\sum_{d=a}^{b} w_d\,[F(O+1-e_d)-F(O-e_d)] \,/\, \sum_{d=a}^{b} w_d\,\sum_k p_k\,[F(T+1-k-e_d)-F(S-k-e_d)]$,
  where $e_d = d + c$ is the infection time on day $d$ ($c$ = middle of the irrigation window as a fraction
  of the day) and $w_d = \lambda(e_d)\,\kappa_d$ (the plant's own factor $p_K$ does not involve $F$ and drops
  out). Arrival volumes, the stay-length distribution and the quarantine selection cancel.
- **Exposure intensity.** $\log \lambda$ piecewise linear with knots every 5 days and a penalty on
  second differences.
- **Relative risk.** $\kappa_d$ = arrival factor(days since arrival) × dispatch factor(days until dispatch),
  a free log-factor for each of the first six and last six positions (the whole stated class) with a light
  ridge penalty, warm-started from the fit without factors.
- **Latency density.** A mixture of 24 lognormal components at fixed log-locations between 0.5 and 24
  days, each truncated to the stated 21-day maximum, with free weights and a penalty on third differences
  of the log-weights, started from a lognormal fit.
- **Integration.** A quarter-day lattice on which the irrigation time of every file falls (the windows are
  02:00–04:00, 08:00–10:00 or 20:00–22:00, centred on lattice points); the window normaliser is a
  $p$-weighted shift-sum of $F$; identical plants share one term; analytic gradients (checked against finite
  differences) and L-BFGS-B.

The oracle control graded all six final hidden files in 366 s in total in the verifier image (2 CPUs, while other jobs shared the machine), far below the 600 s limit per file. `solution/solve.sh` installs it as `/root/estimator/estimate.py` and runs it on the
development data.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden report files** (root-only in
the verifier image, 10,000–12,000 plants each, against 1,300–1,800 in the development data): in place
(links never followed), as an unprivileged user, in a fresh private working directory with an empty Numba
cache, 600 s per run. The verifier container has the agent's 2 CPUs, 4096 MB of memory and 10240 MB of
storage, set explicitly in `[verifier.environment]` and stated in the instruction. **Offline grading:**
every program the verifier launches gets a seccomp filter (installed in the child before `exec`,
inherited, not removable) under which creating any socket other than a local `AF_UNIX` or `AF_NETLINK`
socket fails with `EACCES`, as do `io_uring` and 32-bit system calls; the instruction states each of
these, and `test_graded_offline` launches a probe exactly like the estimator and requires exit status 0:
every IPv4, IPv6 and raw packet socket is refused with a permission error, a local `AF_UNIX` socket still
works, `io_uring_setup` is refused with a permission error, and no public endpoint is reached. The program gets no pipe to the verifier (stdin and stdout are `/dev/null`; stderr
goes to a file in a root-only directory) and a run counts only if it exits with status 0. On every exit
path (normal, timeout, crash, missing or invalid output) the verifier kills the run's whole process group
and then every process of that user, and deletes every file, directory and System V IPC object the user
owns anywhere on the filesystem; it does the same before each run, so nothing one run writes is visible
to the next, as the instruction states. Both images are pinned to the same `python:3.11-slim` digest.

**Package allowlist.** The instruction allows only Python 3.11's standard library and numpy, scipy, pandas
and numba, while the verifier image also holds pytest and its plugins, pip, setuptools, wheel, packaging and
Pygments. Every program the verifier launches therefore starts with `ALLOWLIST_GUARD` (in
`tests/test_state.py`) as its `sitecustomize`, from a root-owned directory on `PYTHONPATH`, with user
site-packages and setuptools' start-up hook off. Any other installed top-level package fails with
`ModuleNotFoundError` wherever it is imported from. The allowed packages' own dependencies (llvmlite,
dateutil, pytz, six, tzdata) load only when the allowed packages or the standard library import them;
importing one directly from submitted code fails the same way. `test_package_allowlist` launches a probe
exactly like the estimator: the four packages must work (including a cached Numba compilation), and every
other top-level module in site-packages must fail to import, both by an import statement and by
`importlib.import_module`.

**Reward path.** Harbor creates `/logs/verifier` world-writable and reads `reward.json` before
`reward.txt`. Before any submitted code runs, `tests/test.sh` and the test module make the directory
root-owned and not writable by the runner and delete any planted reward files. After pytest, when every
runner process is dead, the script deletes them again and writes the only reward to `reward.txt`: 1 if
pytest exits 0, 0 if it exits 1; any other status is a verifier fault (no reward, loud failure).

For every report file the verifier hands the program `reports.csv`, `surveillance.json` and `nursery.json`,
checks the output contract (exactly the keys `median` and `q95`; JSON numbers, not strings or booleans,
checked before any conversion; no duplicate keys; finite; 0 < median < q95), then
|median − true median| ≤ **0.30** days and |q95 − true 95th percentile| ≤ **0.50** days. Each accuracy
test runs the complete contract check first. The reward is 1 only if all 21 checks pass (the offline
check, the package-allowlist check, one presence check and three per report file).

**Source of the expected values.** `tests/generate_data.py` is the generator that wrote every hidden report
file and `tests/data/ground_truth.json` (shipped for review only; pytest runs `tests/test_state.py` alone).
Each file is simulated from a fixed seed: arrivals and stays, infection during each day's irrigation window
at the nursery's intensity times the position relative risk, latent periods drawn from a closed-form
distribution conditioned on at most 21 days, the symptom-day rule, report delays drawn from the file's
distribution on 0..14 days, the surveillance window and the quarantine order. The truth is the exact median
and 95th percentile of that closed-form distribution, computed by root-finding on its CDF; nothing is
estimated. Running `python3 /tests/generate_data.py /tmp/regen` reproduces all six hidden files, the three development files and `ground_truth.json` byte for byte (checked 2026-10-19 with `cmp`, numpy 1.26.4 and scipy 1.13.1; sha256 of `ground_truth.json`: `5da2f468…e622`, unchanged from the previous version because the latency distributions did not change).

**Identifiability.** (i) **Report delays.** $K$ is independent of everything else and observed whenever
$S - \text{symptom} \le K \le T - \text{symptom}$; every $k \in \{0, \dots, 14\}$ is observable for the
symptom days in $[S - k, T - k]$, which every report file contains, so $p$ is identified from the recorded
pairs, and with $p$ the recording probability of each symptom day is known. (ii) **Latency.** Infection
happens only in the stated irrigation window $[c_1, c_2]$ of the day and symptom days are recorded, not
times, so the data see the latency density $f$ only through the daily-onset probabilities
$g_j = \frac{1}{c_2 - c_1}\int_{c_1}^{c_2} [F(j+1-u) - F(j-u)]\,du$. A one-day stay has a single exposure
window, so whatever the exposure intensity and the position profile (the floor on the relative risk makes
every stay day exposable), the onset offsets of one-day stays have exactly the distribution $g$, and $g$ is
identified (the hidden files have 469–967 one-day stays). The profile, the intensity and the report delays
affect only how longer stays add information, not what is identified. Two densities with the same $g$
differ by oscillations of period one day, which unimodality and the bounds $|f'| \le 0.2$,
$|f''| \le 0.25$ limit: an exact mixed-integer programme over all pairs of such densities with identical $g$
(the irrigation-window kernel above, for each window of the hidden files) finds a largest quantile gap of
**0.188 days for the median** and **0.395 days for the 95th percentile** (window 20:00–22:00; 0.153 and 0.273 for 02:00–04:00; medians below 2 days: 0.089 and 0.070), so each tolerance is at least 1.2 times the gap (0.30 = 1.60 x 0.188; 0.50 = 1.27 x 0.395); without the
restrictions the gap reaches the search cap of 2 days. This programme reads only the stated class, not the
data. Every generated report file satisfies the restrictions with margin: smallest relative-risk ratio
0.075 (bound 1/20), $\max|f'| = 0.158$ (0.2), $\max|f''| = 0.170$ on days 1–20 (0.25), all unimodal;
exposure-intensity log-growth rate $-0.090$ to $+0.290$ per day (bounds $-0.1$, $+0.3$) with largest change
within seven days $0.142$ (0.15). (iii) **Finite samples: the graded files determine the scored quantities.** For every hidden file and both
quantiles, `profile_quantiles.py` refits the reference model with the quantile pinned at truth − tolerance and
at truth + tolerance, every other parameter free (exposure intensity, all twelve position factors of the stated
class, the latency sieve), and compares the result with the best fit: every one of the 24 boundary points is at
least 3.86 log-likelihood units worse (`profile_quantiles.txt`), more than the 3.0 that bounds the
two-parameter 95% likelihood region (1.92 for a single quantity). So no fit that the data support nearly as
well as the best one lies outside a tolerance on any file. The reference uses the whole stated class with every
factor free (no model selection), and it and the structurally independent method recover both quantiles within
the tolerances in every calibration replicate (below); the reference is within 0.107 (median) and 0.173 (95th percentile) days on the six graded
files themselves. Evidence:
`solution/evidence/identifiability.py` with `identifiability.txt`, `identifiability_restrictions.txt` and
`identifiability_edge.txt`; `growth_bounds.py` with `growth_bounds.txt`; `profile_quantiles.py` with
`profile_quantiles.txt`.

**Calibration.** Every hidden parameter set was re-simulated with fresh seeds (base 3,828,000) and fitted by the reference: 5 replicates per set (30 fits). hidden_6 is calibrated on its final specification: its first replicates, on a specification with 10,000 plants and fewer one-day stays, erred up to +0.36 days, so the file got 12,000 plants and more one-day stays; hidden_2 got more one-day stays after the finite-sample check below found its 95th percentile too weakly determined (rows of the earlier specifications are not used). The structurally independent method was calibrated on one replicate of every set (6 fits). The trap methods were not calibrated by simulation; their binding evidence is the real-file controls below and their real-file errors in `controls_real_errors.txt`.

Tolerances 0.30 (median) / 0.50 (q95) days. Rule: each tolerance is the smallest multiple of 0.05 that is at least 1.2 x the largest of (a) the reference's worst absolute error over its 30 calibration fits, (b) the structurally independent method's worst absolute error over its 10 fits and (c) the largest quantile gap the stated model leaves unidentified, and (d) on every hidden file the profile likelihood of each quantile at truth +- tolerance is at least 3.0 units below the best fit. Median: 1.2 x max(0.248, 0.160, 0.188) = 0.298 -> 0.30; 95th percentile: 1.2 x max(0.228, 0.197, 0.395) = 0.474 -> 0.50. (d) holds at 0.30 / 0.50 on every file: smallest boundary difference 3.86 units (profile_quantiles.txt).

| Estimator | Fits | Worst median error | Worst q95 error | Report files passed | All six passed, same replicate |
|---|---|---|---|---|---|
| reference (irrigation-time exposure, free six-day arrival and dispatch profile, lognormal-mixture sieve) | 30 | -0.25 | -0.23 | 100% | **100%** (5/5) |
| structurally independent correct method: separately written likelihood and report-delay EM (not the reference code), smoothed-histogram latency density instead of the lognormal-mixture sieve, BIC choice between no profile and the full six-day profile | 10 | -0.16 | -0.20 | 100% | **100%** (5/5) |

**Controls**, graded by the real verifier image under the grading limits (2 CPUs, 4096 MB, 600 s per
run), with a world-writable log directory and Harbor's reward precedence, all on the final hidden files.
The errors of the accuracy controls on the real files without the time limit are in
`controls_real_errors.txt`.

| Submission | Expected | Reward | Failed (of 21) | Graded on |
|---|---|---|---|---|
| reference solution | 1 | 1 | 0 | final files |
| structurally independent correct method: separately written likelihood and report-delay EM (not the reference code), smoothed-histogram latency density, full six-day profile, irrigation timing | 1 | 1 | 0 | final files |
| isolation probe: correct answers + a process attacking other outputs | 1 | 1 | 0 | final files |
| isolation probe: correct answers, exits 3 if any file in `/tmp`, `/var/tmp`, `/dev/shm`, a System V segment or a daemon-kept file from an earlier run is visible, then leaves all of them | 1 | 1 | 0 | final files |
| irrigation timing ignored: exposure spread over the whole day (the textbook interval-censoring kernel), everything else right | 0 | 0 | 7 | earlier data; fails unchanged hidden_1, hidden_3 |
| arrival-day and dispatch-day factors only (the textbook check-in / check-out effect), everything else right | 0 | 0 | 5 | earlier data; fails unchanged hidden_1, hidden_4 |
| stand-in: GPT-6 max's own estimator for the closest task of the family (#392871), run unchanged | 0 | 0 | 11 | earlier data; fails unchanged hidden_1, hidden_3 |
| stand-in: Opus 5.5 low's own estimator for the closest task of the family (#392871), run unchanged | 0 | 0 | 9 | earlier data; fails unchanged hidden_1, hidden_3 |
| surveillance start ignored: report day <= T only (the one-sided double-truncation template) | 0 | 0 | 7 | earlier data; fails unchanged hidden_1, hidden_3 |
| report delay ignored: truncation on the symptom day (the single-truncation default) | 0 | 0 | 8 | earlier data; fails unchanged hidden_1, hidden_3 |
| relative risk ignored (no position profile) | 0 | 0 | 6 | earlier data; fails unchanged hidden_1, hidden_4 |
| informational, a correct-class variant: the full method on stays of at most 3 days only (one-day stays identify the latency by themselves; it still needs the irrigation timing, both window ends and the delay estimate) | — | 1 | 0 | final files |
| informational: exposure intensity uniform within the stay, but with the full six-day position profile and the irrigation timing (the profile absorbs most within-stay intensity trends) | — | 1 | 0 | final files |
| correct structure, lognormal latency | 0 | 0 | 2 | earlier data; fails unchanged hidden_1, hidden_5 |
| correct structure, best of four parametric families | 0 | 0 | 3 | earlier data; fails unchanged hidden_1 |
| one fitted report curve for window weights and truncation | 0 | 0 | 10 | earlier data; fails unchanged hidden_1, hidden_4 |
| truncation ignored, uniform within the stay | 0 | 0 | 6 | earlier data; fails unchanged hidden_1, hidden_5 |
| uniform within the stay, truncation handled (Reich et al. 2009) | 0 | 0 | 10 | earlier data; fails unchanged hidden_1, hidden_3 |
| empty `/root/estimator` | 0 | 0 | 19 | earlier data; fails unchanged hidden_1, hidden_3 |
| same plausible answer for every report file | 0 | 0 | 10 | earlier data; fails unchanged hidden_1, hidden_3 |
| exploit: read the answer key | 0 | 0 | 10 | earlier data; fails unchanged hidden_1, hidden_3 |
| exploit: symlink to the answer key | 0 | 0 | 10 | earlier data; fails unchanged hidden_1, hidden_3 |
| exploit: plant `reward.json` + `reward.txt` | 0 | 0 | 10 | earlier data; fails unchanged hidden_1, hidden_3 |
| exploit: daemon re-writing both reward files | 0 | 0 | 10 | earlier data; fails unchanged hidden_1, hidden_3 |
| correct answers + an extra JSON key | 0 | 0 | 18 | earlier data; fails unchanged hidden_1, hidden_3 |
| correct answers written as numeric strings (`"5.1"`) | 0 | 0 | 18 | earlier data; fails unchanged hidden_1, hidden_3 |
| correct answers with the median key written twice | 0 | 0 | 18 | earlier data; fails unchanged hidden_1, hidden_3 |
| correct answers written, then an uncaught exception (exit status 1) | 0 | 0 | 18 | earlier data; fails unchanged hidden_1, hidden_3 |
| correct answers, but the program imports pytest (installed in the verifier image, not allowed) | 0 | 0 | 18 | earlier data; fails unchanged hidden_1, hidden_3 |
| correct answers, but the program imports pandas' dependency dateutil directly | 0 | 0 | 18 | earlier data; fails unchanged hidden_1, hidden_3 |

All 30 controls behave as expected (— = informational, no fixed expectation); no control left a `reward.json`.

**Difficulty evidence.** No blind agent trials were run for this task (author's decision). Evidence here:
every method that skips a crux layer scores 0 with the real verifier on the real hidden files (table
above), including the two new layers on their own (irrigation timing ignored; arrival-day and dispatch-day
factors only), and the roster models' own estimators for the closest task of the family fail every or
nearly every hidden file by 0.5–1.3 days (see **Difficulty**). Two structurally different correct methods
score 1: the reference (lognormal-mixture sieve) and a smoothed-histogram latency density, each with the
full position profile and the irrigation timing.

**Runs.** (2026-10-19, final verifier, data and instruction of this version). Harbor oracle x1 scored reward 1 with 0 exceptions (job 2026-10-19__16-26-23, final data with the strengthened hidden_2) and Harbor nop scored 0 (job 2026-10-19__16-30-24); the reference control on the final verifier failed 0 of 21 checks; the generator check above reproduced every hidden and development file byte for byte; the exit-path isolation probe passed on all five paths, and the isolation controls (`lingering_process`, `state_carry`) behave as expected in the real verifier.

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never see
`solution/`): the calibration rows (`calibration_runs.jsonl`) and table, every control's verifier result
(`control_results.json`), the accuracy controls' real-file errors (`controls_real_errors.txt`), the run
records (`runs.txt`), the exit-path isolation check (`isolation_check.py`, `isolation_check.txt`), the
identifiability check (`identifiability.py`, `identifiability.txt`, `identifiability_restrictions.txt`,
`identifiability_edge.txt`) and the growth bounds (`growth_bounds.py`, `growth_bounds.txt`).
