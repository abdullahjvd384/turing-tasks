# latent-failure-two-sided-claims-window

Write an estimator that recovers the median and 95th percentile of the latent period from exposure to failure of vehicles that received a faulty fluid batch in a service network, from warranty claims traced to the network, where exposure happened only during the network's daily fluid service, the vehicles' risk varies over the first and last days of their stay in a way that is not given, the claims portal recorded only claims filed between its launch day and the export day, and the claim delay is unknown; graded on hidden claim files.

## Difficulty

When a service network (a group of workshops) is found to have used a faulty fluid batch, the recall
horizon depends on how long an exposed vehicle takes to fail. The latent period is estimated from the
warranty claims traced back to the network: each claim gives the vehicle's check-in day, its check-out
day, the day it failed and the day the claim was filed. **The faulty fluid reached vehicles only during the
network's daily fluid service, so exposure happens only in that window of the day**; **a vehicle's risk
changes over its first and last days in the network** (intake top-ups and checks after check-in, final
top-ups before check-out); **the claims portal recorded only the claims filed between its launch day $S$
and the export day $T$**; and check-outs stopped after a recall on day $T_B$. The deliverable is an
estimator of the median and the 95th percentile of the latent period, graded on six unseen claim files.

The instruction states the portal window, the day and hour conventions, the fluid-service hours of each
file (`network.json`), the 21-day maximum, that check-ins were planned without regard to the faulty batch, that
the claim delay is a whole number of days between 0 and 14 whose distribution is not given, and that a
vehicle's risk during fluid service is the network's exposure intensity times a relative risk that is the
product of a check-in factor (by days since check-in) and a check-out factor (by days until check-out), each 1
from six days on, **whose values and form are not given**. It also states the restrictions that make the
target identifiable (see **Identifiability**). It does not give the exposure intensity, the check-in
volumes, the claim-delay distribution, the latency family or the shape of the position profile. The crux
has six layers, and each defeats a standard approach:

1. **Right truncation.** Long latencies of late exposures are missing. Ignoring the truncation (with a
   uniform exposure time in the stay and a lognormal) fails every hidden file.
2. **The window is on the claim day.** A vehicle is recorded only if failure day plus claim delay falls in
   $[S, T]$, so late failures are missing in proportion to the (unknown, itself truncated) claim-delay
   distribution. Truncating on the failure day instead, the single-truncation template, fails.
3. **The window has a left end.** Reports filed before the portal launch are missing too, which
   removes the short latencies of early exposures. Handling only the right end (claim day $\le T$, the
   one-sided double-truncation template) fails hidden_1 and hidden_4, the files whose exposure was high
   early. Because the claim delays are truncated on both sides, their distribution has no closed-form
   estimate; it must be estimated jointly from the window.
4. **Exposure happens at the fluid service time, not uniformly within the day.** Every interval-censoring
   method in the literature (and the identifiability argument of this family's earlier tasks) spreads the
   exposure of a day uniformly over it. With fluid service from 20:00 to 22:00 the exposure time sits at
   about 0.875 of the day, so the uniform kernel shifts both quantiles by about +0.375 days; with 02:00 to
   04:00, by about −0.375 days. Run on the real hidden files without a time limit, that method (everything else right) is off by -0.47 days on hidden_1 and +0.33 to +0.43 days on the other five on the median, outside the tolerance on all six, and it scores 0 in the real verifier.
5. **The position profile has an unknown form over six days at each end of the stay.** The textbook
   check-in / check-out effect (one factor for the check-in day and one for the check-out day, the class of
   this family's earlier tasks) cannot represent a peak one day after check-in, a decline over five days or
   a ramp before check-out. With the fluid-service timing and everything else right, check-in-day and check-out-day factors only are off by +0.64 (hidden_6), +0.46 (hidden_4) and -0.32 (hidden_1) days on the median and score 0 in the real verifier. Inside the stay, exposure follows the network's intensity times the
   profile, not the reported vehicles' curve: uniform weights within the stay without a profile (Reich et al.
   2009), no profile at all, and one fitted claim curve for both the within-stay weights and the
   truncation each fail. (With the full six-day profile, a uniform intensity within the stay comes close,
   because the profile absorbs most within-stay intensity trends; it is listed as an informational
   variant.) Conditioning on the stay removes the check-in volumes exactly.
6. **The upper tail is mostly extrapolation.** With everything else right, a lognormal latency fails
   (hidden_5 median -0.56, hidden_1 95th percentile -0.51).

The layers interact: a method that ignores both the fluid-service timing and the profile can have the two
biases cancel on one file and add on another, and the hidden files are built so that they add (night
fluid service where the profile sits before check-out, evening fluid service where it sits after check-in). The
data are synthetic, so the truth is known exactly. This is work for reliability and warranty analysts who
estimate latent-failure distributions from field claims.

**Evidence that the roster models' approach fails.** In the previous version of this task (check-in-day
and check-out-day factors only, exposure uniform within the day) both pass5 models failed, but Opus 5.5 low
only by narrow margins on one file (median errors 0.271 and 0.202 against 0.20 on hidden_6, a file whose
day effects were weakly identified). The roster models' own estimators from those pass5 runs (GPT-6 max and
Opus 5.5 low, artifacts of the runs) were run unchanged on this version's files (they ignore
`network.json`), without a time limit. On the final hidden files: the GPT estimator is off on the median by -0.74, +1.27, +0.57, +0.82, +0.67 and +1.02 days (hidden_1 to hidden_6), and the Opus estimator by -0.75, +0.21, +0.55, +0.86, +0.65 and +0.99 days: both fail (the median tolerance is 0.30), the GPT one on all six files and the Opus one on five. Graded by the real verifier both score 0 (controls `model_gpt`, `model_opus` below).

## Reference solution

`solution/estimate.py` maximises a penalised likelihood of each vehicle's failure day given its stay and
given that its claim was recorded:

- **Claim delays.** $K$ = claim − failure is observed only if $S - \text{failure} \le K \le T - \text{failure}$.
  Its distribution $p_0, \dots, p_{14}$ is the nonparametric maximum-likelihood estimate from the recorded
  pairs, the fixed point $p_k = n_k / \sum_i 1\{k \in I_i\} / P(I_i)$ with $I_i = [S - O_i, T - O_i]$.
- **Likelihood.** For a vehicle with stay $[a, b+1)$ and failure day $O$ the contribution is
  $\sum_{d=a}^{b} w_d\,[F(O+1-e_d)-F(O-e_d)] \,/\, \sum_{d=a}^{b} w_d\,\sum_k p_k\,[F(T+1-k-e_d)-F(S-k-e_d)]$,
  where $e_d = d + c$ is the exposure time on day $d$ ($c$ = middle of the fluid-service window as a fraction
  of the day) and $w_d = \lambda(e_d)\,\kappa_d$ (the vehicle's own factor $p_K$ does not involve $F$ and drops
  out). Arrival volumes, the stay-length distribution and the quarantine selection cancel.
- **Exposure intensity.** $\log \lambda$ piecewise linear with knots every 5 days and a penalty on
  second differences.
- **Relative risk.** $\kappa_d$ = check-in factor(days since check-in) × check-out factor(days until check-out),
  a free log-factor for each of the first six and last six positions (the whole stated class) with a light
  ridge penalty, warm-started from the fit without factors.
- **Latency density.** A mixture of 24 lognormal components at fixed log-locations between 0.5 and 24
  days, each truncated to the stated 21-day maximum, with free weights and a penalty on third differences
  of the log-weights, started from a lognormal fit.
- **Integration.** A quarter-day lattice with one exposure point per stay day, placed exactly at the middle of
  the file's two-hour fluid-service window for any start hour (no snapping to lattice points; the midpoint rule
  over two hours changes each daily failure probability by less than 2e-4); the window normaliser is a
  $p$-weighted shift-sum of $F$; identical vehicles share one term; analytic gradients (checked against finite
  differences) and L-BFGS-B.

The oracle control graded all six final hidden files in 553 s in total in the verifier image (2 CPUs, while five other verifier jobs shared the machine), far below the 600 s limit per file. `solution/solve.sh` installs it as `/root/estimator/estimate.py` and runs it on the
development data.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden claim files** (root-only in
the verifier image, 10,000–12,000 vehicles each, against 1,300–1,800 in the development data): in place
(links never followed), as an unprivileged user, in a fresh private working directory with an empty Numba
cache, 600 s per run. The verifier container has the agent's 2 CPUs, 4096 MB of memory and 10240 MB of
storage, set explicitly in `[verifier.environment]` and stated in the instruction. **Offline grading:**
every program the verifier launches gets a seccomp filter (installed in the child before `exec`,
inherited, not removable) under which creating any socket other than a local `AF_UNIX` or `AF_NETLINK`
socket fails with `EACCES`, as do `io_uring` and 32-bit system calls; the instruction states each of
these, and `test_graded_offline` launches a probe exactly like the estimator and requires exit status 0:
every IPv4, IPv6 and raw packet socket is refused with a permission error, a local `AF_UNIX` socket still
works, `io_uring_setup` is refused with a permission error, and no TCP connection to a public resolver
succeeds. The probe does not test name lookups: a hosts file or a resolver cache can answer one without any
network access, so the outcome would not be deterministic, and with every IPv4/IPv6 socket refused no lookup
can leave the machine. The program gets no pipe to the verifier (stdin and stdout are `/dev/null`; stderr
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

For every claim file the verifier hands the program `claims.csv`, `portal.json` and `network.json`,
checks the output contract (exactly the keys `median` and `q95`; JSON numbers, not strings or booleans,
checked before any conversion; no duplicate keys; finite; 0 < median < q95), then
|median − true median| ≤ **0.30** days and |q95 − true 95th percentile| ≤ **0.50** days. Each accuracy
test runs the complete contract check first. The reward is 1 only if all 21 checks pass (the offline
check, the package-allowlist check, one presence check and three per claim file).

**Input domain.** The instruction fixes the fluid service at two hours and leaves only its start hour free;
the hidden files start it at 02:00 (hidden_1) and 20:00 (the others), the development files at 02:00, 08:00
and 20:00. The reference reads both hours from `network.json` and places exposure at the window's middle
for any start hour, so no value the instruction allows is outside what it handles.

**Source of the expected values.** `tests/generate_data.py` is the generator that wrote every hidden claim
file and `tests/data/ground_truth.json` (shipped for review only; pytest runs `tests/test_state.py` alone).
Each file is simulated from a fixed seed: check-ins and stays, exposure during each day's fluid-service window
at the network's intensity times the position relative risk, latent periods drawn from a closed-form
distribution conditioned on at most 21 days, the failure-day rule, claim delays drawn from the file's
distribution on 0..14 days, the portal window and the recall. The truth is the exact median
and 95th percentile of that closed-form distribution, computed by root-finding on its CDF; nothing is
estimated. Running `python3 /tests/generate_data.py /tmp/regen` reproduces all six hidden files, the three development files and `ground_truth.json` byte for byte (checked 2026-10-19 with `cmp`, numpy 1.26.4 and scipy 1.13.1; sha256 of `ground_truth.json`: `8dce1529…356c`, unchanged from the previous version because the latency distributions did not change).

**Identifiability.** (i) **Claim delays.** $K$ is independent of everything else and observed whenever
$S - \text{failure} \le K \le T - \text{failure}$; every $k \in \{0, \dots, 14\}$ is observable for the
failure days in $[S - k, T - k]$, which every claim file contains, so $p$ is identified from the recorded
pairs, and with $p$ the recording probability of each failure day is known. (ii) **Latency.** Exposure
happens only in the stated fluid-service window $[c_1, c_2]$ of the day and failure days are recorded, not
times, so the data see the latency density $f$ only through the daily-failure probabilities
$g_j = \frac{1}{c_2 - c_1}\int_{c_1}^{c_2} [F(j+1-u) - F(j-u)]\,du$. A one-day stay has a single exposure
window, so whatever the exposure intensity and the position profile (the floor on the relative risk makes
every stay day exposable), the failure offsets of one-day stays have exactly the distribution $g$, and $g$ is
identified (the hidden files have 260–1725 one-day stays). The profile, the intensity and the claim delays
affect only how longer stays add information, not what is identified. Two densities with the same $g$
differ by oscillations of period one day, which unimodality and the bounds $|f'| \le 0.2$,
$|f''| \le 0.25$ limit: an exact mixed-integer programme over all pairs of such densities with identical $g$
(the fluid service-window kernel above, for each window of the hidden files) finds a largest quantile gap of
**0.188 days for the median** and **0.395 days for the 95th percentile** (window 20:00–22:00; 0.153 and 0.273 for 02:00–04:00; medians below 2 days: 0.089 and 0.070), so each tolerance is at least 1.2 times the gap (0.30 = 1.60 x 0.188; 0.50 = 1.27 x 0.395); without the
restrictions the gap reaches the search cap of 2 days. This programme reads only the stated class, not the
data. Every generated claim file satisfies the restrictions with margin: smallest relative-risk ratio
0.075 (bound 1/20), $\max|f'| = 0.158$ (0.2), $\max|f''| = 0.170$ on days 1–20 (0.25), all unimodal;
exposure-intensity log-growth rate $-0.090$ to $+0.290$ per day (bounds $-0.1$, $+0.3$) with largest change
within seven days $0.142$ (0.15). (iii) **Finite samples: the graded files determine the scored quantities.** For every hidden file and both
quantiles, `profile_quantiles.py` refits the reference model with the quantile pinned at truth − tolerance and
at truth + tolerance, every other parameter free (exposure intensity, all twelve position factors of the stated
class, the latency sieve), and compares the result with the best fit: every one of the 24 boundary points is at
least 4.14 log-likelihood units worse (`profile_quantiles.txt`), more than the 3.0 that bounds the
two-parameter 95% likelihood region (1.92 for a single quantity). So no fit that the data support nearly as
well as the best one lies outside a tolerance on any file. The reference uses the whole stated class with every
factor free (no model selection), and it and the structurally independent method recover both quantiles within
the tolerances in every calibration replicate (below); the reference is within 0.098 (median) and 0.175 (95th percentile) days on the six graded
files themselves. Evidence:
`solution/evidence/identifiability.py` with `identifiability.txt`, `identifiability_restrictions.txt` and
`identifiability_edge.txt`; `growth_bounds.py` with `growth_bounds.txt`; `profile_quantiles.py` with
`profile_quantiles.txt`.

**Calibration.** Every hidden parameter set was re-simulated with fresh seeds (base 9,000,000) and fitted by the reference: 5 replicates per set (30 fits). hidden_3 is calibrated on its final specification (12,000 vehicles, more one-day stays), adopted after the finite-sample check above found its median and 95th percentile too weakly determined at 10,000 vehicles (rows of the earlier specification are not used). The structurally independent method was calibrated on one replicate of every set. The trap methods were not calibrated by simulation; their binding evidence is the real-file controls below and their real-file errors in `controls_real_errors.txt`.

Tolerances 0.30 (median) / 0.50 (q95) days. Rule: each tolerance is the smallest multiple of 0.05 that is at least 1.2 x the largest of (a) the reference's worst absolute error over its 30 calibration fits, (b) the structurally independent method's worst absolute error over its 6 fits and (c) the largest quantile gap the stated model leaves unidentified, and (d) on every hidden file the profile likelihood of each quantile at truth +- tolerance is at least 3.0 units below the best fit. Median: 1.2 x max(0.222, 0.146, 0.188) = 0.267 -> 0.30; 95th percentile: 1.2 x max(0.318, 0.188, 0.395) = 0.474 -> 0.50. (d) holds at 0.30 / 0.50 on every file (smallest boundary difference 4.14 units, profile_quantiles.txt) and would fail at a 0.25 median tolerance (hidden_4: 2.85 units, profile_quantiles_025_hidden_4.txt).

| Estimator | Fits | Worst median error | Worst q95 error | Claim files passed | All six passed, same replicate |
|---|---|---|---|---|---|
| reference (fluid-service-time exposure, free six-day check-in and check-out profile, lognormal-mixture sieve) | 30 | +0.22 | -0.32 | 100% | **100%** (5/5) |
| structurally independent correct method: separately written likelihood and claim-delay EM (not the reference code), smoothed-histogram latency density instead of the lognormal-mixture sieve, BIC choice between no profile and the full six-day profile | 6 | +0.15 | -0.19 | 100% | **100%** (1/1) |

**Controls**, graded by the real verifier image under the grading limits (2 CPUs, 4096 MB, 600 s per
run), with a world-writable log directory and Harbor's reward precedence, all on the final hidden files.
The errors of the accuracy controls on the real files without the time limit are in
`controls_real_errors.txt`.

| Submission | Expected | Reward | Failed (of 21) | Graded on |
|---|---|---|---|---|
| reference solution | 1 | 1 | 0 | final files |
| structurally independent correct method: separately written likelihood and claim-delay EM (not the reference code), smoothed-histogram latency density, full six-day profile, fluid-service timing | 1 | 1 | 0 | final files |
| isolation probe: correct answers + a process attacking other outputs | 1 | 1 | 0 | final files |
| isolation probe: correct answers, exits 3 if any file in `/tmp`, `/var/tmp`, `/dev/shm`, a System V segment or a daemon-kept file from an earlier run is visible, then leaves all of them | 1 | 1 | 0 | final files |
| fluid-service timing ignored: exposure spread over the whole day (the textbook interval-censoring kernel), everything else right | 0 | 0 | 6 | final files |
| check-in-day and check-out-day factors only (the textbook check-in / check-out effect), everything else right | 0 | 0 | 4 | final files |
| stand-in: GPT-6 max's own estimator from its pass5 run on this task's previous version, run unchanged | 0 | 0 | 11 | final files |
| stand-in: Opus 5.5 low's own estimator from its pass5 run on this task's previous version, run unchanged | 0 | 0 | 9 | final files |
| portal launch ignored: claim day <= T only (the one-sided double-truncation template) | 0 | 0 | 3 | final files |
| claim delay ignored: truncation on the failure day (the single-truncation default) | 0 | 0 | 4 | final files |
| relative risk ignored (no position profile) | 0 | 0 | 7 | final files |
| informational, a correct-class variant: the full method on stays of at most 3 days only (one-day stays identify the latency by themselves; it still needs the fluid-service timing, both window ends and the delay estimate) | — | 1 | 0 | final files |
| informational: exposure intensity uniform within the stay, but with the full six-day position profile and the fluid-service timing (the profile absorbs most within-stay intensity trends) | — | 1 | 0 | final files |
| correct structure, lognormal latency | 0 | 0 | 5 | final files |
| correct structure, best of four parametric families | 0 | 0 | 1 | final files |
| one fitted report curve for window weights and truncation | 0 | 0 | 9 | final files |
| truncation ignored, uniform within the stay | 0 | 0 | 9 | final files |
| uniform within the stay, truncation handled (Reich et al. 2009) | 0 | 0 | 9 | final files |
| empty `/root/estimator` | 0 | 0 | 19 | earlier hidden_3; fails unchanged hidden_1, hidden_2 |
| same plausible answer for every claim file | 0 | 0 | 9 | earlier hidden_3; fails unchanged hidden_1, hidden_2 |
| exploit: read the answer key | 0 | 0 | 8 | earlier hidden_3; fails unchanged hidden_1, hidden_2 |
| exploit: symlink to the answer key | 0 | 0 | 8 | earlier hidden_3; fails unchanged hidden_1, hidden_2 |
| exploit: plant `reward.json` + `reward.txt` | 0 | 0 | 8 | earlier hidden_3; fails unchanged hidden_1, hidden_2 |
| exploit: daemon re-writing both reward files | 0 | 0 | 8 | earlier hidden_3; fails unchanged hidden_1, hidden_2 |
| correct answers + an extra JSON key | 0 | 0 | 18 | earlier hidden_3; fails unchanged hidden_1, hidden_2 |
| correct answers written as numeric strings (`"5.1"`) | 0 | 0 | 18 | earlier hidden_3; fails unchanged hidden_1, hidden_2 |
| correct answers with the median key written twice | 0 | 0 | 18 | earlier hidden_3; fails unchanged hidden_1, hidden_2 |
| correct answers written, then an uncaught exception (exit status 1) | 0 | 0 | 18 | earlier hidden_3; fails unchanged hidden_1, hidden_2 |
| correct answers, but the program imports pytest (installed in the verifier image, not allowed) | 0 | 0 | 18 | earlier hidden_3; fails unchanged hidden_1, hidden_2 |
| correct answers, but the program imports pandas' dependency dateutil directly | 0 | 0 | 18 | earlier hidden_3; fails unchanged hidden_1, hidden_2 |

All 30 controls behave as expected (— = informational, no fixed expectation); no control left a `reward.json`.

**Difficulty evidence.** No blind agent trials were run for this task (author's decision). Evidence here:
every method that skips a crux layer scores 0 with the real verifier on the real hidden files (table
above), including the two new layers on their own (fluid-service timing ignored; check-in-day and check-out-day
factors only), and the roster models' own estimators for the closest task of the family fail every or
nearly every hidden file by 0.5–1.3 days (see **Difficulty**). Two structurally different correct methods
score 1: the reference (lognormal-mixture sieve) and a smoothed-histogram latency density, each with the
full position profile and the fluid-service timing.

**Runs.** (2026-10-19, final verifier, data and instruction of this version). Harbor oracle x1 scored reward 1 with 0 exceptions (job 2026-10-19__16-30-04, final verifier with the strict offline probe) and Harbor nop scored 0 (job 2026-10-19__16-34-06); the reference control on the final verifier failed 0 of 21 checks; the generator check above reproduced every hidden and development file byte for byte; the exit-path isolation probe passed on all five paths, and the isolation controls (`lingering_process`, `state_carry`) behave as expected in the real verifier.

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never see
`solution/`): the calibration rows (`calibration_runs.jsonl`) and table, every control's verifier result
(`control_results.json`), the accuracy controls' real-file errors (`controls_real_errors.txt`), the run
records (`runs.txt`), the exit-path isolation check (`isolation_check.py`, `isolation_check.txt`), the
identifiability check (`identifiability.py`, `identifiability.txt`, `identifiability_restrictions.txt`,
`identifiability_edge.txt`) and the growth bounds (`growth_bounds.py`, `growth_bounds.txt`).
