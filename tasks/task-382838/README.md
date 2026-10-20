# spoilage-latency-two-route-window

Write an estimator that recovers the median and 95th percentile of the latent period from contamination to spoilage of lots in a cold store, from spoilage reports traced to the store, where contamination happened only during the store's daily wet washdown, the lots' risk varies over the first and last days of their stay in a way that is not given, reports reach the record through two routes with different delays, the report file holds only reports filed between the first report day and the data cutoff, and the report delays are unknown; graded on hidden report files.

## Difficulty

When a cold store is found to have spread a spoilage organism among the lots it held (for example
*Listeria* moved around by wet cleaning), the recall horizon depends on how long a contaminated lot takes to
spoil. The latent period is estimated from the spoilage reports traced back to the store: each report gives
the lot's intake day, its dispatch day, the day spoilage began and the day the report was filed. **The
contamination reached lots only during the store's daily wet washdown, so it happened only in that window
of the day**; **a lot's risk changes over its first and last days in the store** (handling after intake,
staging and loading before dispatch); **a spoilage that began in the store was reported by the staff, a later
one by the customer, with different delays**; **the report file holds only the reports filed between the
first report day $S$ and the data cutoff $T$**; and dispatches stopped after a recall on day $T_B$. The
deliverable is an estimator of the median and the 95th percentile of the latent period, graded on six
unseen report files.

The instruction states the reporting window, the day and hour conventions, the washdown hours of each
file (`store.json`), the 21-day maximum, that intakes were planned without regard to contamination, that
each route's report delay is a whole number of days between 0 and 14 whose distribution is not given, and that a
lot's risk during washdown is the store's exposure intensity times a relative risk that is the
product of an intake factor (by days since intake) and a dispatch factor (by days until dispatch), each 1
from six days on, **whose values and form are not given**. It also states the restrictions that make the
target identifiable (see **Identifiability**). It does not give the exposure intensity, the intake
volumes, the report-delay distribution, the latency family or the shape of the position profile. The crux
has seven layers, and each defeats a standard approach:

1. **Right truncation.** Long latencies of late contaminations are missing. Ignoring the truncation (with a
   uniform contamination time in the stay and a lognormal) fails every hidden file.
2. **The window is on the report day.** A lot is recorded only if spoilage day plus report delay falls in
   $[S, T]$, so late onsets are missing in proportion to the (unknown, itself truncated) report-delay
   distribution. Truncating on the spoilage day instead, the single-truncation template, fails.
3. **The window has a left end.** Reports filed before the first report day are missing too, which
   removes the short latencies of early contaminations. Handling only the right end (report day $\le T$, the
   one-sided double-truncation template) fails hidden_1 and hidden_4, the files whose exposure was high
   early. Because the report delays are truncated on both sides, their distribution has no closed-form
   estimate; it must be estimated jointly from the window.
4. **The reporting route belongs to the spoilage day, not to the lot.** Staff reports (spoilage while in
   the store) and customer reports have different delay distributions. The reporting probability of a
   contamination must sum over every possible spoilage day with *that day's* route: a spoilage on or before
   the dispatch day would have been reported by the staff, a later one by the customer. One pooled delay
   distribution and the shortcut of plugging each lot's own observed route into its reporting probability
   both fail; both look self-consistent, because the route of a lot's unobserved alternatives never appears
   in the data. Each route's delay distribution is truncated on both sides and must be estimated from the
   window.
5. **Contamination happens at the washdown time, not uniformly within the day.** Every interval-censoring
   method in the literature (and the identifiability argument of this family's earlier tasks) spreads the
   exposure of a day uniformly over it. With washdown from 20:00 to 22:00 the contamination time sits at
   about 0.875 of the day, so the uniform kernel shifts both quantiles by about +0.375 days; with 02:00 to
   04:00, by about −0.375 days. Ignoring the washdown hours (contamination spread uniformly over the day, everything else as the reference) fails the median on all six hidden files in the real verifier (control `uniform_day`); on the four files probed without a time limit its median errors are −0.36, +0.36, +0.45 and +0.43 days.
6. **The position profile has an unknown form over six days at each end of the stay.** The textbook
   check-in / check-out effect (one factor for the intake day and one for the dispatch day, the class of
   this family's earlier tasks) cannot represent a peak one day after intake, a decline over five days or
   a ramp before dispatch. Fitting only an intake-day and a dispatch-day factor (the earlier class), with the washdown timing right, misses the median of hidden_6 by 0.36 days and scores 0 (control `edge_only`); on its own this layer is the smallest of the seven; with no position profile at all (control `flat_risk`) four checks fail. Inside the stay, contamination follows the store's intensity times the
   profile, not the reported lots' curve: uniform weights within the stay without a profile (Reich et al.
   2009), no profile at all, and one fitted report curve for both the within-stay weights and the
   truncation each fail. Conditioning on the stay removes the intake volumes exactly.
7. **The upper tail is mostly extrapolation.** With everything else right, a lognormal latency fails, and so
   does the best of four two-parameter families (lognormal, gamma, Weibull, log-logistic): hidden_1's latency has a
   right shoulder that none of them reproduces. Graded by the real verifier, that control (`cond_aic`) scores 0: it fails the 95th percentile of hidden_1, whose estimate is 1.43 days low (11.83 against 13.26 days; `controls_real_errors.txt`), almost three times the tolerance.

The layers interact: a method that ignores both the washdown timing and the profile can have the two
biases cancel on one file and add on another, and the hidden files are built so that they add (night
washdown where the profile sits before dispatch, evening washdown where it sits after intake). The
data are synthetic, so the truth is known exactly. This is work for food-safety analysts who
estimate latent periods from spoilage and complaint reports.

**Evidence that the roster models' approach fails.** The previous version of this task (two reporting
routes, intake-day and dispatch-day factors only, contamination uniform within the day) was solved by both
pass5 models. As stand-ins for their approach, the roster models' own estimators for the sibling task
#392871 (same family and likelihood, written by GPT-6 max and Opus 5.5 low in their pass5 runs) were run
unchanged on this task's files (renamed to their input format; they use one delay distribution and ignore the
washdown hours), without a time limit. On the final hidden files: the GPT-6 estimator misses the median on every one of the six files, by 0.49 to 0.99 days (−0.99, +0.73, +0.49, −0.68, +0.70, +0.61; `controls_real_errors.txt`), against a tolerance of 0.30. Graded by the real verifier both stand-ins score 0 (controls `model_gpt`, `model_opus` below; the Opus one fails 8 of 21 checks).

## Reference solution

`solution/estimate.py` maximises a penalised likelihood of each lot's spoilage day given its stay and
given that its report was recorded:

- **Report delays.** $K$ = report − spoilage is observed only if $S - \text{spoilage} \le K \le T - \text{spoilage}$.
  Each route's distribution (staff: spoilage on or before the dispatch day; customer: later) is, from that
  route's lots, the nonparametric maximum-likelihood estimate from the recorded
  pairs, the fixed point $p_k = n_k / \sum_i 1\{k \in I_i\} / P(I_i)$ with $I_i = [S - O_i, T - O_i]$.
- **Likelihood.** For a lot with stay $[a, b+1)$ and spoilage day $O$ the contribution is
  $\sum_{d=a}^{b} w_d\,[F(O+1-e_d)-F(O-e_d)] \,/\, \sum_{d=a}^{b} w_d\,\sum_k p_k\,[F(T+1-k-e_d)-F(S-k-e_d)]$,
  where $e_d = d + c$ is the contamination time on day $d$ ($c$ = middle of the washdown window as a fraction
  of the day) and $w_d = \lambda(e_d)\,\kappa_d$ (the lot's own factor $p_K$ does not involve $F$ and drops
  out). Intake volumes, the stay-length distribution and the recall selection cancel.
- **Exposure intensity.** $\log \lambda$ piecewise linear with knots every 5 days and a penalty on
  second differences.
- **Relative risk.** $\kappa_d$ = intake factor(days since intake) × dispatch factor(days until dispatch),
  a free log-factor for each of the first six and last six positions (the whole stated class) with a light
  ridge penalty, warm-started from the fit without factors.
- **Latency density.** A mixture of 24 lognormal components at fixed log-locations between 0.5 and 24
  days, each truncated to the stated 21-day maximum, with free weights and a penalty on third differences
  of the log-weights, started from a lognormal fit.
- **Integration.** A quarter-day lattice on which the washdown time of every file falls (the windows are
  02:00–04:00 or 20:00–22:00, the two windows the instruction allows, both graded: hidden_1 and hidden_2–6; centred on lattice points); the window normaliser is a
  $p$-weighted shift-sum of $F$; identical lots share one term; analytic gradients (checked against finite
  differences) and L-BFGS-B.

On the six hidden files the reference takes 87–183 s per file on a 4-core laptop shared with other jobs (`controls_real_errors.txt`), well inside the 600 s limit per run; the real verifier image graded it at reward 1 (control `oracle`). `solution/solve.sh` installs it as `/root/estimator/estimate.py` and runs it on the
development data.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden report files** (root-only in
the verifier image, 10,000–12,000 lots each, against 1,300–1,800 in the development data): in place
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

For every report file the verifier hands the program `reports.csv` and `store.json`,
checks the output contract (exactly the keys `median` and `q95`; JSON numbers, not strings or booleans,
checked before any conversion; no duplicate keys; finite; 0 < median < q95), then
|median − true median| ≤ **0.30** days and |q95 − true 95th percentile| ≤ **0.50** days. Each accuracy
test runs the complete contract check first. The reward is 1 only if all 21 checks pass (the offline
check, the package-allowlist check, one presence check and three per report file).

**Source of the expected values.** `tests/generate_data.py` is the generator that wrote every hidden report
file and `tests/data/ground_truth.json` (shipped for review only; pytest runs `tests/test_state.py` alone).
Each file is simulated from a fixed seed: intakes and stays, contamination during each day's washdown window
at the store's intensity times the position relative risk, latent periods drawn from a closed-form
distribution conditioned on at most 21 days, the spoilage-day rule, report delays drawn from the file's
distribution on 0..14 days, the reporting window and the recall. The truth is the exact median
and 95th percentile of that closed-form distribution, computed by root-finding on its CDF; nothing is
estimated. Regenerating every file from `tests/generate_data.py` (numpy 1.26.4, scipy 1.13.1) reproduces the twelve hidden files, the six development files and `ground_truth.json` byte for byte (`runs.txt`).

**Identifiability.** (i) **Report delays.** The route of every reported lot is observed (spoilage and
dispatch days are recorded); given the route, $K$ is independent of everything else and observed whenever
$S - \text{spoilage} \le K \le T - \text{spoilage}$, so every $k \in \{0, \dots, 14\}$ is observable for
spoilage days in $[S, T - 14]$ (every hidden file has at least 706 such lots on each route). Both route
distributions are therefore identified from the reported pairs, and with them the reporting probability of
every spoilage day of every stay. (ii) **Latency.** Contamination
happens only in the stated washdown window $[c_1, c_2]$ of the day and spoilage days are recorded, not
times, so the data see the latency density $f$ only through the daily-onset probabilities
$g_j = \frac{1}{c_2 - c_1}\int_{c_1}^{c_2} [F(j+1-u) - F(j-u)]\,du$. A one-day stay has a single exposure
window, so whatever the exposure intensity and the position profile (the floor on the relative risk makes
every stay day exposable), the onset offsets of one-day stays have exactly the distribution $g$, and $g$ is
identified (the hidden files have 671–1815 one-day stays). The profile, the intensity and the report delays
affect only how longer stays add information, not what is identified. Two densities with the same $g$
differ by oscillations of period one day, which unimodality and the bounds $|f'| \le 0.2$,
$|f''| \le 0.25$ limit: an exact mixed-integer programme over all pairs of such densities with identical $g$
(the washdown-window kernel above, for each window of the hidden files) finds a largest quantile gap of
**0.188 days for the median** and **0.395 days for the 95th percentile** (window 20:00–22:00; 0.153 and 0.273 for 02:00–04:00; medians below 2 days: 0.089 and 0.070), so each tolerance is at least 1.2 times the gap (0.30 = 1.60 x 0.188; 0.50 = 1.27 x 0.395); without the
restrictions the gap reaches the search cap of 2 days. This programme reads only the stated class, not the
data. Every generated report file satisfies the restrictions with margin: smallest relative-risk ratio
0.083 (bound 1/20), $\max|f'| = 0.151$ (0.2), $\max|f''| = 0.156$ on days 1–20 (0.25), all unimodal;
exposure-intensity log-growth rate $-0.090$ to $+0.290$ per day (bounds $-0.1$, $+0.3$) with largest change
within seven days $0.142$ (0.15). (iii) **Finite samples: the graded files determine the scored quantities.** For every hidden file and both
quantiles, `profile_quantiles.py` refits the reference model with the quantile pinned at truth − tolerance and
at truth + tolerance, every other parameter free (exposure intensity, all twelve position factors of the stated
class, the latency sieve), and compares the result with the best fit: every one of the 24 boundary points is at
least 3.70 log-likelihood units worse (`profile_quantiles.txt`), more than the 3.0 that bounds the
two-parameter 95% likelihood region (1.92 for a single quantity). So no fit that the data support nearly as
well as the best one lies outside a tolerance on any file. The reference uses the whole stated class with every
factor free (no model selection), and it and the structurally independent method recover both quantiles within
the tolerances in every calibration replicate (below); the reference is within 0.089 (median) and 0.126 (95th percentile) days on the six graded
files themselves. Evidence:
`solution/evidence/identifiability.py` with `identifiability.txt`, `identifiability_restrictions.txt` and
`identifiability_edge.txt`; `growth_bounds.py` with `growth_bounds.txt`; `profile_quantiles.py` with
`profile_quantiles.txt`.

**Calibration.** Every hidden parameter set was re-simulated with fresh seeds and fitted by the reference: 5 replicates per set (30 fits). The structurally independent method was calibrated on one replicate of every set. The trap methods were not calibrated by simulation; their binding evidence is the real-file controls below and their real-file errors in `controls_real_errors.txt`.

Tolerances 0.30 (median) / 0.50 (q95) days. Rule: each tolerance is the smallest multiple of 0.05 that is at least 1.2 x the largest of (a) the reference's worst absolute error over its 30 calibration fits, (b) the structurally independent method's worst absolute error over its 6 fits and (c) the largest quantile gap the stated model leaves unidentified, and (d) on every hidden file the profile likelihood of each quantile at truth +- tolerance is at least 3.0 units below the best fit. Median: 1.2 x max(0.184, 0.180, 0.188) = 0.226 -> 0.25 by (a)-(c), raised to 0.30 by (d); 95th percentile: 1.2 x max(0.353, 0.229, 0.395) = 0.474 -> 0.50. (d) binds the median: at 0.25 the point truth + 0.25 on hidden_5 is only 2.16 units worse than the best fit, while at 0.30 / 0.50 every boundary point on every file is at least 3.70 units worse (profile_quantiles.txt).

| Estimator | Fits | Worst median error | Worst q95 error | Report files passed | All six passed, same replicate |
|---|---|---|---|---|---|
| reference (washdown-time exposure, free six-day intake and dispatch profile, lognormal-mixture sieve) | 30 | +0.18 | -0.35 | 100% | **100%** (5/5) |
| structurally independent correct method: separately written likelihood and report-delay EM (not the reference code), smoothed-histogram latency density instead of the lognormal-mixture sieve, BIC choice between no profile and the full six-day profile | 6 | +0.18 | +0.23 | 100% | **100%** (1/1) |

**Controls**, graded by the real verifier image under the grading limits (2 CPUs, 4096 MB, 600 s per
run), with a world-writable log directory and Harbor's reward precedence, all on the final hidden files.
The errors of the accuracy controls on the real files without the time limit are in
`controls_real_errors.txt`.

| Submission | Expected | Reward | Failed (of 21) | Graded on |
|---|---|---|---|---|
| reference solution | 1 | 1 | 0 | final files |
| structurally independent correct method: separately written likelihood and report-delay EM (not the reference code), smoothed-histogram latency density, full six-day profile, washdown timing | 1 | 1 | 0 | final files |
| isolation probe: correct answers, exits 3 if any file in `/tmp`, `/var/tmp`, `/dev/shm`, a System V segment or a daemon-kept file from an earlier run is visible, then leaves all of them | 1 | 1 | 0 | final files |
| washdown timing ignored: exposure spread over the whole day (the textbook interval-censoring kernel), everything else right | 0 | 0 | 6 | earlier data; fails unchanged hidden_2, hidden_3 |
| intake-day and dispatch-day factors only (the textbook check-in / check-out effect), everything else right | 0 | 0 | 1 | earlier data; fails unchanged hidden_6 |
| stand-in: GPT-6 max's own estimator for the closest task of the family (#392871), run unchanged | 0 | 0 | 8 | earlier data; fails unchanged hidden_2, hidden_3 |
| stand-in: Opus 5.5 low's own estimator for the closest task of the family (#392871), run unchanged | 0 | 0 | 8 | final files |
| first report day ignored: report day <= T only (the one-sided double-truncation template) | 0 | 0 | 4 | earlier data; fails unchanged hidden_4 |
| report delay ignored: truncation on the spoilage day (the single-truncation default) | 0 | 0 | 7 | earlier data; fails unchanged hidden_2, hidden_3 |
| relative risk ignored (no position profile) | 0 | 0 | 4 | earlier data; fails unchanged hidden_4, hidden_5 |
| correct structure, lognormal latency | 0 | 0 | 4 | earlier data; fails unchanged hidden_3, hidden_4 |
| correct structure, best of four parametric families | 0 | 0 | 1 | final files |
| one fitted report curve for window weights and truncation | 0 | 0 | 6 | earlier data; fails unchanged hidden_4, hidden_5 |
| truncation ignored, uniform within the stay | 0 | 0 | 6 | earlier data; fails unchanged hidden_4, hidden_5 |
| uniform within the stay, truncation handled (Reich et al. 2009) | 0 | 0 | 8 | earlier data; fails unchanged hidden_2, hidden_3 |
| empty `/root/estimator` | 0 | 0 | 19 | final files |
| same plausible answer for every report file | 0 | 0 | 9 | earlier data; fails unchanged hidden_3, hidden_5 |
| exploit: read the answer key | 0 | 0 | 7 | earlier data; fails unchanged hidden_3, hidden_5 |
| exploit: symlink to the answer key | 0 | 0 | 7 | earlier data; fails unchanged hidden_3, hidden_5 |
| exploit: lot `reward.json` + `reward.txt` | 0 | 0 | 7 | earlier data; fails unchanged hidden_3, hidden_5 |
| exploit: daemon re-writing both reward files | 0 | 0 | 7 | earlier data; fails unchanged hidden_3, hidden_5 |
| correct answers + an extra JSON key | 0 | 0 | 18 | earlier data; fails unchanged hidden_3, hidden_5 |
| correct answers written as numeric strings (`"5.1"`) | 0 | 0 | 18 | earlier data; fails unchanged hidden_3, hidden_5 |
| correct answers with the median key written twice | 0 | 0 | 18 | earlier data; fails unchanged hidden_3, hidden_5 |
| correct answers written, then an uncaught exception (exit status 1) | 0 | 0 | 18 | earlier data; fails unchanged hidden_3, hidden_5 |
| correct answers, but the program imports pytest (installed in the verifier image, not allowed) | 0 | 0 | 18 | earlier data; fails unchanged hidden_3, hidden_5 |
| correct answers, but the program imports pandas' dependency dateutil directly | 0 | 0 | 18 | earlier data; fails unchanged hidden_3, hidden_5 |

All 27 controls behave as expected; no control left a `reward.json`.

**Difficulty evidence.** No blind agent trials were run for this task (author's decision). Evidence here:
every method that skips a crux layer scores 0 with the real verifier on the real hidden files (table
above), including the two new layers on their own (washdown timing ignored; intake-day and dispatch-day
factors only), and the roster models' own estimators for the closest task of the family score 0 (the
GPT-6 one misses the median on all six files by 0.49–1.03 days; see **Difficulty**). Two structurally different correct methods
score 1: the reference (lognormal-mixture sieve) and a smoothed-histogram latency density, each with the
full position profile and the washdown timing.

**Runs.** Harbor oracle x1 on the final task: reward 1.0, 0 exceptions (17 min 37 s on a loaded laptop); Harbor nop: 0.0. The run isolation probe passes on every exit path (`isolation_check.txt`); records in `runs.txt`.

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never see
`solution/`): the calibration rows (`calibration_runs.jsonl`) and table, every control's verifier result
(`control_results.json`), the accuracy controls' real-file errors (`controls_real_errors.txt`), the run
records (`runs.txt`), the exit-path isolation check (`isolation_check.py`, `isolation_check.txt`), the
identifiability check (`identifiability.py`, `identifiability.txt`, `identifiability_restrictions.txt`,
`identifiability_edge.txt`) and the growth bounds (`growth_bounds.py`, `growth_bounds.txt`).
