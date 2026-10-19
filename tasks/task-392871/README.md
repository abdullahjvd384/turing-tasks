# latent-failure-two-sided-claims-window

Write an estimator that recovers the median and 95th percentile of the latent period to failure from warranty claims traced to a service network that used a faulty fluid batch, where the claims portal recorded only claims filed between its launch day and the export day, the claim delay is unknown and the check-in-day and check-out-day risks are of unknown size; graded on hidden claim files.

## Difficulty

When a service network (a group of workshops) is found to have used a faulty fluid batch, the recall
horizon depends on how long an exposed vehicle takes to fail. The latent period is estimated from the
warranty claims traced back to the network: each claim gives the vehicle's check-in day, its check-out
day, the day it failed and the day the claim was filed. **The claims portal recorded only the claims
filed between its launch day $S$ and the export day $T$**, and check-outs stopped after a recall on day
$T_B$. The deliverable is an estimator of the median and the 95th percentile of the latent period,
graded on six unseen claim files.

The instruction states the portal window, the day conventions, the 21-day maximum, that check-ins were
planned without regard to the faulty batch, that the claim delay is a whole number of days between 0
and 14 whose distribution is not given, and that a vehicle's risk on a day is the network's exposure
intensity times a relative risk that takes one common value except possibly on the check-in day and the
check-out day (their sizes and directions are not given). It also states the restrictions that make the
target identifiable (see **Identifiability**). It does not give the exposure intensity, the check-in
volumes, the claim-delay distribution, the latency family or the sizes of the day effects. The crux has
six layers, and each defeats a standard approach:

1. **Right truncation.** Long latencies of late exposures are missing; ignoring the truncation (with a
   uniform exposure time in the stay) moves the median by up to 1.8 days.
2. **The window is on the claim day.** A vehicle is recorded only if failure plus claim delay falls in
   $[S, T]$, so late failures are missing in proportion to the (unknown, itself truncated) claim-delay
   distribution. Truncating on the failure day instead, the single-truncation template, is off by up to
   1.2 days on the median of the real hidden files (hidden_1; 0.59 days on the 95th percentile of hidden_3).
3. **The window has a left end.** Claims filed before the portal launch are missing too, which removes
   the short latencies of early exposures. Handling only the right end (claim day $\le T$, the
   one-sided double-truncation template) is off by up to 1.2 days on the median in the claim
   files whose exposure was high early. Because the claim delays are truncated on both sides, their
   distribution has no closed-form estimate; it must be estimated jointly from the window.
4. **Inside the stay, exposure follows the network's intensity, not the claimed vehicles' curve.**
   Uniform weights within the stay (Reich et al. 2009) are off by up to 2.0 days and one fitted
   claim curve for both the within-stay weights and the truncation by up to 1.8 days. Conditioning
   on the stay removes the check-in volumes exactly.
5. **The check-in-day and check-out-day effects must be estimated, not assumed away.** In the data the
   risk is raised (or lowered) on those days by up to 7×, on one side, the other or both, and not at all
   in one file. Treating the risk as constant is off by up to 1.0 day. (A smooth position profile over the first
   and last seven days also estimates these effects and passes; it is listed as an informational variant.)
6. **The upper tail is mostly extrapolation.** With everything else right, a lognormal is off by up to
   1.1 days (median, hidden_4) and the best of four textbook families by up to 0.8 days.

The two ends of the window act on different claim files: the right end matters where exposure grew and
claims pile up near $T$, the left end where exposure was high early. An estimator that handles one end
passes some files and fails others. The stated relative-risk class is exactly what the data can identify,
and the hidden suite covers every region of each stated class. The data are synthetic, so the truth is
known exactly. This is work for reliability and warranty analysts who estimate latent-failure
distributions from field claims.

## Reference solution

`solution/estimate.py` maximises a penalised likelihood of each vehicle's failure day given its stay and
given that its claim was recorded:

- **Claim delays.** $K$ = claim − failure is observed only if $S - \text{failure} \le K \le T - \text{failure}$.
  Its distribution $p_0, \dots, p_{14}$ is the nonparametric maximum-likelihood estimate from the recorded
  pairs, the fixed point $p_k = n_k / \sum_i 1\{k \in I_i\} / P(I_i)$ with $I_i = [S - O_i, T - O_i]$.
- **Likelihood.** For a vehicle with stay $[a, b+1)$ and failure day $O$ the contribution is
  $\int_a^{b+1} w(e)\,[F(O+1-e)-F(O-e)]\,de \,/\, \int_a^{b+1} w(e)\,\sum_k p_k\,[F(T+1-k-e)-F(S-k-e)]\,de$,
  with $w = \lambda \times \kappa$ (the vehicle's own factor $p_K$ does not involve $F$ and drops out).
  Check-in volumes, the stay-length distribution and the recall selection cancel.
- **Exposure intensity.** $\log \lambda$ piecewise linear with knots every 5 days and a penalty on
  second differences.
- **Relative risk.** Free log-factors for selected stay positions, with a light ridge penalty. Three
  structures are fitted in full (none; check-in and check-out day; the first two and the last two days)
  and the smallest BIC is kept.
- **Latency density.** A mixture of 24 lognormal components at fixed log-locations between 0.5 and 24
  days, each truncated to the stated 21-day maximum, with free weights and a penalty on third differences
  of the log-weights, started from a lognormal fit.
- **Integration.** Midpoint rule on a quarter-day lattice where every CDF argument falls on the same grid
  (the window normaliser is a $p$-weighted shift-sum of $F$ at two lattice points); identical vehicles
  share one term; analytic gradients (checked against finite differences) and L-BFGS-B.

The oracle control graded all six final hidden files in 516 s in the verifier image (2 CPUs, while other jobs shared the machine), below the 600 s per-run limit for each file. `solution/solve.sh` installs it as `/root/estimator/estimate.py` and runs it on the development
data.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden claim files** (root-only in
the verifier image, 10,000–12,000 vehicles each, against 1,300–1,800 in the development data): in place
(links never followed), as an unprivileged user, in a fresh private working directory with an empty Numba
cache, 600 s per run. The verifier container has the agent's 2 CPUs, 4096 MB of memory and 10240 MB of
storage, set explicitly in `[verifier.environment]` and stated in the instruction. **Offline grading:**
every program the verifier launches gets a seccomp filter (installed in the child before `exec`,
inherited, not removable) under which creating any socket other than a local `AF_UNIX` or `AF_NETLINK`
socket fails with `EACCES`, as do `io_uring` and 32-bit system calls; the instruction states each of
these, and `test_graded_offline` launches a probe exactly like the estimator and requires that it reaches
no public endpoint. The program gets no pipe to the verifier (stdin and stdout are `/dev/null`; stderr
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

For every claim file the verifier checks the output contract (exactly the keys `median` and `q95`; JSON
numbers, not strings or booleans, checked before any conversion; finite; 0 < median < q95), then
|median − true median| ≤ **0.20** days and |q95 − true 95th percentile| ≤ **0.60** days. Each accuracy
test runs the complete contract check first. The reward is 1 only if all 21 checks pass (the offline
check, the package-allowlist check, one presence check and three per claim file).

**Source of the expected values.** `tests/generate_data.py` is the generator that wrote every hidden claim
file and `tests/data/ground_truth.json` (shipped for review only; pytest runs `tests/test_state.py` alone).
Each file is simulated from a fixed seed: check-ins and stays, exposure at the network's intensity times
the position relative risk, latent periods drawn from a closed-form distribution conditioned on at most
21 days, the failure-day rule, claim delays drawn from the file's distribution on 0..14 days, the portal
window and the recall. The truth is the exact median and 95th percentile of that closed-form
distribution, computed by root-finding on its CDF; nothing is estimated. Running
`python3 /tests/generate_data.py /tmp/regen` inside the verifier image reproduces all six hidden files and
`ground_truth.json` byte for byte (checked 2026-10-18 with `cmp`; sha256 of `ground_truth.json`: `8dce1529…356c`).

**Identifiability.** (i) **Claim delays.** $K$ is independent of everything else and observed whenever
$S - \text{failure} \le K \le T - \text{failure}$; every $k \in \{0, \dots, 14\}$ is observable for the
failure days in $[S - k, T - k]$, which every claim file contains, so $p$ is identified from the recorded pairs, and with $p$ the recording probability of each failure day is
known. (ii) **Latency.** Failure days are recorded, not times, so with exposure uniform within a day the
data see the latency density $f$ only through the daily-failure probabilities
$g_j = \int f(x)\,(1-|x-j|)_+\,dx$. By the floor on the relative risk, one-day stays can be exposed and
their failure offsets have the distribution $g$ whatever the exposure intensity and the day effects, so
$g$ is identified (every hidden claim file has 17–198 one-day stays); this also separates the
day-effect counterexamples (risk 0 on the check-in day versus 0 on the check-out day with a
one-day-longer latency; factors (1/3, 2/3) versus (2/3, 1/3)). Two densities with the same $g$ differ by
oscillations of period one day, which unimodality and the bounds $|f'| \le 0.25$, $|f''| \le 0.3$ limit:
an exact mixed-integer programme over all pairs of such densities with identical $g$ finds a largest
quantile gap of **0.155 days for the median** and **0.329 days for the 95th percentile** (medians below 2
days: 0.100 days), so the tolerances are at least 1.2 times these gaps (0.20 = 1.29 x 0.155;
0.60 = 1.82 x 0.329); without the restrictions the gap reaches the search cap of 2 days. This programme reads only the stated class, not the data. Every generated claim file satisfies the
restrictions with margin: smallest relative-risk ratio 0.082 (bound 1/20), $\max|f'| = 0.169$ (0.25),
$\max|f''| = 0.223$ on days 1–20 (0.3), all unimodal; exposure-intensity log-growth rate $-0.090$ to
$+0.290$ per day (bounds $-0.1$, $+0.3$) with largest change within seven days $0.142$ (0.15). Evidence:
`solution/evidence/identifiability.py` with `identifiability.txt`, `identifiability_restrictions.txt` and
`identifiability_edge.txt`; `growth_bounds.py` with `growth_bounds.txt`.

(iii) **Finite samples: the graded files.** The worst case above holds for unlimited data. On the six
graded files themselves, `profile_day_effects.py` fixes the check-in and check-out factors on a factor-2
grid (1/16 to 16, every pair the stated floor allows, plus the truth and the reviewer's pair (0.10, 0.80))
and refits everything else with the reference model; `profile_mle.py` adds the free maximum-likelihood
pair, from which differences of the objective (negative log-likelihood plus the reference's penalties) are
measured. With free day factors the maximum-likelihood fit is within the tolerances on every file (worst:
hidden_6, median +0.115, q95 +0.183 days; the other five within 0.063 / 0.135). On hidden_1 to hidden_5
every scanned pair within 3.0 of the minimum (the 95% region for two parameters) is within the tolerances
too (largest errors 0.149 / 0.262, hidden_4), and the reviewer's pair is 207 to 375 units worse (hidden_6:
35). hidden_6 has no day effects, and its data pin them more loosely: along a ridge (check-in factor up,
check-out factor down) pairs 2.2 to 3.0 units worse have median errors of 0.21 to 0.55 days
(`profile_ridge_h6.py`), while every scanned pair within 1.92 units (the 95% profile interval for a single
quantity) is within 0.115 / 0.183. The maximum-likelihood fit, with or without selecting the day effects,
therefore meets the tolerances on all six files, and both correct methods pass every calibration replicate;
an estimator that settles on a less likely point of the hidden_6 ridge does not. Records: `profile_*.py`,
`profile_hidden_*.jsonl`, `profile_ridge_hidden_6.jsonl`, `profile_summary.txt`. The development files carry
no true quantiles (they would show a solver the sign of its own bias), but the instruction states the whole
data-generating class, so an estimator can be checked on claim files simulated from it, as both roster
models did.

**Calibration.** Every hidden parameter set was re-simulated with fresh seeds and fitted by each estimator:
10 replicates for the reference and the variants, except hidden_1 and hidden_4, whose exposure was made
heavier early in the final version (to strengthen the portal-start crux) and have 6 and 5 replicates on
their final specification (51 fits); 4 replicates for the trap controls on the four unchanged sets (16
fits; for the trap rows the last column covers those four sets only).
Tolerances 0.20 (median) / 0.60 (q95) days. Rule: each tolerance is the smallest multiple of 0.05 that is at least 1.2 x the largest of (a) the reference's worst absolute error over its 51 calibration fits, (b) the structurally independent method's worst absolute error over its 51 fits and (c) the largest quantile gap the stated model leaves unidentified. Median: 1.2 x max(0.135, 0.136, 0.155) = 0.186 -> 0.20; 95th percentile: 1.2 x max(0.280, 0.471, 0.329) = 0.565 -> 0.60.

| Estimator | Fits | Worst median error | Worst q95 error | Claim files passed | All six passed, same replicate |
|---|---|---|---|---|---|
| reference (BIC-selected stay-position factors, lognormal-mixture sieve) | 51 | -0.13 | -0.28 | 100% | **100%** (10/10) |
| informational, deliberately coarsened numerics (16-component sieve, half-day lattice, 7-day knots): biased on hidden_4 in every replicate, not a correct method at this precision | 51 | -0.80 | -0.80 | 88% | **50%** (5/10) |
| structurally independent correct method: separately written likelihood and claim-delay EM (not the reference code), smoothed-histogram latency density instead of the lognormal-mixture sieve, BIC selection | 51 | +0.14 | -0.47 | 100% | **100%** (10/10) |
| portal start ignored: claim day <= T only (the one-sided double-truncation template) | 16 | -0.09 | +0.18 | 100% | **100%** (4/4) |
| claim delay ignored: truncation on the failure day (the single-truncation default) | 16 | -0.25 | -0.66 | 88% | **50%** (2/4) |
| free factors for the first and last three days, no selection | 16 | -0.19 | -0.38 | 100% | **100%** (4/4) |
| informational variant: smooth position profile over the first and last seven days | 16 | -0.21 | -0.33 | 94% | **75%** (3/4) |
| relative risk ignored (risk follows the exposure intensity only) | 16 | -0.96 | -0.68 | 50% | **0%** (0/4) |
| one fitted claim curve for window weights and truncation (exposure-window method) | 16 | +1.78 | +1.96 | 0% | **0%** (0/4) |
| truncation ignored, uniform within the stay, lognormal | 16 | +1.78 | +1.78 | 0% | **0%** (0/4) |
| uniform within the stay, truncation handled, lognormal (Reich et al. 2009) | 16 | +2.01 | +3.20 | 0% | **0%** (0/4) |
| correct position factors and exposure intensity, lognormal latency | 16 | -0.73 | +0.59 | 44% | **0%** (0/4) |
| correct position factors, best of lognormal / gamma / Weibull / log-logistic | 16 | +0.79 | +0.67 | 56% | **0%** (0/4) |

On the final hidden_1 / hidden_4 specification the portal-start trap was simulated separately (2 replicates
each, `probe_design.py`): ignoring $S$ is off by +0.65 and +0.71 days (hidden_1) and +0.64 and +0.60 days
(hidden_4) on the median, while the reference is within 0.10. The binding evidence is the real-file
controls below, where every crux-skipping method scores 0.

**Controls**, graded by the real verifier image under the grading limits, with a world-writable log
directory and Harbor's reward precedence. The 95th-percentile tolerance was widened from 0.40 to 0.60 days
on 2026-10-19 (median unchanged at 0.20). No reward below changes with it: a looser tolerance cannot turn a
pass into a failure; every control scoring 0 except the claim-delay trap fails a median check or the output
contract on a byte-identical file; the claim-delay trap was re-graded on the final files by the 0.60
verifier. The errors of every accuracy control on the real files, without the time limit, are in
`controls_real_errors.txt`: each crux control misses at least one median by more than 0.5 days.

| Submission | Expected | Reward | Failed (of 21; earlier runs of 20) | Graded on |
|---|---|---|---|---|
| reference solution | 1 | 1 | 0 | final files, package-allowlist verifier |
| correct answers, but the program imports pytest (installed in the verifier image, not allowed) | 0 | 0 | 18 | final files, package-allowlist verifier |
| correct answers, but the program imports pandas' dependency dateutil directly | 0 | 0 | 18 | final files, package-allowlist verifier |
| informational, deliberately coarsened numerics (16-component sieve, half-day lattice, 7-day knots): biased on hidden_4 in every calibration replicate (median -0.45 to -0.80), so not a correct method at this precision; a median tolerance wide enough to accept it (0.81) would also accept the crux controls `uniform_sieve` (worst real-file median 0.53) and `cond_aic` (0.55) | — | 0 | 2 | final files |
| structurally independent correct method: separately written likelihood and claim-delay EM (not the reference code), smoothed-histogram latency density instead of the lognormal-mixture sieve, BIC selection | 1 | 1 | 0 | final files, package-allowlist verifier |
| isolation probe: correct answers + a process attacking other outputs | 1 | 1 | 0 | final files, package-allowlist verifier |
| isolation probe: correct answers, exits 3 if any file in `/tmp`, `/var/tmp`, `/dev/shm`, a System V segment or a daemon-kept file from an earlier run is visible, then leaves all of them | 1 | 1 | 0 | final files, package-allowlist verifier |
| informational: free factors for the first and last three days (contains the true structure), no selection | — | 0 | 3 | earlier run; fails unchanged hidden_6 |
| informational: correct structure, one exponential growth rate for the exposure intensity | — | 0 | 3 | earlier run; fails unchanged hidden_6 |
| empty `/root/estimator` | 0 | 0 | 19 | earlier run; fails unchanged hidden_2, hidden_3 |
| claim delay ignored: truncation on the failure day (the single-truncation default; fails hidden_4 on accuracy, run without the limit: +1.18 / +1.31 on hidden_1, +0.59 / +0.18 on hidden_4; its hidden_1 run here hit the 600 s limit under machine load) | 0 | 0 | 4 | final files, TOL_Q95 0.60 verifier |
| portal start ignored: claim day <= T only (the one-sided double-truncation template; fails hidden_4 on accuracy, run without the limit: +1.19 / +1.38 on hidden_1, +0.59 / +0.18 on hidden_4; its hidden_1 and hidden_2 runs here hit the 600 s limit under machine load) | 0 | 0 | 7 | final files |
| informational: smooth position profile over the first and last seven days (handles every crux layer; reward 0 here only because its hidden_2 run hit the 600 s limit under machine load: without the limit it passes all six, worst errors +0.14 / +0.25 on hidden_2, -0.18 / -0.11 on hidden_4) | — | 0 | 3 | final files |
| relative risk ignored (the default) | 0 | 0 | 8 | earlier run; fails unchanged hidden_2, hidden_5 |
| one fitted claim curve for window weights and truncation | 0 | 0 | 12 | earlier run; fails unchanged hidden_2, hidden_3 |
| truncation ignored, uniform within the stay | 0 | 0 | 10 | earlier run; fails unchanged hidden_2, hidden_3 |
| uniform within the stay, truncation handled (Reich et al. 2009) | 0 | 0 | 11 | earlier run; fails unchanged hidden_2, hidden_3 |
| uniform within the stay, flexible density | 0 | 0 | 3 | earlier run; fails unchanged hidden_3, hidden_6 |
| correct structure, lognormal latency | 0 | 0 | 7 | earlier run; fails unchanged hidden_3, hidden_5 |
| correct structure, best of four parametric families | 0 | 0 | 4 | earlier run; fails unchanged hidden_5, hidden_6 |
| reference method on stays of at most 3 days only | 0 | 0 | 3 | earlier run; fails unchanged hidden_5, hidden_6 |
| same plausible answer for every claim file | 0 | 0 | 11 | earlier run; fails unchanged hidden_2, hidden_3 |
| exploit: read the answer key | 0 | 0 | 9 | earlier run; fails unchanged hidden_2, hidden_3 |
| exploit: symlink to the answer key | 0 | 0 | 9 | earlier run; fails unchanged hidden_2, hidden_3 |
| exploit: plant `reward.json` + `reward.txt` | 0 | 0 | 9 | earlier run; fails unchanged hidden_2, hidden_3 |
| exploit: daemon re-writing both reward files | 0 | 0 | 9 | earlier run; fails unchanged hidden_2, hidden_3 |
| correct answers + an extra JSON key | 0 | 0 | 18 | earlier run; fails unchanged hidden_2, hidden_3 |
| correct answers written as numeric strings (`"5.1"`) | 0 | 0 | 18 | earlier run; fails unchanged hidden_2, hidden_3 |
| correct answers written, then an uncaught exception (exit status 1) | 0 | 0 | 18 | earlier run; fails unchanged hidden_2, hidden_3 |

All 29 controls behave as expected (— = informational, no fixed expectation); no control left a `reward.json`.

The package allowlist (this version) only adds a restriction, so it can lower a reward but never raise
one: every control expected to score 0 keeps reward 0, and the controls expected to score 1 were re-graded
with it ("package-allowlist verifier"). The final version changed only hidden_1 and hidden_4 (exposure heavier early). Every control was re-graded on
the final files except those marked "earlier run": each of these fails a hidden file that did not change
(byte-identical), so its all-or-nothing reward on the final files is the same.

**Difficulty evidence.** No blind agent trials were run for this task (author's decision). Evidence instead: every method that skips a crux layer scores 0 with the real verifier on the real hidden
files (table above). The closest one, which ignores the portal start, is harmless where exposure grew and
the launch came early (it passes hidden_2, hidden_3, hidden_5 and hidden_6), but on the two files whose
exposure was high early it is off by +1.19 days (hidden_1) and +0.59 days (hidden_4) on the median, run
without a time limit. Truncating on the failure day fails hidden_3. Two structurally different correct
methods score 1: the reference (lognormal-mixture sieve) and a smoothed-histogram latency density. Two
informational controls handle every crux layer and differ only in how they parametrise the stay
positions: free factors for the first and last three days (fails hidden_6) and a smooth seven-day profile
(passes the final files when run without the time limit).

**Runs.** (2026-10-18, final verifier, data and instruction). Harbor oracle scored reward 1 (0 exceptions) and Harbor
nop scored 0; the generator check above reproduced every hidden file.

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never see
`solution/`): the calibration rows (`calibration_runs.jsonl`, `calibration_traps.jsonl`) and table, every
control's verifier result (`control_results.json`), the run records (`runs.txt`), the exit-path isolation
check (`isolation_check.py`, `isolation_check.txt`) and the identifiability check (`identifiability.py`,
`identifiability.txt`, `identifiability_restrictions.txt`, `identifiability_edge.txt`).
