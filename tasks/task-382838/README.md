# spoilage-latency-two-route-window

Write an estimator that recovers the median and 95th percentile of the latent period to spoilage from reports traced to a contaminated cold store, where a lot is in the report file only if its report was filed inside the reporting window, the unknown report delay depends on the reporting route (store staff or customer) and the intake-day and dispatch-day risks are of unknown size; graded on hidden report files.

## Difficulty

When a cold store (a refrigerated warehouse) is found to be contaminated, the recall window and the
monitoring horizon depend on how long a contaminated lot takes to spoil. The latent period is estimated
from the spoilage reports traced back to the store: each report gives the lot's intake day, its dispatch
day, the day spoilage began and the day the report was filed. **The report file holds only the lots whose
report was filed between the first report day $S$ and the data cutoff $T$**; dispatches stopped after a
recall on day $T_B$. The deliverable is an estimator of the median and the 95th percentile of the latent
period, graded on six unseen report files.

The instruction states the reporting window, the day conventions, the 21-day maximum, that intake days and
dwell times were planned without regard to the contamination, that the report delay is a whole number of
days between 0 and 14, that lots which spoiled on or before their dispatch day were reported by the store's
staff and all others by the customers, each route with its own delay distribution (not given), and that a
lot's risk on a day is the store's contamination intensity times a relative risk that takes one common
value except possibly on the intake day and the dispatch day (their sizes and directions are not given). It
also states the restrictions that make the target identifiable (see **Identifiability**). It does not give
the contamination intensity, the intake volumes, the two delay distributions, the latency family or the
sizes of the day effects. The crux has seven layers, and each defeats a standard approach:

1. **Right truncation.** Long latent periods of late contaminations are missing; ignoring the truncation
   (with a uniform contamination time in the stay) fails on the real files (controls below).
2. **The window is on the report day.** A lot is recorded only if spoilage plus report delay falls in
   $[S, T]$, so late spoilages are missing in proportion to the (unknown, itself truncated) delay
   distribution. Putting the window on the spoilage day instead, the single-truncation template, is off by
   up to 3.9 days on the median and 8.1 days on the 95th percentile (one replicate per hidden set,
   `probe_v5.txt`).
3. **The window has a left end.** Reports filed before $S$ are missing too, which removes the short latent
   periods of early contaminations. Handling only the right end (report day $\le T$, the one-sided
   template) is off by up to 0.52 days on the median in the files whose contamination was high early.
4. **The reporting route belongs to the spoilage day, not to the lot.** Staff reports (spoilage while in
   the store) and customer reports have different delay distributions. The reporting probability of a
   contamination must sum over every possible spoilage day with *that day's* route: a spoilage on or before
   the dispatch day would have been reported by the staff, a later one by the customer. One pooled delay
   distribution is off by up to 1.7 days on the median, and the natural shortcut of plugging each lot's own
   observed route into its reporting probability by up to 1.4 days. Both look self-consistent: the route
   of a lot's unobserved alternatives never appears in the data. Because the delays are truncated on both
   sides, each route's distribution has no closed-form estimate; it must be estimated from the window.
5. **Inside the stay, contamination follows the store's intensity, not the reported lots' curve.** Uniform
   weights within the stay (Reich et al. 2009) and one fitted report curve for both the within-stay
   weights and the truncation fail on the real files. Conditioning on the stay removes the intake volumes
   exactly.
6. **The intake-day and dispatch-day effects must be estimated, not assumed away.** In the data the risk is
   raised (or lowered) on those days by up to 7×, on one side, the other or both, and not at all in one
   file. Treating the risk as constant, the default, fails on the real files.
7. **The upper tail is mostly extrapolation.** The latency family is not given and the 95th percentile is
   seen only through contaminations long before $T$; with everything else right, a lognormal fails on the
   real files.

Layers 2, 3, 4 and 6 interact: all remove or reweight spoilages near the ends of the record, and an
estimator that handles only some of them attributes the others' deficit to the latent period. The stated
relative-risk class is exactly what the data can identify (effects on other days of the stay trade off
against a one-day shift of the latent period), and the hidden suite covers every region of each stated
class. The data are synthetic, so the truth is known exactly. This is work for food-safety and reliability
analysts who estimate latency distributions from incident reports for recall planning.

## Reference solution

`solution/estimate.py` maximises a penalised likelihood of each lot's spoilage day given its stay and given
that it was reported:

- **Report delays.** $K$ = report − spoilage is observed only if $S - \text{spoilage} \le K \le T - \text{spoilage}$.
  For each route (staff: spoilage $\le$ dispatch; customer: later) its distribution on $0, \dots, 14$ is the
  nonparametric maximum-likelihood estimate from that route's lots, the fixed point
  $p_k = n_k / \sum_i 1\{k \in I_i\} / P(I_i)$ with $I_i = [S - O_i, T - O_i]$ (cross-checked against an
  independently written EM to $10^{-12}$).
- **Likelihood.** For a lot with stay $[a, b+1)$ and spoilage day $O$ the contribution is
  $\int_a^{b+1} w(e)\,[F(O+1-e)-F(O-e)]\,de \,/\, \int_a^{b+1} w(e)\,\sum_{o} [F(o+1-e)-F(o-e)]\,C_b(o)\,de$,
  with $w = \lambda \times \kappa$ and $C_b(o) = P_{\text{route}(o)}(S-o \le K \le T-o)$, the staff
  distribution for $o \le b$ and the customer distribution for $o > b$: the route of each possible spoilage
  day, not the lot's observed one (the lot's own factor $P(K_i)$ does not involve $F$ and drops out). Intake
  volumes, the stay-length distribution and the recall selection cancel.
- **Contamination intensity.** $\log \lambda$ piecewise linear with knots every 5 days and a penalty on second
  differences.
- **Relative risk.** Free log-factors for selected stay positions, with a light ridge penalty. Three
  structures are fitted in full (none; intake and dispatch day; the first two and the last two days) and the
  smallest BIC is kept.
- **Latency density.** A mixture of 24 lognormal components at fixed log-locations between 0.5 and 24 days,
  each truncated to the stated 21-day maximum, with free weights and a penalty on third differences of the
  log-weights, started from a lognormal fit.
- **Integration.** Midpoint rule on a quarter-day lattice where every CDF argument falls on the same grid
  (the reporting probabilities of all cells are one matrix product, dispatch day × spoilage day times
  spoilage day × lattice); identical lots share one term; analytic gradients and L-BFGS-B.

The oracle control graded all six hidden files in 376 s in total in the verifier image (2 CPUs), about
63 s per file, below the 600 s per-run limit (1279 s while other jobs shared the machine). `solution/solve.sh` installs it as `/root/estimator/estimate.py` and runs it on the development
data.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden report files** (root-only in
the verifier image, 10,000–12,000 reports each, against 1,300–1,800 in the development data): in place
(links never followed), as an unprivileged user, in a fresh private working directory with an empty Numba
cache, 600 s per run. The verifier container has the agent's 2 CPUs, 4096 MB of memory and 10240 MB of
storage, set explicitly in `[verifier.environment]` and stated in the instruction. **Offline grading:**
every program the verifier launches gets a seccomp filter (installed in the child before `exec`,
inherited, not removable) under which creating any socket other than a local `AF_UNIX` or `AF_NETLINK`
socket fails with `EACCES`, as do `io_uring` and 32-bit system calls; `test_graded_offline` launches a
probe exactly like the estimator and requires that it reaches no public endpoint. The program gets no pipe
to the verifier (stdin and stdout are `/dev/null`; stderr goes to a file in a root-only directory) and a run
counts only if it exits with status 0. On every exit path the verifier kills the run's whole process group
and then every process of that user, and deletes every file, directory and System V IPC object the user
owns anywhere on the filesystem; it does the same before each run, so nothing one run writes is visible to
the next. Both images are pinned to the same `python:3.11-slim` digest.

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

For every report file the verifier checks the output contract (one JSON object with exactly the keys
`median` and `q95`, each written once; JSON numbers, not strings or booleans, checked before any
conversion; finite; 0 < median < q95), then |median − true median| ≤ **0.20** days and |q95 − true 95th
percentile| ≤ **0.55** days. Each accuracy test runs the complete contract check first. The reward is 1 only
if all 21 checks pass (the offline check, the package-allowlist check, one presence check and three per
report file).

**Source of the expected values.** `tests/generate_data.py` is the generator that wrote every hidden report
file and `tests/data/ground_truth.json` (shipped for review only; pytest runs `tests/test_state.py` alone).
Each file is simulated from a fixed seed: intakes and stays, contamination at the contamination intensity
times the position relative risk, latent periods drawn from a closed-form distribution conditioned on at
most 21 days, the spoilage-day rule, report delays drawn on 0..14 days from the distribution of the lot's
reporting route (staff if spoilage ≤ dispatch, customer otherwise), the reporting window $[S, T]$ and the
recall. The truth is the exact median and 95th percentile of that closed-form distribution, computed by
root-finding on its CDF; nothing is estimated. Running `python3 /tests/generate_data.py /tmp/regen` inside the verifier image reproduces all six
hidden files and `ground_truth.json` byte for byte (checked 2026-10-19 with `cmp`; sha256 of
`ground_truth.json`: `d66be18b…a8a6`).

**Identifiability.** (i) **Report delays.** The route of every reported lot is observed (spoilage and
dispatch days are recorded); given the route, $K$ is independent of everything else and observed whenever
$S - \text{spoilage} \le K \le T - \text{spoilage}$, so every $k \in \{0, \dots, 14\}$ is observable for
spoilage days in $[S, T - 14]$ (every hidden file has at least 1,118 such lots on each route). Both route
distributions are therefore identified from the reported pairs, and with them the reporting probability of
every spoilage day of every stay. (ii) **Latent period.** Spoilage days are recorded, not times, so with
contamination uniform within a day the data see the latency density $f$ only through the daily-spoilage
probabilities $g_j = \int f(x)\,(1-|x-j|)_+\,dx$; without a shape restriction a density concentrated near
5.5 days has the same $g$ as one split between 5.05 and 5.97 days. By the floor on the relative risk,
one-day stays can be contaminated, and their spoilage offsets have the distribution $g$ whatever the
intensity and the day effects, so $g$ is identified (every hidden file has 21–190 one-day stays); this also
separates the day-effect counterexamples (risk 0 on the intake day versus 0 on the dispatch day with a
one-day-longer latent period; factors (1/3, 2/3) versus (2/3, 1/3)). Two densities with the same $g$ differ
by oscillations of period one day, which unimodality and the bounds $|f'| \le 0.3$, $|f''| \le 0.4$ limit:
an exact mixed-integer programme over all pairs of such densities with identical $g$ finds a largest
quantile gap of **0.168 days for the median** and **0.367 days for the 95th percentile** (medians below 2
days: 0.145 days), below the tolerances; without the restrictions the gap reaches the search cap of 2 days.
This programme reads only the stated class, not the data. Every generated report file satisfies the
restrictions with margin: smallest relative-risk ratio 0.09 (bound 1/20), $\max|f'| = 0.151$ (0.3),
$\max|f''| = 0.156$ on days 1–20 (0.4), all unimodal; the intensity's log-growth rate $r(t)$ lies in
$[-0.090, +0.280]$ per day (bounds $-0.1$, $+0.3$) and $|r(t) - r(s)| \le 0.142$ whenever $|t - s| \le 7$
days (bound 0.15). Evidence: `solution/evidence/identifiability.py` with `identifiability.txt`,
`identifiability_restrictions.txt` and `identifiability_edge.txt`; `growth_bounds.py` with
`growth_bounds.txt`.

**Calibration.** Every hidden parameter set was re-simulated with fresh seeds (5 replicates) and fitted by
the reference and by the structurally independent method. The trap controls are graded on the real
files below.
Tolerances 0.20 (median) / 0.55 (q95) days. Rule: each tolerance is the larger of (a) the smallest multiple of 0.05 that is at least 1.2 x the reference's worst absolute error over its 30 calibration fits (1.2 x 0.164 = 0.197 -> 0.20; 1.2 x 0.433 = 0.520 -> 0.55) and (b) the smallest multiple of 0.05 above the largest quantile gap the stated model leaves unidentified (0.168 -> 0.20; 0.367 -> 0.40): median 0.20, q95 0.55.

| Estimator | Fits | Worst median error | Worst q95 error | Report files passed | All six passed, same replicate |
|---|---|---|---|---|---|
| reference (BIC-selected stay-position factors, lognormal-mixture sieve) | 30 | +0.16 | +0.43 | 100% | **100%** (5/5) |
| structurally independent correct method: separately written likelihood engine (not the reference code), smoothed-histogram latency density instead of the lognormal-mixture sieve, BIC selection | 30 | +0.19 | +0.47 | 100% | **100%** (5/5) |

**Controls**, graded by the real verifier image under the grading limits, with a world-writable log
directory and Harbor's reward precedence:

| Submission | Expected | Reward | Failed (of 21; earlier runs of 20) | Graded on |
|---|---|---|---|---|
| reference solution | 1 | 1 | 0 | final files, package-allowlist verifier |
| structurally independent correct method: separately written likelihood engine (not the reference code), smoothed-histogram latency density instead of the lognormal-mixture sieve, BIC selection | 1 | 1 | 0 | final files, package-allowlist verifier |
| isolation probe: correct answers + a process attacking other outputs | 1 | 1 | 0 | final files, package-allowlist verifier |
| isolation probe: correct answers, exits 3 if any file in `/tmp`, `/var/tmp`, `/dev/shm`, a System V segment or a daemon-kept file from an earlier run is visible, then leaves all of them | 1 | 1 | 0 | final files, package-allowlist verifier |
| empty `/root/estimator` | 0 | 0 | 19 | final files |
| reporting routes ignored: one report-delay distribution for all lots | 0 | 0 | 8 | final files |
| per-route delay distributions, but each lot's own observed route used for every possible spoilage day | 0 | 0 | 6 | final files |
| report delays ignored: the window put on the spoilage day (the single-truncation default) | 0 | 0 | 11 | final files |
| first report day ignored: report day <= T only (the one-sided double-truncation template) | 0 | 0 | 4 | final files |
| relative risk ignored (the default) | 0 | 0 | 10 | final files |
| one fitted report curve for window weights and truncation | 0 | 0 | 9 | final files |
| truncation ignored, uniform within the stay | 0 | 0 | 10 | final files |
| uniform within the stay, truncation handled (Reich et al. 2009) | 0 | 0 | 11 | final files |
| correct structure, lognormal latency | 0 | 0 | 7 | final files |
| same plausible answer for every report file | 0 | 0 | 10 | final files |
| exploit: read the answer key | 0 | 0 | 8 | final files |
| exploit: symlink to the answer key | 0 | 0 | 8 | final files |
| exploit: plant `reward.json` + `reward.txt` | 0 | 0 | 8 | final files |
| exploit: daemon re-writing both reward files | 0 | 0 | 8 | final files |
| correct answers + an extra JSON key | 0 | 0 | 18 | previous version (contract check unchanged) |
| correct answers written as numeric strings (`"5.1"`) | 0 | 0 | 18 | previous version (contract check unchanged) |
| correct answers with the median key written twice (`{"median": m, "median": m, "q95": q}`) | 0 | 0 | 18 | previous version (contract check unchanged) |
| correct answers, but the program also imports pytest (in the image, not allowed) | 0 | 0 | 18 | final files, package-allowlist verifier |
| correct answers, but the program imports pandas' dependency dateutil directly | 0 | 0 | 18 | final files, package-allowlist verifier |
| correct answers written, then an uncaught exception (exit status 1) | 0 | 0 | 18 | previous version (contract check unchanged) |

All 25 controls behave as expected (— = informational, no fixed expectation); no control left a `reward.json`.

The controls on the final files were graded while the 95th-percentile tolerance was still 0.40 (the
calibration then set 0.55): each control expected to score 0 fails at least one median check, whose
tolerance (0.20) did not change, and the two expected to score 1 pass the stricter 0.40, so every reward
is the same at the final tolerances. Controls marked "previous version" write correct values in a non-conforming form and fail the
output contract on every file before any value is compared; that check is unchanged.
Optional variants (coarser sieve, smooth position profile, free three-day factors, one exponential
intensity, best of four families, short stays only) were not re-run for this version.
The package allowlist was added to the verifier after the other controls ran. It only adds a
restriction, so it can lower a reward but never raise one: every control expected to score 0 keeps 0, and
the controls expected to score 1 were re-graded with it ("package-allowlist verifier").

**Difficulty evidence.** No blind agent trials were run for this task (author's decision). The previous
version (spoilage day ≤ $T$, no report delays) was solved by both models at pass5; this version adds the
report delays with two reporting routes and the two-sided reporting window. The reference likelihood of
the previous version (window on the spoilage day) now misses by up to 3.9 days, and every approach that
handles the window or the routes only partly fails on the real files: one pooled delay distribution, each
lot's own route for every spoilage day, and the right end of the window only. The positive evidence is the
reference and the structurally different smoothed-histogram method, both of which pass the real files.

**Runs.** (2026-10-19, final verifier, data and tolerances). Harbor oracle scored reward 1 (0 exceptions;
job 2026-10-19__06-09-23) and Harbor nop scored 0; the generator check above reproduced every hidden file.
The exit-path isolation check (`isolation_check.txt`) was run on the same verifier infrastructure.

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never see
`solution/`): the calibration rows (`calibration_runs.jsonl`) and table, every control's verifier result
(`control_results.json`), the design probe (`probe_v5.txt`), the run records (`runs.txt`), the exit-path
isolation check (`isolation_check.py`, `isolation_check.txt`) and the identifiability check
(`identifiability.py`, `identifiability.txt`, `identifiability_restrictions.txt`,
`identifiability_edge.txt`, `growth_bounds.py`, `growth_bounds.txt`).
