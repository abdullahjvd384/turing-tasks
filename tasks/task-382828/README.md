# plant-disease-latency-surveillance-window

Write an estimator that recovers the median and 95th percentile of the latent period from infection to symptoms in nursery plants exposed to a contaminated irrigation supply, from plant-health reports traced to the nursery, where the surveillance database recorded only reports filed between its start day and the export day, the report delay is unknown and the arrival-day and dispatch-day risks are of unknown size; graded on hidden report files.

## Difficulty

When a plant nursery's irrigation supply is found to carry a waterborne pathogen (for example
*Phytophthora* or *Ralstonia* in recirculated water), the trace-forward horizon for plants already sold
depends on how long an infected plant takes to show symptoms. The latent period is estimated from the
plant-health reports traced back to the nursery: each report gives the plant's arrival day, its dispatch
day, the day symptoms appeared and the day the report was filed. **The surveillance database recorded
only the reports filed between its start day $S$ and the export day $T$**, and dispatches stopped after a
quarantine order on day $T_B$. The deliverable is an estimator of the median and the 95th percentile of the latent period,
graded on six unseen report files.

The instruction states the surveillance window, the day conventions, the 21-day maximum, that arrivals were
planned without regard to the pathogen, that the report delay is a whole number of days between 0
and 14 whose distribution is not given, and that a plant's risk on a day is the nursery's exposure
intensity times a relative risk that takes one common value except possibly on the arrival day and the
dispatch day (their sizes and directions are not given). It also states the restrictions that make the
target identifiable (see **Identifiability**). It does not give the exposure intensity, the arrival
volumes, the report-delay distribution, the latency family or the sizes of the day effects. The crux has
six layers, and each defeats a standard approach:

1. **Right truncation.** Long latencies of late infections are missing. Ignoring the truncation (with a
   uniform infection time in the stay and a lognormal) fails all six hidden files in the
   real verifier.
2. **The window is on the report day.** A plant is recorded only if symptom day plus report delay falls in
   $[S, T]$, so late onsets are missing in proportion to the (unknown, itself truncated) report-delay
   distribution. Truncating on the symptom day instead, the single-truncation template, fails
   hidden_1, hidden_2, hidden_3, hidden_4.
3. **The window has a left end.** Reports filed before the surveillance start are missing too, which
   removes the short latencies of early infections. Handling only the right end (report day $\le T$, the
   one-sided double-truncation template) scores 0 in the real verifier (its hidden_1, hidden_2 and
   hidden_4 runs hit the 600 s limit while other jobs loaded the machine); run on the real files without a
   time limit it is off
   by +1.04 / +1.14 days on hidden_1 and +0.49 / +0.77 days on hidden_4 (median / 95th percentile), the two files whose
   exposure was high early. Because the report delays are truncated on both sides, their distribution
   has no closed-form estimate; it must be estimated jointly from the window.
4. **Inside the stay, infection follows the nursery's intensity, not the reported plants' curve.**
   Uniform weights within the stay (Reich et al. 2009) and one fitted report curve for both the
   within-stay weights and the truncation each fail all six files.
   Conditioning on the stay removes the arrival volumes exactly.
5. **The arrival-day and dispatch-day effects must be estimated, not assumed away.** In the data the
   risk is raised (or lowered) on those days by up to 7×, on one side, the other or both, and not at all
   in one file. Treating the risk as constant fails hidden_1, hidden_2, hidden_4, hidden_5.
6. **The upper tail is mostly extrapolation.** With everything else right, a lognormal latency fails
   hidden_1, hidden_3, hidden_4, hidden_5 and the best of four textbook families fails hidden_5.

The two ends of the window act on different report files: the right end matters where exposure grew and
reports pile up near $T$, the left end where exposure was high early. An estimator that handles one end
passes some files and fails others. The stated relative-risk class is exactly what the data can identify,
and the hidden suite covers every region of each stated class. The data are synthetic, so the truth is
known exactly. This is work for plant-health epidemiologists who estimate latent periods
from trace-forward surveillance reports.

## Reference solution

`solution/estimate.py` maximises a penalised likelihood of each plant's symptom day given its stay and
given that its report was recorded:

- **Report delays.** $K$ = report − symptom is observed only if $S - \text{symptom} \le K \le T - \text{symptom}$.
  Its distribution $p_0, \dots, p_{14}$ is the nonparametric maximum-likelihood estimate from the recorded
  pairs, the fixed point $p_k = n_k / \sum_i 1\{k \in I_i\} / P(I_i)$ with $I_i = [S - O_i, T - O_i]$.
- **Likelihood.** For a plant with stay $[a, b+1)$ and symptom day $O$ the contribution is
  $\int_a^{b+1} w(e)\,[F(O+1-e)-F(O-e)]\,de \,/\, \int_a^{b+1} w(e)\,\sum_k p_k\,[F(T+1-k-e)-F(S-k-e)]\,de$,
  with $w = \lambda \times \kappa$ (the plant's own factor $p_K$ does not involve $F$ and drops out).
  Arrival volumes, the stay-length distribution and the quarantine selection cancel.
- **Exposure intensity.** $\log \lambda$ piecewise linear with knots every 5 days and a penalty on
  second differences.
- **Relative risk.** Free log-factors for selected stay positions, with a light ridge penalty. Three
  structures are fitted in full (none; arrival and dispatch day; the first two and the last two days)
  and the smallest BIC is kept.
- **Latency density.** A mixture of 24 lognormal components at fixed log-locations between 0.5 and 24
  days, each truncated to the stated 21-day maximum, with free weights and a penalty on third differences
  of the log-weights, started from a lognormal fit.
- **Integration.** Midpoint rule on a quarter-day lattice where every CDF argument falls on the same grid
  (the window normaliser is a $p$-weighted shift-sum of $F$ at two lattice points); identical plants
  share one term; analytic gradients (checked against finite differences) and L-BFGS-B.

The oracle control graded all six final hidden files in 404 s in total in the verifier image (2 CPUs; 605 s in total while other jobs shared the machine), far below the 600 s per-run limit for each file. `solution/solve.sh` installs it as `/root/estimator/estimate.py` and runs it on the development
data.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden report files** (root-only in
the verifier image, 10,000–12,000 plants each, against 1,300–1,800 in the development data): in place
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

**Reward path.** Harbor creates `/logs/verifier` world-writable and reads `reward.json` before
`reward.txt`. Before any submitted code runs, `tests/test.sh` and the test module make the directory
root-owned and not writable by the runner and delete any planted reward files. After pytest, when every
runner process is dead, the script deletes them again and writes the only reward to `reward.txt`: 1 if
pytest exits 0, 0 if it exits 1; any other status is a verifier fault (no reward, loud failure).

For every report file the verifier checks the output contract (exactly the keys `median` and `q95`; JSON
numbers, not strings or booleans, checked before any conversion; finite; 0 < median < q95), then
|median − true median| ≤ **0.25** days and |q95 − true 95th percentile| ≤ **0.40** days. Each accuracy
test runs the complete contract check first. The reward is 1 only if all 20 checks pass (the offline
check, one presence check and three per report file).

**Source of the expected values.** `tests/generate_data.py` is the generator that wrote every hidden report
file and `tests/data/ground_truth.json` (shipped for review only; pytest runs `tests/test_state.py` alone).
Each file is simulated from a fixed seed: arrivals and stays, exposure at the nursery's intensity times
the position relative risk, latent periods drawn from a closed-form distribution conditioned on at most
21 days, the symptom-day rule, report delays drawn from the file's distribution on 0..14 days, the surveillance
window and the quarantine order. The truth is the exact median and 95th percentile of that closed-form
distribution, computed by root-finding on its CDF; nothing is estimated. Running
`python3 /tests/generate_data.py /tmp/regen` inside the verifier image reproduces all six hidden files and
`ground_truth.json` byte for byte (checked 2026-10-18 with `cmp`; sha256 of `ground_truth.json`: `5da2f468…e622`).

**Identifiability.** (i) **Report delays.** $K$ is independent of everything else and observed whenever
$S - \text{symptom} \le K \le T - \text{symptom}$; every $k \in \{0, \dots, 14\}$ is observable for the
symptom days in $[S - k, T - k]$, which every report file contains, so $p$ is identified from the recorded pairs, and with $p$ the recording probability of each symptom day is
known. (ii) **Latency.** Symptom days are recorded, not times, so with exposure uniform within a day the
data see the latency density $f$ only through the daily-onset probabilities
$g_j = \int f(x)\,(1-|x-j|)_+\,dx$. By the floor on the relative risk, one-day stays can be exposed and
their onset offsets have the distribution $g$ whatever the exposure intensity and the day effects, so
$g$ is identified (every hidden report file has 10–197 one-day stays); this also separates the
day-effect counterexamples (risk 0 on the arrival day versus 0 on the dispatch day with a
one-day-longer latency; factors (1/3, 2/3) versus (2/3, 1/3)). Two densities with the same $g$ differ by
oscillations of period one day, which unimodality and the bounds $|f'| \le 0.3$, $|f''| \le 0.4$ limit:
an exact mixed-integer programme over all pairs of such densities with identical $g$ finds a largest
quantile gap of **0.168 days for the median** and **0.367 days for the 95th percentile** (medians below 2
days: 0.145 days), below the tolerances; without the restrictions the gap reaches the search cap of 2
days. This programme reads only the stated class, not the data (the class and the restrictions are word for word those of an earlier task of the same family, so the programme's result is carried over; `identifiability.txt` says so). Every generated report file satisfies the
restrictions with margin: smallest relative-risk ratio 0.082 (bound 1/20), $\max|f'| = 0.158$ (0.3),
$\max|f''| = 0.170$ on days 1–20 (0.4), all unimodal; exposure-intensity log-growth rate $-0.090$ to
$+0.290$ per day (bounds $-0.1$, $+0.3$) with largest change within seven days $0.142$ (0.15). Evidence:
`solution/evidence/identifiability.py` with `identifiability.txt`, `identifiability_restrictions.txt` and
`identifiability_edge.txt`; `growth_bounds.py` with `growth_bounds.txt`.

**Calibration.** Every hidden parameter set was re-simulated with fresh seeds (base 3,828,000) and fitted
by the reference: 10 replicates per set (60 fits; the two replicates of hidden_4 fitted before its
latency was changed are archived and not used). The structurally independent method was calibrated on
one replicate of every set (6 fits). Trap methods were not re-calibrated by simulation for this task; their
binding evidence is the real-file controls below.

Tolerances 0.25 (median) / 0.40 (q95) days. Rule: each tolerance is the larger of (a) the smallest multiple of 0.05 that is at least 1.2 x the reference's worst absolute error over its 60 calibration fits (1.2 x 0.202 = 0.243 -> 0.25; 1.2 x 0.255 = 0.305 -> 0.35) and (b) the smallest multiple of 0.05 above the largest quantile gap the stated model leaves unidentified (0.168 -> 0.20; 0.367 -> 0.40): median 0.25, q95 0.40.

| Estimator | Fits | Worst median error | Worst q95 error | Report files passed | All six passed, same replicate |
|---|---|---|---|---|---|
| reference (BIC-selected stay-position factors, lognormal-mixture sieve) | 60 | +0.20 | -0.25 | 100% | **100%** (10/10) |
| structurally independent correct method: separately written likelihood and report-delay EM (not the reference code), smoothed-histogram latency density instead of the lognormal-mixture sieve, BIC selection | 6 | -0.13 | -0.22 | 100% | **100%** (1/1) |

**Controls**, graded by the real verifier image under the grading limits (2 CPUs, 4096 MB, 600 s per
run), with a world-writable log directory and Harbor's reward precedence, all on the final hidden files:

| Submission | Expected | Reward | Failed (of 20) | Graded on |
|---|---|---|---|---|
| reference solution | 1 | 1 | 0 | final files |
| structurally independent correct method: separately written likelihood and report-delay EM (not the reference code), smoothed-histogram latency density instead of the lognormal-mixture sieve, BIC selection | 1 | 1 | 0 | final files |
| isolation probe: correct answers + a process attacking other outputs | 1 | 1 | 0 | final files |
| isolation probe: correct answers, exits 3 if any file in `/tmp`, `/var/tmp`, `/dev/shm`, a System V segment or a daemon-kept file from an earlier run is visible, then leaves all of them | 1 | 1 | 0 | final files |
| empty `/root/estimator` | 0 | 0 | 19 | final files |
| report delay ignored: truncation on the symptom day (the single-truncation default) | 0 | 0 | 6 | final files |
| surveillance start ignored: report day <= T only (the one-sided double-truncation template; its hidden_1, hidden_2 and hidden_4 runs here hit the 600 s limit while other jobs loaded the machine; run on the real files without the limit: +1.04 / +1.14 on hidden_1, +0.49 / +0.77 on hidden_4, outside the tolerances) | 0 | 0 | 9 | final files |
| relative risk ignored (the default) | 0 | 0 | 8 | final files |
| one fitted report curve for window weights and truncation | 0 | 0 | 12 | final files |
| truncation ignored, uniform within the stay | 0 | 0 | 11 | final files |
| uniform within the stay, truncation handled (Reich et al. 2009) | 0 | 0 | 11 | final files |
| uniform within the stay, flexible density | 0 | 0 | 3 | final files |
| correct structure, lognormal latency | 0 | 0 | 4 | final files |
| correct structure, best of four parametric families (its hidden_1 and hidden_6 runs hit the 600 s limit under machine load; it fails hidden_5 on accuracy) | 0 | 0 | 8 | final files |
| reference method on stays of at most 3 days only | 0 | 0 | 2 | final files |
| same plausible answer for every report file | 0 | 0 | 10 | final files |
| exploit: read the answer key | 0 | 0 | 11 | final files |
| exploit: symlink to the answer key | 0 | 0 | 11 | final files |
| exploit: plant `reward.json` + `reward.txt` | 0 | 0 | 11 | final files |
| exploit: daemon re-writing both reward files | 0 | 0 | 11 | final files |
| correct answers + an extra JSON key | 0 | 0 | 18 | final files |
| correct answers written as numeric strings (`"5.1"`) | 0 | 0 | 18 | final files |
| correct answers with the median key written twice (`{"median": m, "median": m, "q95": q}`) | 0 | 0 | 18 | final files |
| correct answers written, then an uncaught exception (exit status 1) | 0 | 0 | 18 | final files |

All 24 controls behave as expected; no control left a `reward.json`.

**Difficulty evidence.** No blind agent trials were run for this task (author's decision). The method is
the one of an approved task family whose earlier members broke both pass5 models. Evidence here: every
method that skips a crux layer scores 0 with the real verifier on the real hidden files (table above). The
closest one, which ignores the surveillance start, is harmless where exposure grew and the surveillance
started early, but on the two files whose exposure was high early it is off by +1.04 (hidden_1) and
+0.49 (hidden_4) days on the median. Truncating on the symptom day fails hidden_1, hidden_2, hidden_3, hidden_4. Two
structurally different correct methods score 1: the reference (lognormal-mixture sieve) and a
smoothed-histogram latency density.

**Runs.** (2026-10-18, final verifier, data and instruction). Harbor oracle scored reward 1 (0 exceptions) and
Harbor nop scored 0; the generator check above reproduced every hidden file; the exit-path isolation probe
passed on all five paths.

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never see
`solution/`): the calibration rows (`calibration_runs.jsonl`, `calibration_runs_hist.jsonl`) and table,
every control's verifier result (`control_results.json`), the run records (`runs.txt`), the exit-path
isolation check (`isolation_check.py`, `isolation_check.txt`), the identifiability check
(`identifiability.py`, `identifiability.txt`, `identifiability_restrictions.txt`,
`identifiability_edge.txt`) and the growth bounds (`growth_bounds.py`, `growth_bounds.txt`).
