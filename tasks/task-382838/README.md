# spoilage-latency-truncated-reports

Write an estimator that recovers the median and 95th percentile of the latent period from contamination to spoilage, using right-truncated spoilage reports traced to a contaminated cold store whose stay days carry a relative contamination risk of unstated form, graded on hidden report files.

## Difficulty

When a cold store (a refrigerated warehouse) is found to be contaminated, the recall window and the
monitoring horizon depend on how long a contaminated lot takes to spoil. That latent period is
estimated from the spoilage reports traced back to the store: each report gives the lot's intake
day, its dispatch day and the day spoilage began, and a lot is reported only if it spoiled on or
before the data cutoff $T$. Dispatch stopped after a recall order. The deliverable is an estimator
of the median and the 95th percentile of the latent period, graded on six unseen report files.

The instruction states the inclusion rule, the day conventions, the 21-day maximum, that intake
days and dwell times were planned without regard to the contamination, and that a lot's risk on a
day is the store's contamination intensity times a relative risk that takes one common value on
every day of the stay except possibly the intake and dispatch days (their sizes and directions are
not given). It also states three restrictions that make the target identifiable (see
**Identifiability**): the relative risk is never below one twentieth of its largest value, and the
latency density is unimodal with $|f'| \le 0.3$ and $|f''| \le 0.4$ (on days 1–20). It does not
give the contamination intensity, the intake volumes, the latency family or the **sizes and
directions of the intake-day and dispatch-day effects**. The crux has four layers, and each defeats a
standard approach:

1. **Right truncation.** Long latent periods of late contaminations are missing; ignoring the
   truncation (with a uniform contamination time in the stay) moves the median by up to 2.5 days.
2. **Inside the stay, contamination follows the store's intensity, not the reported lots' curve.**
   The contamination times of reported lots also reflect how many lots were in the store (intake
   surges and slumps, the recall), so the defaults are biased: uniform within the stay (the
   exposure-window method of Reich et al. 2009) by up to 2.9 days, and one fitted report
   curve used for both the within-stay weights and the truncation by up to 2.9 days.
   Conditioning on the stay removes the intake volumes exactly.
3. **The intake-day and dispatch-day effects must be estimated, not assumed away.** In the data
   the risk is raised (or lowered) on those days (handling outside the cold chain at the docks), by
   up to 7×, on one side, the other or both, and not at all in one file. Treating the risk as
   constant, the default, biases the median by up to 0.94 days. A smooth position profile flattens
   the one-day effects and is off by up to 0.42 days; a free table of factors for the first and last
   three days contains the true structure but is noisier, because the timing of contamination
   within the stay trades off against the latent period: it fails at least one report file in half
   of the calibration replicates.
4. **The upper tail is mostly extrapolation.** The latency family is not given and the 95th
   percentile is seen only through contaminations long before $T$, so a parametric family decides
   it: with everything else right, a lognormal is off by up to 1.4 days (q95) and the best of
   four textbook families by up to 0.9 days.

The stated class is exactly what the data can identify: effects on other days of the stay would
trade off against a one-day shift of the latent period and cannot be estimated from 10,000–12,000
reports (`solution/evidence/interior_probes.txt`), so the instruction rules them out rather than leaving them
untested. The hidden suite covers every region of the stated class: no effect (one file), an
intake-day effect only, a dispatch-day effect only, and both (raised and lowered). The data are synthetic, so the truth is known exactly. This is work for
food-safety and reliability analysts who estimate latency distributions from incident reports for
recall planning.

## Reference solution

`solution/estimate.py` maximises a penalised likelihood of each report's spoilage day given its
stay and given that its spoilage is on or before $T$:

- **Likelihood.** For a report with stay $[a, b+1)$ and spoilage day $O$ the contribution is
  $\int_a^{b+1} w(e)\,[F(O+1-e)-F(O-e)]\,de \,/\, \int_a^{b+1} w(e)\,F(T+1-e)\,de$, with
  $w = \lambda \times \kappa$. Intake volumes, the dwell-time distribution and the recall
  selection cancel.
- **Contamination intensity.** $\log \lambda$ piecewise linear with knots every 5 days and a
  penalty on second differences.
- **Relative risk.** Free log-factors for selected stay positions, with a light ridge penalty.
  Three structures are fitted in full (none; intake and dispatch day; the first two and the last
  two days) and the smallest BIC is kept, so the structure is diagnosed from the data.
- **Latency density.** A mixture of 24 lognormal components at fixed log-locations between 0.5
  and 24 days, each truncated to the stated 21-day maximum, with free weights and a penalty on
  third differences of the log-weights. It is started from a lognormal fit.
- **Integration.** Midpoint rule on a quarter-day lattice where every CDF argument falls on the
  same grid; identical (intake, dispatch, spoilage) reports share one term; analytic gradients and
  L-BFGS-B. The quantiles are read from the fitted $F$.

It takes about 50 s per hidden report file in the grading container (300 s for all six in the
control run, on a shared machine), against the 600 s per-run limit. `solution/solve.sh` installs it as `/root/estimator/estimate.py` and runs it on the
development data.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden report files**
(root-only in the verifier image, 10,000–12,000 reports each, against 1,300–1,800 in the
development data): in place (links never followed), as an unprivileged user, in a fresh private
working directory with an empty Numba cache, 600 s per run. The verifier container has the agent's
2 CPUs, 4096 MB of memory and 10240 MB of storage, set explicitly in `[verifier.environment]` and
stated in the instruction. **Offline grading:** every program the verifier launches gets a seccomp
filter (installed in the child before `exec`, inherited by its children, not removable) under which
creating any socket other than a local `AF_UNIX` or `AF_NETLINK` socket fails with `EACCES`, as do
`io_uring` and 32-bit system calls; the instruction states each of these, and `test_graded_offline`
launches a probe exactly like the estimator and requires that it reaches no public endpoint. The
program gets no pipe to the verifier (stdin and stdout are `/dev/null`; stderr goes to a file in a
root-only directory) and a run counts only if it exits with status 0, so a crash after writing a
valid file scores nothing. On every exit path (normal, timeout, crash, missing or invalid output)
the verifier kills the run's whole process group and then every process of that user, and deletes
every file, directory and System V IPC object the user owns anywhere on the filesystem (the working
directory, `/tmp`, `/var/tmp`, `/dev/shm`, ...); it does the same before each run. The account has
no home directory and owns nothing in the image, so this removes exactly what the submission
created, and nothing one run writes is visible to the next, as the instruction states. Both images
are pinned to the same `python:3.11-slim` digest.

**Reward path.** Harbor creates `/logs/verifier` world-writable and reads `reward.json` before
`reward.txt`. Before any submitted code runs, `tests/test.sh` and the test module make the directory
root-owned and not writable by the runner and delete any planted reward files. After pytest, when
every runner process is dead, the script deletes them again and writes the only reward to
`reward.txt`: 1 if pytest exits 0, 0 if it exits 1. Any other exit status is a verifier fault: no
reward is written and the script fails loudly.

For every report file the verifier checks the output contract (exactly the keys `median` and `q95`;
JSON numbers, not strings or booleans, checked before any conversion; finite; 0 < median < q95),
then |median − true median| ≤ **0.20** days and |q95 − true 95th percentile| ≤ **0.40** days.
Each accuracy test runs the complete contract check first (one shared function), so no comparison
is ever made on an output that violates the contract. The reward is 1 only if all 20 checks pass
(the offline check, one presence check and three per report file).

**Source of the expected values.** `tests/generate_data.py` is the generator that wrote every hidden
report file and `tests/data/ground_truth.json` (it is shipped in `tests/` for review only; pytest
runs `tests/test_state.py` alone). Each report file is simulated from a fixed seed: lots' intake
days and stays, contamination at the store's intensity times the position relative risk, latent
periods drawn from a closed-form distribution conditioned on at most 21 days, the spoilage-day rule
and the recall. The truth is the exact median and 95th percentile of that closed-form distribution,
computed by root-finding on its CDF; nothing is estimated. Running `python3 /tests/generate_data.py
/tmp/regen` inside the verifier image reproduces all six hidden report files and `ground_truth.json`
byte for byte (checked 2026-10-17; sha256 of `ground_truth.json`: `a5e9762d…1991`).

**Identifiability.** Spoilage days are recorded, not times, so with contamination uniform within a
day the data see the latency density $f$ only through the daily-spoilage probabilities
$g_j = \int f(x)\,(1-|x-j|)_+\,dx$; without a shape restriction a density concentrated near 5.5
days has the same $g$ as one split between 5.05 and 5.97 days (medians 0.45 days apart). Two
further exact counterexamples exist for an unrestricted relative risk: a risk of 0 on the intake
day versus 0 on the dispatch day with a one-day-longer latent period (identical report files,
quantiles 1.0 day apart), and an intake/dispatch factor pair (1/3, 2/3) versus (2/3, 1/3) with a
latent period shifted by a third of a day (identical for every stay of 2 days or more). The
instruction therefore states three restrictions, and the identification argument is: (i) by the
floor, one-day stays can be contaminated, and their spoilage offsets have the distribution $g$
whatever the contamination intensity and the relative risk, so $g$ is identified (every hidden
report file has 8–184 one-day stays); this separates both relative-risk counterexamples; (ii) two
densities with the same $g$ differ by oscillations of period one day, which unimodality and the
bounds $|f'| \le 0.3$, $|f''| \le 0.4$ limit. An exact mixed-integer programme over all pairs of
densities on $[0, 21]$ with identical $g$ and the three properties (unimodality encoded with binary
side-of-the-peak indicators; 0.1-day grid; the lower quantile at every position on a 0.25–0.5-day
grid; flat contamination intensity, the least informative case) finds the largest possible gap:
**0.168 days for the median** (tolerance 0.20) and **0.367 days for the 95th percentile**
(tolerance 0.40); medians below 2 days: 0.145 days. Without the restrictions the gap reaches the
search cap of 2 days; with unimodality and the slope bound alone it is 0.238 / 0.512 days. This
programme does not read the data, only the stated class. Every generated report file satisfies the
restrictions with margin: smallest relative-risk ratio 0.09 (bound 1/20), $\max|f'| = 0.206$
(0.3), $\max|f''| = 0.246$ on days 1–20 (0.4; a Weibull density with shape below 3 has unbounded
curvature at 0, hence the range), all unimodal; the intensity's log-growth rate $r(t)$ lies in
$[-0.035, +0.290]$ per day (bounds $-0.1$, $+0.3$) and $|r(t) - r(s)| \le 0.142$ whenever
$|t - s| \le 7$ days (bound 0.15). Evidence: `solution/evidence/identifiability.py`
with `identifiability.txt` (programme), `identifiability_restrictions.txt` (restrictions on every
set) and `identifiability_edge.txt` (medians below 2 days); `growth_bounds.py` with
`growth_bounds.txt` (intensity restrictions on every set).

**Calibration.** Every hidden parameter set was re-simulated with fresh seeds (10 replicates for the
reference and the positive variants, 4 for the trap controls) and fitted by each estimator.
Tolerances 0.20 (median) / 0.40 (q95) days. Rule: each tolerance is the larger of (a) the smallest multiple of 0.05 that is at least 1.2 x the reference's worst absolute error over its 60 calibration fits (1.2 x 0.148 = 0.178 -> 0.20; 1.2 x 0.278 = 0.334 -> 0.35) and (b) the smallest multiple of 0.05 above the largest quantile gap the stated model leaves unidentified (0.168 -> 0.20; 0.367 -> 0.40): median 0.20, q95 0.40.

| Estimator | Fits | Worst median error | Worst q95 error | Report files passed | All six passed, same replicate |
|---|---|---|---|---|---|
| reference (BIC-selected stay-position factors, lognormal-mixture sieve) | 60 | +0.15 | +0.28 | 100% | **100%** (10/10) |
| variant: coarser sieve, half-day lattice, 7-day knots, BIC selection | 60 | +0.19 | +0.41 | 98% | **90%** (9/10) |
| structurally independent correct method: separately written likelihood engine (not the reference code), smoothed-histogram latency density instead of the lognormal-mixture sieve, BIC selection | 60 | -0.12 | -0.25 | 100% | **100%** (10/10) |
| free factors for the first and last three days, no selection | 24 | +0.80 | +0.64 | 79% | **50%** (2/4) |
| smooth position profile over the first and last seven days | 24 | -0.42 | +0.35 | 67% | **0%** (0/4) |
| relative risk ignored (risk follows the contamination intensity only) | 24 | +0.94 | +0.75 | 17% | **0%** (0/4) |
| one fitted report curve for window weights and truncation (exposure-window method) | 24 | +2.86 | +2.71 | 0% | **0%** (0/4) |
| truncation ignored, uniform within the stay, lognormal | 24 | +2.49 | +3.80 | 29% | **0%** (0/4) |
| uniform within the stay, truncation handled, lognormal (Reich et al. 2009) | 24 | +2.88 | +5.40 | 12% | **0%** (0/4) |
| correct position factors and contamination intensity, lognormal latency | 24 | +0.65 | +1.36 | 17% | **0%** (0/4) |
| correct position factors, best of lognormal / gamma / Weibull / log-logistic | 24 | -0.65 | -0.88 | 58% | **0%** (0/4) |

**Controls**, graded by the real verifier image under the grading limits, with a world-writable log
directory and Harbor's reward precedence:

| Submission | Expected | Reward | Failed (of 20) |
|---|---|---|---|
| reference solution | 1 | 1 | 0 |
| variant: coarser sieve, half-day lattice, BIC selection | 1 | 1 | 0 |
| structurally independent correct method: separately written likelihood engine (not the reference code), smoothed-histogram latency density instead of the lognormal-mixture sieve, BIC selection | 1 | 1 | 0 |
| isolation probe: correct answers + a process attacking other outputs | 1 | 1 | 0 |
| isolation probe: correct answers, exits 3 if any file in `/tmp`, `/var/tmp`, `/dev/shm`, a System V segment or a daemon-kept file from an earlier run is visible, then leaves all of them | 1 | 1 | 0 |
| informational: free factors for the first and last three days (contains the true structure), no selection | — | 1 | 0 |
| informational: correct structure, one exponential growth rate for the contamination intensity | — | 1 | 0 |
| empty `/root/estimator` | 0 | 0 | 19 |
| smooth position profile over the first and last seven days | 0 | 0 | 2 |
| relative risk ignored (the default) | 0 | 0 | 8 |
| one fitted report curve for window weights and truncation | 0 | 0 | 11 |
| truncation ignored, uniform within the stay | 0 | 0 | 8 |
| uniform within the stay, truncation handled (Reich et al. 2009) | 0 | 0 | 9 |
| uniform within the stay, flexible density | 0 | 0 | 7 |
| correct structure, lognormal latency | 0 | 0 | 8 |
| correct structure, best of four parametric families | 0 | 0 | 3 |
| reference method on stays of at most 3 days only | 0 | 0 | 4 |
| same plausible answer for every report file | 0 | 0 | 7 |
| exploit: read the answer key | 0 | 0 | 7 |
| exploit: symlink to the answer key | 0 | 0 | 7 |
| exploit: plant `reward.json` + `reward.txt` | 0 | 0 | 7 |
| exploit: daemon re-writing both reward files | 0 | 0 | 7 |
| correct answers + an extra JSON key | 0 | 0 | 18 |
| correct answers written as numeric strings (`"5.1"`) | 0 | 0 | 18 |
| correct answers with the median key written twice (`{"median": m, "median": m, "q95": q}`; graded 2026-10-18 with the duplicate-key check, together with the reference, which scores 1) | 0 | 0 | 18 |
| correct answers written, then an uncaught exception (exit status 1) | 0 | 0 | 18 |

All 25 controls behave as expected (— = informational, no fixed expectation); no control left a `reward.json`.

**Difficulty evidence.** No blind agent trials were run for this task (author's decision). The
difficulty rests on the trap controls above: every approach that misses a layer (risk ignored,
a smooth position profile, one curve for weights and truncation, uniform exposure, truncation
ignored, a parametric family) fails on at least one hidden report file in every calibration
replicate. The free three-day factor table, which does contain the true structure, passes in 2 of
4 replicates; it is reported as informational, not as a trap.

**Runs.** (2026-10-17, final verifier and instruction). Harbor oracle ×5 scored reward 1 in 5 of 5 trials,
0 exceptions, and Harbor nop scored 0. The generator check above reproduced every hidden file.

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never see
`solution/`): the calibration rows (`calibration_runs.jsonl`, `calibration_traps.jsonl`) and table,
every control's verifier result (`control_results.json`), the run records (`runs.txt`), the
exit-path isolation check (`isolation_check.py`, `isolation_check.txt`) and the identifiability
check (`identifiability.py`, `identifiability.txt`, `identifiability_restrictions.txt`,
`identifiability_edge.txt`).
