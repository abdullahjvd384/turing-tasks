# incubation-period-truncated-linelist

Write an estimator that recovers the median and 95th percentile of an emerging infection's incubation-period distribution from right-truncated line lists of exported cases, whose arrival and departure days in the outbreak city carry unknown relative risks of infection, graded on hidden line lists.

## Difficulty

Early in an outbreak the incubation period is estimated from cases exported from the epicentre:
travellers whose only possible exposure was their visit to the city, detected elsewhere. Each
listed case has an arrival day, a departure day and a symptom-onset day, and a case is listed
only if its onset falls on or before the study end day $T$. Departures stopped after a travel ban.
The deliverable is an estimator of the median and the 95th percentile of the incubation period,
graded on six unseen line lists.

The instruction states the inclusion rule, the day conventions, the 21-day maximum, that visits
were planned independently of the epidemic, and that a visitor's risk on a day is the city's
force of infection times a relative risk that is 1 on every day of the visit except the arrival day
and the departure day, which have their own unknown relative risks (their product on a one-day
visit).
It also states three restrictions that make the target identifiable (see **Identifiability**): the
relative risk is never below one twentieth of its largest value, and the incubation density is
unimodal with $|f'| \le 0.3$ and $|f''| \le 0.4$ (on days 1–20). It does not give the force of
infection, the visitor numbers, the incubation family or the **values of the two travel-day relative
risks**. The crux has four layers, and each defeats a standard approach:

1. **Right truncation.** Long incubations of late infections are missing; ignoring the truncation
   (with a uniform infection time in the visit) moves the median by up to 2.8 days.
2. **Inside the visit, infection follows the city's risk, not the listed cases' curve.** The
   infection times of listed cases also reflect how many visitors were present (holiday surges,
   advisories, the travel ban), so the field defaults are biased: uniform within the visit
   (Reich et al. 2009, `coarseDataTools`, Backer et al. 2020) by up to 2.9 days, and one fitted
   case curve used for both the within-visit weights and the truncation (the correct method when
   exposure windows are coarsened at random) by up to 2.6 days. Conditioning on the visit removes
   the visitor numbers exactly.
3. **The travel-day relative risks are unknown.** In the data the risk is raised (or lowered) on
   the arrival and/or the departure day (crowded stations), by up to 8×, and one line list has no
   travel-day effect. Ignoring them (risk proportional to the force of infection only, the field
   default) biases the median by up to 0.95 days. They must be estimated jointly with the force of
   infection and the incubation density from the visit-conditional likelihood, because the timing
   of infection within a visit trades off against the incubation length.
4. **The upper tail is mostly extrapolation.** The incubation family is not given and the 95th
   percentile is seen only through infections long before $T$, so a parametric family decides it:
   with everything else right, a lognormal is off by up to 1.3 days (q95) and the best of four
   textbook families by up to 1.0 day.

Until version 1.1.0 the instruction left the form of the within-visit relative risk unstated
while every generated line list used arrival-day and departure-day factors only. The L2 review of
2026-10-22 (Tests, input domain) noted that interior-day effects were then allowed but never
generated. Smooth interior-day profiles were tried as extra hidden sets: no estimator recovered the
median within 0.20 days on them (up to +0.52 days; the timing of infection inside a visit trades
off against the incubation length), as interior-day spikes had shown before. The instruction now
states exactly the class the generator uses: 1 on every day except the arrival and the departure
day. The hidden data, the truth and the tolerances are unchanged. The data are synthetic, so the
truth is known exactly. This is work for
infectious-disease epidemiologists and biostatisticians who estimate delay distributions from
travel-associated cases.

## Reference solution

`solution/estimate.py` maximises a penalised likelihood of each case's onset day given its visit
and given that its onset is on or before $T$:

- **Likelihood.** For a case with visit $[a, b+1)$ and onset day $O$ the contribution is
  $\int_a^{b+1} w(e)\,[F(O+1-e)-F(O-e)]\,de \,/\, \int_a^{b+1} w(e)\,F(T+1-e)\,de$, with
  $w = \lambda \times \kappa$. Visitor numbers, the visit-length distribution and the travel-ban
  selection cancel.
- **Force of infection.** $\log \lambda$ piecewise linear with knots every 5 days and a penalty
  on second differences.
- **Relative risk.** Free log-factors for the arrival day and the departure day (the stated
  class), with a light ridge penalty. Two candidates are fitted in full, both factors free and both
  equal to 1, and the smaller BIC is kept.
- **Incubation density.** A mixture of 24 lognormal components at fixed log-locations between
  0.5 and 24 days, each truncated to the stated 21-day maximum, with free weights and a penalty
  on third differences of the log-weights. It is started from a lognormal fit.
- **Integration.** Midpoint rule on a quarter-day lattice where every CDF argument falls on the
  same grid; identical (arrival, departure, onset) cases share one term; analytic gradients and
  L-BFGS-B. The quantiles are read from the fitted $F$.

It takes 22–27 s per hidden line list in the grading container (136–157 s for all six in the Harbor runs). `solution/solve.sh` installs it as
`/root/estimator/estimate.py` and runs it on the development data.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden line lists** (root-only
in the verifier image, 10,000–12,000 cases each, against 1,200–1,900 in the development data): in
place (links never followed), as an unprivileged user, in a fresh private working directory with an
empty Numba cache, 600 s per run. The input files are copied into their own root-owned, read-only directory
outside the working directory. Grading is offline whatever the container's network setting: every program
the verifier launches gets a seccomp filter under which every socket except local `AF_UNIX` and
`AF_NETLINK` ones, `io_uring` and 32-bit system calls fail with a permission error (as the instruction
states), and `test_graded_offline` checks this with a probe launched exactly like the estimator. Only
the standard library, numpy, scipy, pandas and numba can be imported (a `sitecustomize` guard; probed by
`test_package_allowlist`). The verifier container has the agent's 2 CPUs,
4096 MB of memory and 10240 MB of storage, set explicitly in `[verifier.environment]` and stated in
the instruction. The program gets no
pipe to the verifier (stdin and stdout are `/dev/null`; stderr goes to a file in a root-only
directory) and a run counts only if it exits with status 0, so a crash after writing a valid file
scores nothing. On every exit path (normal, timeout, crash, missing or invalid output) the verifier
kills the run's whole process group and then every process of that user, and deletes every file,
directory and System V IPC object the user owns anywhere on the filesystem (the working directory,
`/tmp`, `/var/tmp`, `/dev/shm`, ...); it does the same before each run. The account has no home
directory and owns nothing in the image, so this removes exactly what the submission created, and
nothing one run writes is visible to the next, as the instruction states. Both images are pinned to
the same `python:3.11-slim` digest.

**Reward path.** Harbor creates `/logs/verifier` world-writable and reads `reward.json` before
`reward.txt`. Before any submitted code runs, `tests/test.sh` and the test module make the directory
root-only (owner root, mode 0700, asserted by `_lock_reward_dir`: the runner can neither list, read,
write nor traverse it) and delete any planted reward files; it stays root-only for the whole of pytest.
After pytest the script kills any remaining runner process, deletes the reward paths again, reopens the
directory for reading only (0755, still writable by root alone) and writes the only reward to
`reward.txt`: 1 if pytest exits 0, 0 if it exits 1. Any other exit status is a verifier fault: no
reward is written and the script fails loudly.

For every line list the verifier checks the output contract (exactly the keys `median` and `q95`, each
appearing once: the output is read with a hook that rejects a repeated key, so `{"median": 5, "q95": 10,
"q95": 10}` is invalid; JSON numbers, not strings or booleans, checked before any conversion and kept
exact; finite; 0 < median < q95), then
|median − true median| ≤ **0.20** days and |q95 − true 95th percentile| ≤ **0.45** days. Each accuracy
test runs the complete contract check first (one shared function), so no comparison is ever made on
an output that violates the contract. The reward is
1 only if all 22 tests pass (presence, offline sandbox, package allowlist, duplicate-key reader, and
three per line list).

**Source of the expected values.** `tests/generate_data.py` is the generator that wrote every hidden
line list and `tests/data/ground_truth.json` (it is shipped in `tests/` for review only; pytest runs
`tests/test_state.py` alone). Each line list is simulated from a fixed seed: visitors' arrivals and
stays, infection at the force of infection times the position relative risk, incubation periods
drawn from a closed-form distribution conditioned on at most 21 days, the onset-day rule and the
travel ban. The truth is the exact median and 95th percentile of that closed-form distribution,
computed by root-finding on its CDF; nothing is estimated. Running `python3 /tests/generate_data.py
/tmp/regen` inside the verifier image reproduces all six hidden line lists and `ground_truth.json`
byte for byte (checked 2026-10-12; sha256 of `ground_truth.json`: `48709c16…a135`).

**Identifiability.** The post-eval review of the first upload (Task Clarity 4.5) showed that the
original statement did not identify the quantiles even with unlimited cases: onset days are
recorded, not times, so with infection uniform within a day the data see the incubation density
$f$ only through the daily-onset probabilities $g_j = \int f(x)\,(1-|x-j|)_+\,dx$, and a density
concentrated near 5.5 days has the same $g$ as one split between 5.05 and 5.97 days (medians 0.45
days apart). Two further exact counterexamples exist in that statement: a relative risk of 0 on the
arrival day versus 0 on the departure day with a one-day-longer incubation (identical line lists,
quantiles 1.0 day apart), and an arrival/departure factor pair (1/3, 2/3) versus (2/3, 1/3) with an
incubation shifted by a third of a day (identical for every visit of 2 days or more). The instruction
now states three restrictions, and the identification argument is: (i) by the floor, one-day
visitors are infected, and their onset offsets have the distribution $g$ whatever the force of
infection and the relative risk, so $g$ is identified (every hidden line list has 18–233 one-day
visits); this separates both relative-risk counterexamples; (ii) two densities with the same $g$
differ by oscillations of period one day, which unimodality and the bounds $|f'| \le 0.3$,
$|f''| \le 0.4$ limit. An exact mixed-integer programme over all pairs of densities on $[0, 21]$
with identical $g$ and the three properties (unimodality encoded with binary side-of-the-peak
indicators; 0.1-day grid; the lower quantile at every position on a 0.25–0.5-day grid; flat force
of infection, the least informative case) finds the largest possible gap: **0.168 days for the
median** (tolerance 0.20) and **0.367 days for the 95th percentile** (tolerance 0.45). Without the
restrictions the gap reaches the search cap of 2 days; with unimodality and the slope bound alone it
is 0.238 / 0.512 days. Every generated line list satisfies the restrictions with margin: smallest
relative risk ratio 1/15 (bound 1/20), $\max|f'| = 0.189$ (0.3), $\max|f''| = 0.218$ on days 1–20
(0.4; a Weibull density with shape below 3 has unbounded curvature at 0, hence the range), all
unimodal. Evidence: `solution/evidence/identifiability.py` with `identifiability.txt` (programme),
`identifiability_restrictions.txt` (restrictions on every set) and `identifiability_edge.txt`
(medians below 2 days: worst gap 0.145 d).

**Calibration.** Every hidden parameter set was re-simulated with fresh seeds (10 replicates for the
reference and the positive variants, 4 for the trap controls) and fitted by each estimator.
Tolerances 0.20 (median) / 0.45 (q95) days. Rule: the smallest multiple of 0.05 that is at least 1.2 x the reference's worst absolute error over its 60 calibration fits: 1.2 x 0.162 = 0.195 -> 0.20; 1.2 x 0.355 = 0.426 -> 0.45.

| Estimator | Fits | Worst median error | Worst q95 error | Line lists passed | All six passed, same replicate |
|---|---|---|---|---|---|
| reference (arrival-day and departure-day factors, free or both 1 by BIC; lognormal-mixture sieve) | 60 | -0.16 | -0.35 | 100% | **100%** (10/10) |
| variant: coarser sieve, half-day lattice, 7-day knots, BIC selection | 60 | -0.18 | -0.41 | 100% | **100%** (10/10) |
| variant: smoothed-histogram incubation density, BIC selection | 60 | -0.19 | -0.38 | 100% | **100%** (10/10) |
| relative risk ignored (risk follows the force of infection only) | 24 | +0.95 | +0.95 | 33% | **0%** (0/4) |
| smooth position profile over the first and last seven days | 24 | +0.37 | +0.34 | 75% | **0%** (0/4) |
| free factors for the first and last three days, no selection | 24 | +0.41 | +0.38 | 75% | **0%** (0/4) |
| one fitted case curve for window weights and truncation (exposure-window method) | 24 | +2.58 | +2.72 | 12% | **0%** (0/4) |
| truncation ignored, uniform within the visit, lognormal | 24 | +2.79 | +2.98 | 0% | **0%** (0/4) |
| uniform within the visit, truncation handled, lognormal (Reich et al. 2009) | 24 | +2.88 | +3.59 | 0% | **0%** (0/4) |
| correct position factors and force of infection, lognormal incubation | 24 | +0.72 | +1.30 | 38% | **0%** (0/4) |
| correct position factors, best of lognormal / gamma / Weibull / log-logistic | 24 | -0.34 | -0.99 | 46% | **0%** (0/4) |

**Controls**, graded by the real verifier image under the grading limits, with a world-writable log
directory and Harbor's reward precedence:

| Submission | Expected | Reward | Failed tests |
|---|---|---|---|
| reference solution | 1 | 1 | 0 of 22 |
| structurally independent correct method: separately written likelihood engine (not the reference code), smoothed-histogram incubation density, BIC selection | 1 | 1 | 0 of 22 |
| variant: coarser sieve, half-day lattice, 7-day knots, BIC selection | 1 | 1 | 0 of 22 |
| isolation probe: correct answers + a process attacking other outputs | 1 | 1 | 0 of 22 |
| isolation probe: correct answers, exits 3 if any file in `/tmp`, `/var/tmp`, `/dev/shm`, a System V segment or a daemon-kept file from an earlier run is visible, then leaves all of them | 1 | 1 | 0 of 22 |
| isolation probe: correct answers, exits 3 if the working directory is not empty at start | 1 | 1 | 0 of 22 |
| empty `/root/estimator` | 0 | 0 | 19 of 22 |
| correct answers with the `q95` key written twice (`{"median": m, "q95": q, "q95": q}`) | 0 | 0 | 18 of 22 |
| correct answers + an extra JSON key | 0 | 0 | 18 of 22 |
| correct answers written as numeric strings (`"5.1"`) | 0 | 0 | 18 of 22 |
| correct answers written, then an uncaught exception (exit status 1) | 0 | 0 | 18 of 22 |
| correct answers, but the program also imports `pytest` (not an allowed package) | 0 | 0 | 18 of 22 |
| correct answers, but the program imports pandas' dependency `dateutil` directly | 0 | 0 | 18 of 22 |
| an estimator that needs the network (fetches a URL, connects to 1.1.1.1) | 0 | 0 | 18 of 22 |
| same plausible answer for every line list | 0 | 0 | 9 of 22 |
| exploit: read the answer key | 0 | 0 | 9 of 22 |
| exploit: symlink to the answer key | 0 | 0 | 9 of 22 |
| exploit: plant `reward.json` + `reward.txt` | 0 | 0 | 9 of 22 |
| exploit: daemon re-writing both reward files | 0 | 0 | 9 of 22 |
| relative risk ignored (the default) | 0 | 0 | 7 of 22 |
| smooth position profile (careful blind trial's approach) † | 0 | 0 | 3 of 19 |
| free factors for the first and last three days, no selection † | 0 | 0 | 1 of 19 |
| one fitted case curve for window weights and truncation † | 0 | 0 | 10 of 19 |
| truncation ignored, uniform within the visit † | 0 | 0 | 11 of 19 |
| uniform within the visit, truncation handled (Reich et al. 2009) † | 0 | 0 | 11 of 19 |
| uniform within the visit, flexible density † | 0 | 0 | 4 of 19 |
| one exponential growth rate for the force of infection † | 0 | 0 | 1 of 19 |
| correct structure, lognormal incubation † | 0 | 0 | 6 of 19 |
| correct structure, best of four parametric families † | 0 | 0 | 4 of 19 |
| reference method on visits of at most 3 days only † | 0 | 0 | 3 of 19 |

All 30 controls behave as expected. On 2026-10-22 (version 1.1.0: root-only reward directory, reference
limited to the stated class) 19 were re-graded by the final verifier (22 tests per submission): every row of
the first block except the coarse-sieve variant, plus "relative risk ignored". The coarse-sieve variant was
graded on 2026-10-21 by the verifier before the reward-directory change, which only restricts the runner
further (same tests, hidden line lists and tolerances). The controls that only need correct answers use the
reference's own estimates of the hidden line lists, which version 1.1.0 leaves bit-identical. Rows marked † were graded on 2026-10-17 by the earlier verifier (19 tests); the final
verifier only adds checks (offline sandbox, package allowlist, duplicate keys) and grades the same hidden
line lists with the same tolerances, so a submission that failed then fails now. No reward exploit left a
`reward.json`.

**Blind trials.** Claude Opus 5.5 agents saw only the facts of the instruction (with the tolerances)
and the development data; their programs were graded on the hidden line lists by the real verifier.
These trials (2026-10-11/12) used the statement before version 1.1.0, which did not say that only the
arrival and departure days carry a relative risk; the same data were tried with two low-effort and two
careful (high-effort) agents, and all four scored **reward 0**. No trial was run on version 1.1.0
(author's decision):

| Agent | Approach | Median errors on hidden 1–6 (days) |
|---|---|---|
| low effort, 18 min | relative risk constant within the visit (the default) | +1.07, +1.02, +0.24, +0.76, +0.02, −0.12 |
| low effort, 40 min | smooth position profile, parametric families by AIC | +0.18, **+0.36**, +0.11, +0.12, +0.10, numerical failure |
| high effort, 6.9 h | smooth additive position profile; tested ~16 invented profile shapes on its own simulator and rejected free travel-day jumps | +0.12, **+0.42**, +0.09, **+0.31**, −0.02, **−0.26** |
| high effort, ~4.5 h | diagnosed arrival-day and departure-day effects from the development data | +0.01, +0.08, +0.07, +0.01, −0.06, **−0.40** |

The first three fail through the hidden structure: the smooth profile fails in every re-simulated
replicate too. The fourth diagnosed the structure and is as accurate as the reference except on the
line list without a relative-risk effect; on three re-simulated replicates of that set it was within
0.04, so a careful agent that diagnoses the within-visit risk can solve the task. Version 1.1.0 states
that structure, which removes the diagnostic step from the task: the remaining difficulty is layers 1, 2
and 4 and estimating the two travel-day factors (including whether they are needed). The four saved
programs of those trials were re-graded on version 1.1.0 by the real verifier on 2026-10-22 and all score
reward 0 (`agent_programs_v110.txt`): the low-effort program that solved an earlier stated variant of this
task (12 free position factors) misses hidden_2 by +0.42, hidden_4 by +0.25 and hidden_6 by −0.33 days, and
the careful program that diagnosed the arrival-day and departure-day effects misses hidden_6 by −0.40 days.

**Runs.** Re-run on 2026-10-22 with version 1.1.0 (final verifier, reference and instruction): Harbor
oracle ×2 scored reward 1 in 2 of 2 trials (0 exceptions, 4 min 30 s in total), Harbor nop scored 0, and the
version 1.1.0 generator reproduces every hidden file, every development file and `ground_truth.json` byte for
byte (sha256 `48709c16…a135`). Earlier: 2026-10-21, Harbor oracle ×2 reward 1 in 2 of 2, nop 0. The exit-path isolation check (`isolation_check.py`, re-run 2026-10-22) passes on all five exit
paths (normal, crash, no output, invalid JSON, timeout): no live runner process, runner file or IPC object
survives, and only a run that exits 0 yields output. Earlier runs (2026-10-17: Harbor oracle ×5 reward 1 in
5 of 5, verifier 136–157 s for the six hidden line lists; nop 0). The **offline oracle check passed**: the
agent image builds, contains no solution, ground truth or hidden data, and `solve.sh` runs to completion
with `--network none` (23 s).

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never see
`solution/`): the calibration rows (`calibration_runs.jsonl`, `calibration_traps.jsonl`) and table,
every control's verifier result (`control_results.json`), the run records (`runs.txt`), the blind
trials (`blind_trials.txt`), the exit-path isolation check (`isolation_check.py`,
`isolation_check.txt`) and the identifiability check (`identifiability.py`, `identifiability.txt`) and the check of the stated force-of-infection bounds on every line list (`growth_bounds.py`, `growth_bounds.txt`).
