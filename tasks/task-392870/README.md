# malware-dormancy-doubly-truncated-tickets

Write an estimator that recovers the median and 95th percentile of malware dormancy from incident tickets traced to a compromised guest network, where devices enter the export only if their ticket was filed by the export day, the ticket delay is unknown and the connect-day and disconnect-day risks are of unknown size; graded on hidden ticket files.

## Difficulty

When a guest network (a venue's public Wi-Fi) is found to have been compromised, the monitoring
horizon for exposed devices depends on how long the malware stays dormant before it activates. The
dormancy is estimated from the incident tickets traced back to the network: each ticket gives the
device's connect day, its disconnect day, the day the malware first activated and the day the ticket
was filed. The export holds only the devices whose **ticket** was filed on or before the export day
$T$; the network was shut down after day $T_B$. The deliverable is an estimator of the median and the
95th percentile of the dormancy, graded on six unseen ticket files.

The instruction states the export rule, the day conventions, the 21-day maximum, that connections were
planned without regard to the attack, that the ticket delay is a whole number of days between 0 and 14
whose distribution is not given, and that a device's risk on a day is the network's attack intensity
times a relative risk that takes one common value except possibly on the connect day and the disconnect
day (their sizes and directions are not given). It also states the restrictions that make the target
identifiable (see **Identifiability**). It does not give the attack intensity, the connection volumes,
the ticket-delay distribution, the dormancy family or the sizes of the day effects. The crux has five
layers, and each defeats a standard approach:

1. **Right truncation.** Long dormancies of late infections are missing; ignoring the truncation
   (with a uniform infection time in the stay) moves the median by up to 2.0 days.
2. **Double truncation by the ticket day.** A device is exported only if activation plus ticket delay
   is at most $T$, so late activations are missing in proportion to the (unknown, itself truncated)
   ticket-delay distribution. Truncating on the activation day instead, the single-truncation
   template of the field, is off by up to 1.1 days on the 95th percentile. The delay
   distribution has to be estimated from the truncated (activation, ticket) pairs first.
3. **Inside the stay, infection follows the network's intensity, not the exported devices' curve.**
   The infection times of exported devices also reflect how many devices were connected (crowds, the
   shutdown), so uniform weights within the stay (Reich et al. 2009) are off by up to 3.4 days
   and one fitted ticket curve for both the within-stay weights and the truncation by up to 2.7
   days. Conditioning on the stay removes the connection volumes exactly.
4. **The connect-day and disconnect-day effects must be estimated, not assumed away.** In the data the
   risk is raised (or lowered) on those days by up to 7×, on one side, the other or both, and not at
   all in one file. Treating the risk as constant, the default, is off by up to 0.96 days; a smooth
   position profile flattens the one-day effects and is off by up to 0.42 days.
5. **The upper tail is mostly extrapolation.** The dormancy family is not given and the 95th percentile
   is seen only through infections long before $T$, so a parametric family decides it: with everything
   else right, a lognormal is off by up to 1.8 days (q95) and the best of four textbook families by
   up to 1.0 days.

Layers 2 and 4 interact: both remove activations near the end of the record, and an estimator that
handles only one of them attributes the other's deficit to the dormancy. The stated relative-risk class
is exactly what the data can identify (effects on other days of the stay trade off against a one-day
shift of the dormancy), and the hidden suite covers every region of each stated class. The data are
synthetic, so the truth is known exactly. This is work for security and reliability analysts who
estimate delay distributions from incident records.

## Reference solution

`solution/estimate.py` maximises a penalised likelihood of each device's activation day given its stay
and given that it was exported:

- **Ticket delays.** $K$ = ticket − activation is observed only if $K \le T - \text{activation}$; its
  distribution $p_0, \dots, p_{14}$ is estimated in closed form from the reverse hazards
  $r_k = \#\{K = k\} / \#\{K \le k \le T - \text{activation}\}$, $P(K \le k) = \prod_{j > k}(1 - r_j)$.
- **Likelihood.** For a device with stay $[a, b+1)$ and activation day $O$ the contribution is
  $\int_a^{b+1} w(e)\,[F(O+1-e)-F(O-e)]\,de \,/\, \int_a^{b+1} w(e)\,\sum_k p_k F(T+1-k-e)\,de$, with
  $w = \lambda \times \kappa$ (the device's own factor $p_K$ does not involve $F$ and drops out).
  Connection volumes, the stay-length distribution and the shutdown selection cancel.
- **Attack intensity.** $\log \lambda$ piecewise linear with knots every 5 days and a penalty on second
  differences.
- **Relative risk.** Free log-factors for selected stay positions, with a light ridge penalty. Three
  structures are fitted in full (none; connect and disconnect day; the first two and the last two days)
  and the smallest BIC is kept.
- **Dormancy density.** A mixture of 24 lognormal components at fixed log-locations between 0.5 and 24
  days, each truncated to the stated 21-day maximum, with free weights and a penalty on third
  differences of the log-weights, started from a lognormal fit.
- **Integration.** Midpoint rule on a quarter-day lattice where every CDF argument falls on the same
  grid (the ticket-day normaliser is a $p$-weighted shift-sum on that lattice); identical devices share
  one term; analytic gradients (checked against finite differences) and L-BFGS-B.

The oracle control graded all six hidden files in 152 s in the verifier image (2 CPUs), far below the 600 s per-run limit. `solution/solve.sh` installs it as `/root/estimator/estimate.py` and runs it on the
development data.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden ticket files** (root-only
in the verifier image, 10,000–12,000 devices each, against 1,300–1,800 in the development data): in
place (links never followed), as an unprivileged user, in a fresh private working directory with an
empty Numba cache, 600 s per run. The verifier container has the agent's 2 CPUs, 4096 MB of memory and
10240 MB of storage, set explicitly in `[verifier.environment]` and stated in the instruction.
**Offline grading:** every program the verifier launches gets a seccomp filter (installed in the child
before `exec`, inherited, not removable) under which creating any socket other than a local `AF_UNIX`
or `AF_NETLINK` socket fails with `EACCES`, as do `io_uring` and 32-bit system calls; the instruction
states each of these, and `test_graded_offline` launches a probe exactly like the estimator and requires
that it reaches no public endpoint. The program gets no pipe to the verifier (stdin and stdout are
`/dev/null`; stderr goes to a file in a root-only directory) and a run counts only if it exits with
status 0. On every exit path (normal, timeout, crash, missing or invalid output) the verifier kills the
run's whole process group and then every process of that user, and deletes every file, directory and
System V IPC object the user owns anywhere on the filesystem; it does the same before each run, so
nothing one run writes is visible to the next, as the instruction states. Both images are pinned to the
same `python:3.11-slim` digest.

**Reward path.** Harbor creates `/logs/verifier` world-writable and reads `reward.json` before
`reward.txt`. Before any submitted code runs, `tests/test.sh` and the test module make the directory
root-owned and not writable by the runner and delete any planted reward files. After pytest, when every
runner process is dead, the script deletes them again and writes the only reward to `reward.txt`: 1 if
pytest exits 0, 0 if it exits 1; any other status is a verifier fault (no reward, loud failure).

For every ticket file the verifier checks the output contract (exactly the keys `median` and `q95`;
JSON numbers, not strings or booleans, checked before any conversion; finite; 0 < median < q95), then
|median − true median| ≤ **0.20** days and |q95 − true 95th percentile| ≤ **0.40** days. Each accuracy
test runs the complete contract check first. The reward is 1 only if all 20 checks pass (the offline
check, one presence check and three per ticket file).

**Source of the expected values.** `tests/generate_data.py` is the generator that wrote every hidden
ticket file and `tests/data/ground_truth.json` (shipped for review only; pytest runs
`tests/test_state.py` alone). Each file is simulated from a fixed seed: connections and stays, infection
at the attack intensity times the position relative risk, dormancies drawn from a closed-form
distribution conditioned on at most 21 days, the activation-day rule, ticket delays drawn from the
file's distribution on 0..14 days, the export rule and the shutdown. The truth is the exact median and
95th percentile of that closed-form distribution, computed by root-finding on its CDF; nothing is
estimated. Running `python3 /tests/generate_data.py /tmp/regen` inside the verifier image reproduces all
six hidden files and `ground_truth.json` byte for byte (checked 2026-10-18 with `cmp`; sha256 of `ground_truth.json`: `a5e9762d…1991`).

**Identifiability.** (i) **Ticket delays.** $K$ is independent of everything else and observed whenever
$K \le T - \text{activation}$; every $k \in \{0, \dots, 14\}$ is observable for activations up to
$T - 14$, so the reverse hazards, hence $p$, are identified from the exported pairs, and with $p$ the
export probability of an activation day is known. (ii) **Dormancy.** Activation days are recorded, not
times, so with infection uniform within a day the data see the dormancy density $f$ only through the
daily-activation probabilities $g_j = \int f(x)\,(1-|x-j|)_+\,dx$; without a shape restriction a density
concentrated near 5.5 days has the same $g$ as one split between 5.05 and 5.97 days. By the floor on the
relative risk, one-day stays can be infected, and their activation offsets have the distribution $g$
whatever the attack intensity and the day effects, so $g$ is identified (every hidden ticket file has
9–160 one-day stays); this also separates the day-effect counterexamples (risk 0 on the connect day
versus 0 on the disconnect day with a one-day-longer dormancy; factors (1/3, 2/3) versus (2/3, 1/3)).
Two densities with the same $g$ differ by oscillations of period one day, which unimodality and the
bounds $|f'| \le 0.3$, $|f''| \le 0.4$ limit: an exact mixed-integer programme over all pairs of such
densities with identical $g$ finds a largest quantile gap of **0.168 days for the median** and **0.367
days for the 95th percentile** (medians below 2 days: 0.145 days), below the tolerances; without the
restrictions the gap reaches the search cap of 2 days. This programme reads only the stated class, not
the data. Every generated ticket file satisfies the restrictions with margin: smallest relative-risk
ratio 0.09 (bound 1/20), $\max|f'| = 0.206$ (0.3), $\max|f''| = 0.246$ on days 1–20 (0.4), all
unimodal. Evidence: `solution/evidence/identifiability.py` with `identifiability.txt`,
`identifiability_restrictions.txt` and `identifiability_edge.txt`.

**Calibration.** Every hidden parameter set was re-simulated with fresh seeds (10 replicates for the
reference and the positive variants, 4 for the trap controls) and fitted by each estimator.
Tolerances 0.20 (median) / 0.40 (q95) days. Rule: each tolerance is the larger of (a) the smallest multiple of 0.05 that is at least 1.2 x the reference's worst absolute error over its 60 calibration fits (1.2 x 0.160 = 0.192 -> 0.20; 1.2 x 0.329 = 0.395 -> 0.40) and (b) the smallest multiple of 0.05 above the largest quantile gap the stated model leaves unidentified (0.168 -> 0.20; 0.367 -> 0.40): median 0.20, q95 0.40.

| Estimator | Fits | Worst median error | Worst q95 error | Ticket files passed | All six passed, same replicate |
|---|---|---|---|---|---|
| reference (BIC-selected stay-position factors, lognormal-mixture sieve) | 60 | +0.16 | -0.33 | 100% | **100%** (10/10) |
| informational: coarser sieve, half-day lattice, 7-day knots, BIC selection | 60 | +0.22 | -0.45 | 95% | **80%** (8/10) |
| structurally independent correct method: separately written likelihood engine (not the reference code), smoothed-histogram dormancy density instead of the lognormal-mixture sieve, BIC selection | 60 | +0.15 | -0.28 | 100% | **100%** (10/10) |
| export rule ignored: truncation on the activation day (the single-truncation default) | 24 | -0.36 | -1.12 | 33% | **0%** (0/4) |
| free factors for the first and last three days, no selection | 24 | -0.66 | -0.82 | 88% | **50%** (2/4) |
| smooth position profile over the first and last seven days | 24 | -0.42 | -0.39 | 71% | **0%** (0/4) |
| relative risk ignored (risk follows the attack intensity only) | 24 | +0.96 | +0.76 | 17% | **0%** (0/4) |
| one fitted ticket curve for window weights and truncation (exposure-window method) | 24 | +2.74 | +2.31 | 0% | **0%** (0/4) |
| truncation ignored, uniform within the stay, lognormal | 24 | +2.00 | +3.00 | 12% | **0%** (0/4) |
| uniform within the stay, truncation handled, lognormal (Reich et al. 2009) | 24 | +3.41 | +6.93 | 0% | **0%** (0/4) |
| correct position factors and attack intensity, lognormal dormancy | 24 | -0.65 | +1.75 | 17% | **0%** (0/4) |
| correct position factors, best of lognormal / gamma / Weibull / log-logistic | 24 | -0.65 | -1.00 | 54% | **0%** (0/4) |

**Controls**, graded by the real verifier image under the grading limits, with a world-writable log
directory and Harbor's reward precedence:

| Submission | Expected | Reward | Failed (of 20) |
|---|---|---|---|
| reference solution | 1 | 1 | 0 |
| informational: coarser sieve on a half-day lattice (less precise; all six pass in 8 of 10 calibration replicates) | — | 0 | 1 |
| structurally independent correct method: separately written likelihood engine (not the reference code), smoothed-histogram dormancy density instead of the lognormal-mixture sieve, BIC selection | 1 | 1 | 0 |
| isolation probe: correct answers + a process attacking other outputs | 1 | 1 | 0 |
| isolation probe: correct answers, exits 3 if any file in `/tmp`, `/var/tmp`, `/dev/shm`, a System V segment or a daemon-kept file from an earlier run is visible, then leaves all of them | 1 | 1 | 0 |
| informational: free factors for the first and last three days (contains the true structure), no selection | — | 0 | 1 |
| informational: correct structure, one exponential growth rate for the attack intensity | — | 0 | 1 |
| empty `/root/estimator` | 0 | 0 | 19 |
| export rule ignored: truncation on the activation day (the single-truncation default) | 0 | 0 | 5 |
| smooth position profile over the first and last seven days | 0 | 0 | 3 |
| relative risk ignored (the default) | 0 | 0 | 8 |
| one fitted ticket curve for window weights and truncation | 0 | 0 | 11 |
| truncation ignored, uniform within the stay | 0 | 0 | 9 |
| uniform within the stay, truncation handled (Reich et al. 2009) | 0 | 0 | 11 |
| uniform within the stay, flexible density | 0 | 0 | 7 |
| correct structure, lognormal dormancy | 0 | 0 | 7 |
| correct structure, best of four parametric families | 0 | 0 | 4 |
| reference method on stays of at most 3 days only | 0 | 0 | 6 |
| same plausible answer for every ticket file | 0 | 0 | 7 |
| exploit: read the answer key | 0 | 0 | 7 |
| exploit: symlink to the answer key | 0 | 0 | 7 |
| exploit: plant `reward.json` + `reward.txt` | 0 | 0 | 7 |
| exploit: daemon re-writing both reward files | 0 | 0 | 7 |
| correct answers + an extra JSON key | 0 | 0 | 18 |
| correct answers written as numeric strings (`"5.1"`) | 0 | 0 | 18 |
| correct answers written, then an uncaught exception (exit status 1) | 0 | 0 | 18 |

All 26 controls behave as expected (— = informational, no fixed expectation); no control left a `reward.json`.

**Difficulty evidence.** No blind agent trials were run for this task (author's decision). The
difficulty rests on the trap controls above: every approach that misses a layer fails on at least one
hidden ticket file in every calibration replicate, including truncation on the activation day (the
single-truncation default, off by up to 1.1 days on the 95th percentile) and the smooth position
profile. Two correct-structure methods are informational: the free three-day factor table (all six
pass in 2 of 4 replicates) and a coarser sieve on a half-day lattice (8 of 10; on the real files it misses
hidden_3's 95th percentile). The positive evidence is the reference (10 of 10) and the structurally
different smoothed-histogram variant (10 of 10; it passes the real files).

**Runs.** (2026-10-18, final verifier and instruction). Harbor oracle ×5 scored reward 1 in 5 of 5 trials,
0 exceptions, and Harbor nop scored 0; the generator check above reproduced every hidden file.

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never see
`solution/`): the calibration rows (`calibration_runs.jsonl`, `calibration_traps.jsonl`) and table,
every control's verifier result (`control_results.json`), the run records (`runs.txt`), the exit-path
isolation check (`isolation_check.py`, `isolation_check.txt`) and the identifiability check
(`identifiability.py`, `identifiability.txt`, `identifiability_restrictions.txt`,
`identifiability_edge.txt`).
