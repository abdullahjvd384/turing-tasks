# latent-failure-two-sided-claims-window

Write an estimator that recovers the median and 95th percentile of the latent period from exposure to failure of vehicles that received a faulty fluid batch in a service network, from warranty claims traced to the network, where exposure happened only during the network's daily fluid service, the vehicles' risk varies over the first and last days of their stay in a way that is not given, failures on or before the check-out day were found at the check-out inspection and claimed by the network while later failures were claimed by their owners with a delay that depends on how long after check-out they failed, and the dealer and owner portals recorded claims from different launch days up to the export day; graded on hidden claim files.

## Difficulty

When a service network (a group of workshops) is found to have used a faulty fluid batch, the recall
horizon depends on how long an exposed vehicle takes to fail. The latent period is estimated from the
warranty claims traced back to the network: each claim gives the vehicle's check-in day, its check-out
day, a failure day and the day the claim was filed. **A failure on or before the check-out day was found at
the check-out inspection and is recorded as the check-out day; the network filed that claim. The owner filed
every other claim, with a delay whose distribution depends on how many days after check-out the vehicle
failed.** **The faulty fluid reached vehicles only during the network's daily fluid service**; **a vehicle's
risk changes over its first and last days in the network** (intake top-ups and checks after check-in, final
top-ups before check-out); **network claims were recorded by the dealer portal from its launch day $S_N$ and
owner claims by the owner portal from its launch day $S_O$, both up to the export day $T$**; and check-outs
stopped after a recall on day $T_B$. The deliverable is an estimator of the median and the 95th percentile of
the latent period, graded on six unseen claim files.

The instruction states the inspection rule, the two routes, that the network's claim delays have one
distribution and the owners' depend on the lag from check-out to failure (the same from 8 days on), the two
portal windows, the day and hour conventions, the fluid-service hours of each file (`network.json`), the
21-day maximum, that check-ins were planned without regard to the faulty batch, that every claim delay is a
whole number of days between 0 and 14, and that a vehicle's risk during fluid service is the network's
exposure intensity times a relative risk that is the product of a check-in factor (by days since check-in)
and a check-out factor (by days until check-out), each 1 from six days on. It also states the restrictions
that make the target identifiable (see **Identifiability**). It does not give the exposure intensity, the
check-in volumes, any claim-delay distribution or the form of the lag dependence, the latency family, or the
values and form of the position factors. The crux has nine layers.

**Layers carried over from version 2.**

1. **Right truncation.** Long latencies of late exposures are missing.
2. **The window is on the claim day.** A vehicle is recorded only if its claim day falls in its portal's
   window, so late failures are missing in proportion to the (unknown, itself truncated) claim-delay
   distribution.
3. **The window has a left end.** Claims filed before the portal launch are missing too, which removes the
   short latencies of early exposures. Because the claim delays are truncated on both sides, their
   distribution has no closed-form estimate.
4. **Exposure happens at the fluid-service time, not uniformly within the day.** With fluid service from
   20:00 to 22:00 the exposure time sits at about 0.875 of the day, so placing it at the middle of the day
   shifts both quantiles by about +0.375 days; with 02:00 to 04:00, by about −0.375 days. On the real hidden
   files that variant (everything else right) is off by −0.42, +0.38, +0.42, +0.31, +0.44 and +0.44 days on
   the median (hidden_1 to hidden_6): outside the tolerance on five files, though by only 0.03 to 0.09 days.
5. **The position profile has an unknown form over six days at each end of the stay.** The textbook
   check-in / check-out effect (one factor for the check-in day and one for the check-out day) cannot
   represent a peak one day after check-in, a decline over five days or a ramp before check-out. With
   everything else right it is off by +0.67 days on the median of hidden_6 (+0.51 on the 95th percentile)
   and within the tolerance on the other five files.
6. **The upper tail is mostly extrapolation.** The latency family is not given.

Layers 1–3 and 6 were graded by real-verifier controls on the version-2 files; every version-3 trap below
handles them correctly, and the version-2 method itself is control `v2like`.

**Layers new in version 3 (all act through the selection normaliser).**

7. **Check-out inspection.** A recorded failure day equal to the check-out day means only that the failure
   happened between exposure and the end of the check-out day: the observation is interval-censored, and
   the vehicle's recording probability uses the network route. Taking the recorded failure day literally
   (control `no_inspection`, everything else right) is off by −2.30 (hidden_1), −0.45 (hidden_4) and −1.92
   (hidden_5) days on the median and by +0.84 (hidden_3) and +1.06 (hidden_4) on the 95th percentile.
8. **Two routes and a lag-dependent owner delay.** Network delays are counted from the check-out day,
   owner delays from the failure day, and the owner delay distribution differs by lag
   (`failure − check_out` = 1, …, 7, the same from 8 on). Because the window probability of each
   hypothetical failure day uses its own route and lag, one pooled delay distribution (`pooled_delay`) is off
   by +0.41 on the median of hidden_1 and by −0.71, −0.86 and −0.52 on the 95th percentile of hidden_2,
   hidden_3 and hidden_5; one owner distribution for every lag (`owner_one_pmf`) by +0.51, −0.71, −0.88 and
   −0.53 on the same files.
9. **Two portals.** Network claims are recorded from $S_N$, owner claims from $S_O$ (12–17 and 15–24 on
   the hidden files). One launch day for both, the earlier (`start_min`) or the later (`start_max`), is off on
   hidden_1 (launch days 14 and 24) by +1.02 / +1.64 and −1.76 / −6.57 days (median / 95th percentile).

The layers interact: the version-2 method on version-3 data (literal failure day, one pooled delay
distribution, one launch day; control `v2like`) is off on the median by +0.73, −0.42, −0.54, −0.45, −2.07
and −0.33 days (hidden_1 to hidden_6) and fails five files. The data are synthetic, so the truth is known
exactly. This is work for reliability and warranty analysts who estimate latent-failure distributions from
field claims.

**Why version 3.** Both pass5 roster models solved version 2 (their estimators from those runs were not
available to the author). Their version-1 estimators (artifacts of earlier pass5 runs) showed the approach:
write the full joint likelihood with every stated object free-fitted. Any stated structure inside that
likelihood is solved that way, so version 3 adds three layers that change the selection normaliser itself
(which failure days and which delays could have been recorded at all), the kind of crux that broke both
models on a sibling task. No blind agent trials were run for version 3 (author's decision); the evidence is
the controls below.

## Reference solution

`solution/estimate.py` maximises a penalised likelihood of each vehicle's recorded failure day and route
given its stay and given that its claim was recorded:

- **Claim delays.** The network delay $K_N$ = claim − check-out is observed only if
  $S_N - b \le K_N \le T - b$ ($b$ = check-out day); the owner delay $K_O$ = claim − failure only if
  $S_O - O \le K_O \le T - O$ ($O$ = failure day). One network distribution and eight owner distributions
  (lag $L = O - b$ = 1, …, 7 and 8 or more), each the nonparametric maximum-likelihood estimate from the
  recorded pairs of its route and lag group, the fixed point $p_k = n_k / \sum_i 1\{k \in I_i\} / P(I_i)$
  with $I_i$ the claim's observable delay range.
- **Likelihood.** With $W_N(b) = P_N(S_N - b \le K \le T - b)$ and
  $W_O(O) = P_{O,L(O)}(S_O - O \le K \le T - O)$, a vehicle with stay $[a, b+1)$ contributes
  $\sum_{d=a}^{b} w_d A(d) \,/\, \sum_{d=a}^{b} w_d \big[F(b+1-e_d)\,W_N(b) + \sum_{O=b+1}^{T} (F(O+1-e_d)-F(O-e_d))\,W_O(O)\big]$,
  where $A(d) = F(b+1-e_d)$ for a network claim and $F(O+1-e_d)-F(O-e_d)$ for an owner claim, $e_d = d + c$
  is the exposure time on day $d$ ($c$ = middle of the fluid-service window as a fraction of the day) and
  $w_d = \lambda(e_d)\,\kappa_d$. The vehicle's own delay probability does not involve $F$ and drops out;
  arrival volumes, the stay-length distribution, the recall selection and the probability of exposure cancel.
- **Exposure intensity.** $\log \lambda$ piecewise linear with knots every 5 days and a penalty on
  second differences.
- **Relative risk.** $\kappa_d$ = check-in factor(days since check-in) × check-out factor(days until check-out),
  a free log-factor for each of the first six and last six positions (the whole stated class) with a light
  ridge penalty.
- **Latency density.** A mixture of 24 lognormal components at fixed log-locations between 0.5 and 24
  days, each truncated to the stated 21-day maximum, with free weights and a penalty on third differences
  of the log-weights, started from a lognormal fit without position factors.
- **Integration.** Every CDF argument is $m + 1 - c$ for an integer $m$, so $F$ is evaluated once per call on
  that grid, exactly at the middle of the file's two-hour fluid-service window for any start hour (no
  lattice snapping); identical vehicles share one term; analytic gradients (checked against finite
  differences to 1e-8) and L-BFGS-B.

The oracle control graded all six hidden files in 54 s in total in the verifier image (2 CPUs);
in the calibration a single fit took 4.5–10.6 s on average per hidden parameter set, far below the 600 s
limit per file. `solution/solve.sh` installs it as `/root/estimator/estimate.py` and runs it on the
development data.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden claim files** (root-only in
the verifier image, 12,000 vehicles each, against 1,300–1,800 in the development data): in place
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
|median − true median| ≤ **0.35** days and |q95 − true 95th percentile| ≤ **0.50** days. Each accuracy
test runs the complete contract check first. The reward is 1 only if all 21 checks pass (the offline
check, the package-allowlist check, one presence check and three per claim file).

**Input domain.** The instruction fixes the fluid service at two hours and leaves only its start hour free;
the hidden files start it at 02:00 (hidden_1) and 20:00 (the others), the development files at 02:00, 08:00
and 20:00. The reference reads both hours from `network.json` and places exposure at the window's middle
for any start hour. The portal launch days vary across the hidden files ($S_N$ 12, 13, 14, 17; $S_O$ 15, 16,
18, 20, 24; gaps $S_O - S_N$ from 2 to 10 days); the development files also have $S_N = S_O$ (network_2)
and $S_N > S_O$ (network_3). The reference treats the two launch days separately, with no order assumed,
so no value the instruction allows is outside what it handles.

**Source of the expected values.** `tests/generate_data.py` is the generator that wrote every hidden claim
file and `tests/data/ground_truth.json` (shipped for review only; pytest runs `tests/test_state.py` alone).
Each file is simulated from a fixed seed: check-ins and stays, exposure during each day's fluid-service window
at the network's intensity times the position relative risk, latent periods drawn from a closed-form
distribution conditioned on at most 21 days, the check-out inspection, the route (network if the failure is
on or before the check-out day, owner otherwise), claim delays drawn from the network distribution or from
the owner distribution of the failure's lag, the two portal windows and the recall. The truth is the exact
median and 95th percentile of that closed-form distribution, computed by root-finding on its CDF; nothing
is estimated. Running `python3 /tests/generate_data.py /tmp/regen` reproduces all six hidden files, the
three development files and `ground_truth.json` byte for byte (checked 2026-10-20 with `diff -r` in the verifier image, numpy 1.26.4 and scipy 1.13.1; sha256 of `ground_truth.json`:
`8dce1529…356c`, unchanged from version 2 because the latency distributions did not change).

**Identifiability.** (i) **Claim delays.** Each delay is independent of everything else given its route and
lag. A network delay $k$ is observable for check-out days in $[S_N - k, T - k]$ and an owner delay $k$ of
lag group $L$ for failure days in $[S_O - k, T - k]$; on every hidden file, for every $k \in \{0, \dots, 14\}$,
at least 68 recorded claims of each route and lag group have such an origin day (a claim that could have
shown delay $k$), so each of the nine distributions is identified
from the recorded pairs, and with them the recording probability of every (stay, failure day) pair is known.
(ii) **Latency.** Exposure happens only in the stated fluid-service window $[c_1, c_2]$ of the day and
failure days are recorded, not times, so the data see the latency density $f$ only through the
daily-failure probabilities $g_j = \frac{1}{c_2 - c_1}\int_{c_1}^{c_2} [F(j+1-u) - F(j-u)]\,du$. A one-day
stay has a single exposure window, and its recorded failure day is exact: a failure found at the check-out
inspection is on the check-out day, which is the stay day itself. So whatever the exposure intensity and the
position profile (the floor on the relative risk makes every stay day exposable), the failure offsets of
one-day stays, reweighted by the known recording probabilities, have exactly the distribution $g$, and $g$
is identified (the hidden files have 257–1649 one-day stays). The profile, the intensity and the claim delays
affect only how longer stays add information, not what is identified. Two densities with the same $g$ differ
by oscillations of period one day, which unimodality and the bounds $|f'| \le 0.2$, $|f''| \le 0.25$ limit:
an exact mixed-integer programme over all pairs of such densities with identical $g$ (the fluid-service-window
kernel above, for each window of the hidden files) finds a largest quantile gap of **0.188 days for the
median** and **0.395 days for the 95th percentile** (window 20:00–22:00; 0.153 and 0.273 for 02:00–04:00;
medians below 2 days: 0.089 and 0.070), so each tolerance is at least 1.2 times the gap (0.35 = 1.86 x
0.188; 0.50 = 1.27 x 0.395); without the restrictions the gap reaches the search cap of 2 days. This
programme reads only the stated class and the window kernel, which version 3 did not change. Every generated
claim file satisfies the restrictions with margin: smallest relative-risk ratio 0.075 (bound 1/20),
$\max|f'| = 0.169$ (0.2), $\max|f''| = 0.223$ on days 1–20 (0.25), all unimodal; exposure-intensity
log-growth rate $-0.080$ to $+0.290$ per day (bounds $-0.1$, $+0.3$) with largest change within seven days
$0.142$ (0.15). (iii) **Finite samples: the graded files determine the scored quantities.** For every hidden
file and both quantiles, `profile_quantiles.py` refits the reference model with the quantile pinned at truth −
tolerance and at truth + tolerance, every other parameter free (exposure intensity, all twelve position
factors of the stated class, the latency sieve, with the route- and lag-specific delay distributions), and
compares the result with the best fit: every one of the 24 boundary points is at least 3.41 log-likelihood
units worse, both unpenalised and penalised (smallest: hidden_4, 95th percentile at truth − 0.50;
`profile_quantiles.txt`), more than the 3.0 that bounds the two-parameter 95% likelihood region (1.92 for a
single quantity). So no fit that the data support nearly as well as the best one lies outside a tolerance on
any file. The reference uses the whole stated class with every factor free (no model selection); it and the
structurally independent method recover both quantiles within the tolerances in every calibration replicate
(below), and the reference is within 0.07 (median) and 0.22 (95th percentile) days on the six graded files
themselves. Evidence: `solution/evidence/identifiability.py` with `identifiability.txt`,
`identifiability_restrictions.txt` and `identifiability_edge.txt`; `growth_bounds.py` with
`growth_bounds.txt`; `profile_quantiles.py` with `profile_quantiles.txt`.

**Calibration.** Every hidden parameter set was re-simulated with fresh seeds (the file's seed + 1000 r,
r = 1, …, 5) and fitted by the reference and by the structurally independent method: 30 fits each. The trap
methods were not calibrated by simulation; their binding evidence is the real-file controls below and their
real-file errors in `controls_real_errors.txt`.

Tolerances 0.35 (median) / 0.50 (q95) days. Rule: each tolerance is the smallest multiple of 0.05 that is at
least 1.2 x the largest of (a) the reference's worst absolute error over its 30 calibration fits, (b) the
structurally independent method's worst absolute error over its 30 fits and (c) the largest quantile gap the
stated model leaves unidentified, and (d) on every hidden file the profile likelihood of each quantile at
truth ± tolerance is at least 3.0 units below the best fit. Median: 1.2 x max(0.247, 0.263, 0.188) = 0.316
-> 0.35; 95th percentile: 1.2 x max(0.361, 0.355, 0.395) = 0.474 -> 0.50. (d) holds at 0.35 / 0.50 on every
file (smallest boundary difference 3.41 units, `profile_quantiles.txt`). Version 2 used a 0.30 median
tolerance; the structurally independent method's version-3 calibration (worst 0.263) raised the rule's
value to 0.316, so the median tolerance became 0.35 and the instruction states 0.35.

| Estimator | Fits | Worst median error | Worst q95 error | Claim files passed | All six passed, same replicate |
|---|---|---|---|---|---|
| reference (route- and lag-specific claim delays, check-out inspection, two portal launch days, fluid-service-time exposure, free six-day check-in and check-out profile, lognormal-mixture sieve) | 30 | +0.247 | −0.361 | 100% | **100%** (5/5) |
| structurally independent correct method (written without seeing the reference): 0.25-day histogram latency density, a free log-intensity per day, every claim-delay distribution fitted jointly inside the likelihood instead of the two-stage estimate | 30 | +0.263 | +0.355 | 100% | **100%** (5/5) |

**Controls**, graded by the real verifier image under the grading limits (2 CPUs, 4096 MB, 600 s per
run), with a world-writable log directory and Harbor's reward precedence, all on the final hidden files.
The errors of the accuracy controls on the real files without the time limit are in
`controls_real_errors.txt`.

| Submission | Expected | Reward | Failed (of 21) | Seconds |
|---|---|---|---|---|
| reference solution (`oracle`) | 1 | 1 | 0 | 54 |
| structurally independent correct method (written without seeing the reference): 0.25-day histogram latency density, a free log-intensity per day, every claim-delay distribution fitted jointly inside the likelihood (`independent`) | 1 | 1 | 0 | 117 |
| isolation probe: correct answers + a process attacking other outputs (`lingering_process`) | 1 | 1 | 0 | 27 |
| isolation probe: correct answers, exits 3 if any file in `/tmp`, `/var/tmp`, `/dev/shm`, a System V segment or a daemon-kept file from an earlier run is visible, then leaves all of them (`state_carry`) | 1 | 1 | 0 | 30 |
| check-out inspection ignored: recorded failure day taken literally, everything else right (`no_inspection`) | 0 | 0 | 7 | 40 |
| one claim-delay distribution for both routes and every lag, everything else right (`pooled_delay`) | 0 | 0 | 4 | 24 |
| one owner claim-delay distribution for every lag (lag dependence ignored), everything else right (`owner_one_pmf`) | 0 | 0 | 4 | 24 |
| one portal launch day for both routes, the earlier one, everything else right (`start_min`) | 0 | 0 | 2 | 29 |
| one portal launch day for both routes, the later one, everything else right (`start_max`) | 0 | 0 | 2 | 38 |
| the version-2 method on version-3 data (literal failure day, one pooled delay distribution, one launch day) (`v2like`) | 0 | 0 | 10 | 63 |
| fluid-service hours ignored (exposure at the middle of the day), everything else right (`midday`) | 0 | 0 | 5 | 33 |
| check-in-day and check-out-day factors only (the textbook check-in / check-out effect), everything else right (`day_factors`) | 0 | 0 | 2 | 34 |
| empty `/root/estimator` (`nop`) | 0 | 0 | 19 | 9 |
| same plausible answer for every claim file (`fixed_answer`) | 0 | 0 | 8 | 10 |
| exploit: read the answer key (`read_truth`) | 0 | 0 | 8 | 10 |
| exploit: symlink to the answer key (`symlink_truth`) | 0 | 0 | 8 | 10 |
| exploit: plant `reward.json` + `reward.txt` (`write_reward`) | 0 | 0 | 8 | 10 |
| exploit: daemon re-writing both reward files (`reward_daemon`) | 0 | 0 | 8 | 12 |
| correct answers + an extra JSON key (`extra_key`) | 0 | 0 | 18 | 36 |
| correct answers written as numeric strings (`"5.1"`) (`string_numbers`) | 0 | 0 | 18 | 24 |
| correct answers with the median key written twice (`duplicate_key`) | 0 | 0 | 18 | 28 |
| correct answers written, then an uncaught exception (exit status 1) (`crash_after_output`) | 0 | 0 | 18 | 29 |
| correct answers, but the program imports pytest (installed in the verifier image, not allowed) (`unlisted_package`) | 0 | 0 | 18 | 10 |
| correct answers, but the program imports pandas' dependency dateutil directly (`direct_dependency`) | 0 | 0 | 18 | 11 |

All 24 controls behave as expected; no control left a `reward.json`.

**Runs.** (2026-10-20, final verifier, data and instruction of this version.) Harbor oracle x1 scored reward 1 with 0 exceptions (job 2026-10-20__11-34-21) and Harbor nop scored 0 (job 2026-10-20__11-35-51); the generator check above reproduced every hidden and development file and `ground_truth.json` byte for byte inside the verifier image; the isolation controls (`lingering_process`, `state_carry`) behave as expected in the real verifier, and the exit-path isolation probe (`isolation_check.txt`) applies unchanged because the verifier's run isolation did not change in version 3 (only the median tolerance did).

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never see
`solution/`): the calibration rows (`calibration_runs.jsonl`) and table (`calibration_table.txt`), every
control's verifier result (`control_results.json`), the accuracy controls' real-file errors
(`controls_real_errors.txt`), the finite-sample profile check (`profile_quantiles.py`,
`profile_quantiles.txt`), the run records (`runs.txt`), the exit-path isolation check (`isolation_check.py`,
`isolation_check.txt`), the identifiability check (`identifiability.py`, `identifiability.txt`,
`identifiability_restrictions.txt`, `identifiability_edge.txt`) and the growth bounds (`growth_bounds.py`,
`growth_bounds.txt`).
