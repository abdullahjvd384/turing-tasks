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
   04:00, by about −0.375 days. {UNIFORM_DAY}
5. **The position profile has an unknown form over six days at each end of the stay.** The textbook
   check-in / check-out effect (one factor for the check-in day and one for the check-out day, the class of
   this family's earlier tasks) cannot represent a peak one day after check-in, a decline over five days or
   a ramp before check-out. {EDGE_ONLY} Inside the stay, exposure follows the network's intensity times the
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
`network.json`), without a time limit. On the final hidden files: {STAND_INS}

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
- **Integration.** A quarter-day lattice on which the fluid service time of every file falls (the windows are
  02:00–04:00, 08:00–10:00 or 20:00–22:00, centred on lattice points); the window normaliser is a
  $p$-weighted shift-sum of $F$; identical vehicles share one term; analytic gradients (checked against finite
  differences) and L-BFGS-B.

{ORACLE_TIME} `solution/solve.sh` installs it as `/root/estimator/estimate.py` and runs it on the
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
root-owned and not writable by the runner and delete any vehicleed reward files. After pytest, when every
runner process is dead, the script deletes them again and writes the only reward to `reward.txt`: 1 if
pytest exits 0, 0 if it exits 1; any other status is a verifier fault (no reward, loud failure).

For every claim file the verifier hands the program `claims.csv`, `portal.json` and `network.json`,
checks the output contract (exactly the keys `median` and `q95`; JSON numbers, not strings or booleans,
checked before any conversion; no duplicate keys; finite; 0 < median < q95), then
|median − true median| ≤ **{TM}** days and |q95 − true 95th percentile| ≤ **{TQ}** days. Each accuracy
test runs the complete contract check first. The reward is 1 only if all 21 checks pass (the offline
check, the package-allowlist check, one presence check and three per claim file).

**Source of the expected values.** `tests/generate_data.py` is the generator that wrote every hidden claim
file and `tests/data/ground_truth.json` (shipped for review only; pytest runs `tests/test_state.py` alone).
Each file is simulated from a fixed seed: check-ins and stays, exposure during each day's fluid-service window
at the network's intensity times the position relative risk, latent periods drawn from a closed-form
distribution conditioned on at most 21 days, the failure-day rule, claim delays drawn from the file's
distribution on 0..14 days, the portal window and the recall. The truth is the exact median
and 95th percentile of that closed-form distribution, computed by root-finding on its CDF; nothing is
estimated. {REGEN}

**Identifiability.** (i) **Claim delays.** $K$ is independent of everything else and observed whenever
$S - \text{failure} \le K \le T - \text{failure}$; every $k \in \{0, \dots, 14\}$ is observable for the
failure days in $[S - k, T - k]$, which every claim file contains, so $p$ is identified from the recorded
pairs, and with $p$ the recording probability of each failure day is known. (ii) **Latency.** Exposure
happens only in the stated fluid-service window $[c_1, c_2]$ of the day and failure days are recorded, not
times, so the data see the latency density $f$ only through the daily-failure probabilities
$g_j = \frac{1}{c_2 - c_1}\int_{c_1}^{c_2} [F(j+1-u) - F(j-u)]\,du$. A one-day stay has a single exposure
window, so whatever the exposure intensity and the position profile (the floor on the relative risk makes
every stay day exposable), the failure offsets of one-day stays have exactly the distribution $g$, and $g$ is
identified (the hidden files have {ONE_DAY} one-day stays). The profile, the intensity and the claim delays
affect only how longer stays add information, not what is identified. Two densities with the same $g$
differ by oscillations of period one day, which unimodality and the bounds $|f'| \le 0.2$,
$|f''| \le 0.25$ limit: an exact mixed-integer programme over all pairs of such densities with identical $g$
(the fluid service-window kernel above, for each window of the hidden files) finds a largest quantile gap of
**{GAP_M} days for the median** and **{GAP_Q} days for the 95th percentile** {GAP_DETAIL}; without the
restrictions the gap reaches the search cap of 2 days. This programme reads only the stated class, not the
data. Every generated claim file satisfies the restrictions with margin: smallest relative-risk ratio
0.075 (bound 1/20), $\max|f'| = 0.158$ (0.2), $\max|f''| = 0.170$ on days 1–20 (0.25), all unimodal;
exposure-intensity log-growth rate $-0.090$ to $+0.290$ per day (bounds $-0.1$, $+0.3$) with largest change
within seven days $0.142$ (0.15). (iii) **Finite samples: the graded files determine the scored quantities.** For every hidden file and both
quantiles, `profile_quantiles.py` refits the reference model with the quantile pinned at truth − tolerance and
at truth + tolerance, every other parameter free (exposure intensity, all twelve position factors of the stated
class, the latency sieve), and compares the result with the best fit: every one of the 24 boundary points is at
least {PQ_MIN} log-likelihood units worse (`profile_quantiles.txt`), more than the 3.0 that bounds the
two-parameter 95% likelihood region (1.92 for a single quantity). So no fit that the data support nearly as
well as the best one lies outside a tolerance on any file. The reference uses the whole stated class with every
factor free (no model selection), and it and the structurally independent method recover both quantiles within
the tolerances in every calibration replicate (below); the reference is within {REF_REAL} days on the six graded
files themselves. Evidence:
`solution/evidence/identifiability.py` with `identifiability.txt`, `identifiability_restrictions.txt` and
`identifiability_edge.txt`; `growth_bounds.py` with `growth_bounds.txt`; `profile_quantiles.py` with
`profile_quantiles.txt`.

**Calibration.** {CAL_INTRO}

{CAL_TABLE}

**Controls**, graded by the real verifier image under the grading limits (2 CPUs, 4096 MB, 600 s per
run), with a world-writable log directory and Harbor's reward precedence, all on the final hidden files.
The errors of the accuracy controls on the real files without the time limit are in
`controls_real_errors.txt`.

{CONTROLS_TABLE}

**Difficulty evidence.** No blind agent trials were run for this task (author's decision). Evidence here:
every method that skips a crux layer scores 0 with the real verifier on the real hidden files (table
above), including the two new layers on their own (fluid-service timing ignored; check-in-day and check-out-day
factors only), and the roster models' own estimators for the closest task of the family fail every or
nearly every hidden file by 0.5–1.3 days (see **Difficulty**). Two structurally different correct methods
score 1: the reference (lognormal-mixture sieve) and a smoothed-histogram latency density, each with the
full position profile and the fluid-service timing.

**Runs.** {RUNS}

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never see
`solution/`): the calibration rows (`calibration_runs.jsonl`) and table, every control's verifier result
(`control_results.json`), the accuracy controls' real-file errors (`controls_real_errors.txt`), the run
records (`runs.txt`), the exit-path isolation check (`isolation_check.py`, `isolation_check.txt`), the
identifiability check (`identifiability.py`, `identifiability.txt`, `identifiability_restrictions.txt`,
`identifiability_edge.txt`) and the growth bounds (`growth_bounds.py`, `growth_bounds.txt`).
