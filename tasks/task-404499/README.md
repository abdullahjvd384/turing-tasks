# binned-error-cascades

Write an estimator that recovers the branching matrix and the endogenous fractions of the errors of three services of an order pipeline, modelled as a Hawkes process with truncated power-law delays and a hidden activity level made of a shared day factor, a shared traffic regime and a health regime per service, when only the number of errors of each service in each recorded minute is available, graded on hidden datasets.

## Difficulty

In an order pipeline, one error causes others. A rejected order is retried by the client within seconds or re-submitted
by hand within minutes, and the new attempt can fail again: at the same service, downstream, or at the gateway's own
throttles and duplicate-order checks. Site-reliability engineers need to know how much of the error load is **knock-on**
(caused by earlier errors) and how much comes from the services' own background faults: knock-on errors are removed by
fixing retry and back-off policies, background errors by fixing the services. In point-process terms these are the
branching structure of a multivariate Hawkes process: the endogenous fraction of each service and the spectral radius
of the branching matrix. The deliverable is an estimator, graded on six unseen datasets from the same family.

The cascade model, the level's law, the recording rule, the metrics and the tolerances are stated exactly. The data are
what monitoring systems keep: **per-minute error counters** (60 sessions x 390 minutes x 3 services), never the error
times. Two features make the stated model hard to estimate correctly.

1. **Complete temporal aggregation.** The delay from an error to the error it triggers is a truncated power law with
   onset $ c \in [1, 5] $ s: 66-90 % of the triggered errors fall in their parent's minute (`premise_facts.txt`). Inside
   a minute the order of events, and hence the direction of triggering, is gone; within-minute triggering shows only as
   **extra variance and lag-0 covariance of the counts**, which is exactly where the hidden level also puts its
   variance. What still separates them is second order: triggering adds variance proportional to the local rate, the
   level adds variance proportional to its square, and the time-of-day profile moves the rate by a factor of 3-5 in
   every session; the direction of cross-excitation survives only in the **asymmetry of the cross-covariances at lags
   of one minute or more** (the kernel's tail).
   - **Bin-level autoregressions** (INAR(p) / Poisson autoregression of each count on lagged counts, Kirchner 2016,
     2017) cannot use lag 0 and read the level as excitation: a matrix entry off by 0.51-0.74 and the spectral radius
     by 0.28-0.67 on the hidden files (Controls).
   - **Spreading each minute's errors uniformly over the minute and running a continuous-time Hawkes estimator** (an
     EM over parents with the level integrated out, written for about 20,000 exact event times) splits same-minute
     pairs between both directions, and on these files (400,000-460,000 errors, about 200 pairs within 600 s per
     error) it did not finish one dataset in 28-31 minutes, far beyond the 600-s limit (Controls).
   - The consistent approach is the exact law of the binned counts: their first and second moments are exact
     functionals of the resolvent of the kernel, binned exactly, inside a likelihood (here a Gaussian composite
     likelihood; Cheysson & Lang 2022 for the stationary case without a level).
2. **A hidden three-factor activity level with shared parts.** The background is a profile times
   $ L_i = F \, M(t) \, U_i(t) $: a day factor and a traffic regime shared by the three services (they carry the same
   orders) and a health regime per service. The shared factors put a large **symmetric** covariance on every pair of
   services at every lag (lag-0 correlation of two services' counts 0.20-0.66 in the middle of the session,
   `data_plots.txt`), which a model without them reads as mutual excitation; the health regimes (mean length 8-19
   minutes) are persistent within the kernel's 10-minute tail.
   - Without the level (the binned-moment likelihood itself, level removed): entries off by 0.39-0.54, spectral
     radius by 0.31-0.62.
   - One constant level per session and service (a random effect): entries off by 0.22-0.40, spectral radius by
     0.23-0.43.
   - A smoothed level (Gaussian smoother of each session's counts, 5 or 15 minutes, then the autoregression): entries
     off by 0.24-0.42 (5 min) and 0.26-0.42 (15 min), spectral radius by 0.16-0.49 and 0.00-0.27.

**An agent's own checks cannot see the errors.** No ground truth is shipped. Each shortcut fits the counts' means
and low-order covariances reasonably and gives a plausible answer; an agent that simulates its own assumptions
(uniform times within the minute, no shared level) validates its estimator on data without the confound. The
structure is visible in the data (strong lag-0 cross-covariance, slow decay of the covariances over tens of
minutes, asymmetric lag-1 cross-covariances: `data_plots.txt`), but only a model of the binned process with the
stated level separates triggering from the level.

**Expert time: about 18 hours**, best case, for a statistician who already fits Hawkes processes: 2 h to explore the
counts (profiles, covariances, outages); 4 h to derive the exact first and second moments of the binned Cox-Hawkes
process (resolvent, cell kernel, binning, the three-factor level covariance); 5 h to implement them with a composite
likelihood and an exact gradient fast enough for 600 s on 2 CPUs; 4 h to validate the moments and the estimator on
simulations with the shared level and outages; 3 h for the endogenous fractions and robustness. The agent budget
(5 h) exceeds one tenth of this.

**Scientific background.** Hawkes processes and their cluster representation: Hawkes (1971); Hawkes & Oakes (1974);
second-order structure of Hawkes processes: Bacry, Mastromatteo & Muzy (2015). Binned (aggregated) Hawkes processes:
Kirchner (2016, 2017) for the INAR approximation; Cheysson & Lang (2022) for spectral (Whittle) estimation from
counts. Composite likelihood: Varin, Reid & Firth (2011). Cox (doubly stochastic) processes with Markov-modulated
intensity: Fischer & Meier-Hellstern (1993). Retries, back-off and cascading failures: Brooker (2015); Beyer et al.
(2016); Bronson et al. (2021).
- Bacry, E., Mastromatteo, I., Muzy, J.-F. (2015). Hawkes processes in finance. *Market Microstructure and Liquidity*
  1(1), 1550005.
- Beyer, B., Jones, C., Petoff, J., Murphy, N. R. (2016). *Site Reliability Engineering*. O'Reilly (ch. 4, 22).
- Bronson, N., Aghayev, A., Charapko, A., Zhu, T. (2021). Metastable failures in distributed systems. *HotOS '21*.
- Brooker, M. (2015). Exponential backoff and jitter. *AWS Architecture Blog*.
- Cheysson, F., Lang, G. (2022). Spectral estimation of Hawkes processes from count data. *Annals of Statistics*
  50(3), 1722-1746.
- Fischer, W., Meier-Hellstern, K. (1993). The Markov-modulated Poisson process (MMPP) cookbook. *Performance
  Evaluation* 18(2), 149-171.
- Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. *Biometrika* 58(1), 83-90.
- Hawkes, A. G., Oakes, D. (1974). A cluster process representation of a self-exciting process. *Journal of Applied
  Probability* 11(3), 493-503.
- Kirchner, M. (2016). Hawkes and INAR(infinity) processes. *Stochastic Processes and their Applications* 126(8),
  2494-2525.
- Kirchner, M. (2017). An estimation procedure for the Hawkes process. *Quantitative Finance* 17(4), 571-595.
- Varin, C., Reid, N., Firth, D. (2011). An overview of composite likelihood methods. *Statistica Sinica* 21(1), 5-42.

**Physical premise.** The story is the error counters of three services of an online brokerage's order pipeline
(gateway, risk check, router) in regular US sessions. The pipeline handles only regular-session orders; deployments and
configuration changes happen outside sessions; load stays below capacity. A counter counts only errors its service
originates (an error returned by another service and a timeout on a call to it are counted under that service's code;
infrastructure errors elsewhere). Every generated effect against the real mechanism (`premise_facts.txt`):

| Quantity | Generated (hidden data) | Real-world range | Source |
|---|---|---|---|
| Schedule | 60 sessions of 09:30-16:00, independent; no traffic outside sessions | an order pipeline serving the regular session; orders entered outside it are rejected by the front end (instruction) | exchange hours; stated in the instruction |
| Error rates | 4.8-7.9 errors per minute and service, 6,700-7,600 per session in all | hundreds to thousands of requests per second at an error ratio of 0.01-0.1 % (a 99.9 % availability objective allows 0.1 %) give a few originated errors per minute | Beyer et al. (2016), ch. 4 |
| Delay to a triggered error | truncated power law, $ c $ = 1-4.5 s, $ \gamma $ = 0.55-0.85, cut at 600 s: 11-43 % within 1 s, median 1.4-9.6 s, 90 % within 16-120 s, 2-10 % beyond 2 min | the sub-second part: fast-fail rejections (a validation error, a throttle) that client libraries retry at once with a short back-off base of 0.1-1 s; the body: retries after timeouts of 1-5 s with jittered exponential back-off; the tail: orders re-submitted by hand (human response times are heavy-tailed) and connection re-establishment back-off. A latency mode (a near-deterministic timeout delay) is not modelled; at 60-s resolution it is invisible | Brooker (2015); Beyer et al. (2016), ch. 22 |
| Cascade structure | entries up to 0.50; one-way chains, a ring (hidden_2), a hub (hidden_4), mutual pairs; diagonals 0.06-0.50 | a failed order is retried or re-submitted and the new attempt can fail at the same service, downstream (retry load, partial state) or upstream at the gateway's own checks (per-account throttles after repeated attempts, duplicate-order rejections of re-submissions) | Beyer et al. (2016), ch. 22; Bronson et al. (2021) |
| Branching size | spectral radius 0.23-0.61, endogenous fractions 0.19-0.68; children per error Poisson (at most 21 % of errors have two or more children) | retry amplification below 1 in normal operation; at or above 1 a metastable failure, excluded (no major incidents). Real retry counts are bounded per request, an approximation of the Poisson law | Bronson et al. (2021) |
| Day factor $ F $ | lognormal, log-sd 0.20-0.30, shared; the per-minute rate varies by 25-50 % between sessions (coefficient of variation, all factors together) | the day's order traffic follows the day's market activity, which has a daily component in multiplicative volume models; the size is a modelling assumption, stated as a range | Brownlees, Cipollini and Gallo (2011) |
| Traffic regime $ M $ | shared, Markov jumps, log-sd 0.25-0.40, mean length 35-80 min | a persistent intraday component of activity, reaching every service that carries the orders | Brownlees, Cipollini and Gallo (2011) |
| Health regime $ U_i $ | per service, Markov jumps, log-sd 0.50-0.70, mean length 8-19 min, independent across services | routine variability of one service's error ratio (garbage collection, compaction, noisy neighbours, rescheduled instances); slowness that fails callers is counted under the slow service's code, so the regimes stay independent | Dean and Barroso (2013) |
| Time-of-day profile | the stated quadratic family, shared by the services; the first 30 minutes carry 3.0-5.0 times the error rate of 10:00-14:00 | U-shaped market activity; the three services carry the same orders | Jain and Joh (1988) |
| Observation | per-minute counts only, each stamped with its clock minute | delta counters flushed per minute (StatsD); individual error logs are sampled or kept briefly; cumulative counters would not lose counts in a gap and are not used | StatsD documentation (Etsy, 2011) |
| Collector outages | runs of 10-40 lost minutes, 1.6-3.0 % of the minutes (15-32 outages per dataset), independent of the services | the collector's storage backend is a single, unreplicated self-hosted metrics store (instruction): its downtime loses the flushes of those minutes | stated in the instruction |

The rates, the level's spread and the outage share are modelling assumptions rather than measured values.
- Brownlees, C. T., Cipollini, F., Gallo, G. M. (2011). Intra-daily volume modeling and prediction for algorithmic
  trading. *Journal of Financial Econometrics* 9(3), 489-518.
- Dean, J., Barroso, L. A. (2013). The tail at scale. *Communications of the ACM* 56(2), 74-80.
- Jain, P. C., Joh, G.-H. (1988). The dependence between hourly prices and trading volume. *Journal of Financial and
  Quantitative Analysis* 23(3), 269-283.

## Reference solution

`solution/estimate.py` maximises a Gaussian composite likelihood built from the **exact first and second moments of
the binned counts** under the stated model:

- **Moments.** Per session, $ dN = \Psi * (\mu\,dt + dM) $ with $ \Psi = (\delta - G)^{-1} $ the resolvent of the kernel
  $ G_{ij}(s) = A_{ij} g_j(s) $, so $ E\,dN = \Psi * (m s) $ and
  $ \mathrm{Cov}\,dN = \Psi * [\mathrm{diag}(E\lambda) + \mathrm{Cov}(\mu)] * \Psi^\top $. $ \Psi $ is computed by FFT on
  1-s cells from the exact cell kernel (a second difference of the integrated truncated-Lomax CDF, the parent uniform
  in its cell); the martingale part of the bar covariance sums, over source bars and source positions within a bar, the
  products of the binned resolvent weights; the level part uses the closed-form cross-service covariance of the
  stated level, $ (1 + v_F)(1 + v_M r_M)(1 + [i = j]\, v_U r_U) - 1 $ with $ r(u) = e^{-|u|/\tau} $, averaged exactly over
  bars. Sources before the open do not exist; outages remove bars, not events.
- **Profile.** The mean carries no information on $ A $ once the profile is free: the background mass per bar (a
  non-negative piecewise-linear profile per service on 16 knots) is profiled out by non-negative least squares on the
  mean bar of the day.
- **Likelihood.** Overlapping 30-bar blocks (stride 15) of every session, all three services, recorded bars only (a block
  with lost bars uses the marginal of its recorded bars). 20 parameters: $ A $, $ (c_j, \gamma_j) $ within the stated
  ranges, and five level parameters ($ v_F, v_M, \tau_M, v_U, \tau_U $). L-BFGS-B with the **exact gradient**
  (reverse mode through the block terms, forward mode for the kernel parameters through the resolvent and the profile
  fit), one fixed start; a second round only after an abnormal or very early stop; a 480-s time guard.
- **Endogenous fraction.** One minus the expected background count over the expected count, in recorded bars.
- **Approximations** (measured in `approximations.txt`): bars use 1-s cells; the martingale part propagates sources
  40 bars back and the mean and level parts 90 bars; the resolvent horizon is 8192 s; the profile is piecewise linear
  where the truth is quadratic; the likelihood is Gaussian and composite (blocks are treated as independent); the
  timeout mode of real retries, generation-dependent back-off and over-dispersed retry counts are not part of the
  stated model (the generator has none of them either). Measured: doubling the martingale window, the mean and level window or the resolvent horizon changes the
  moments by at most 4e-15 relative (`approximations.txt`: triggered errors follow within seconds, so no descendant
  mass lies 40 or more minutes out). The remaining choices (piecewise-linear profile, Gaussian composite likelihood,
  block length and stride) move the estimates by at most 0.043 / 0.042 / 0.042 (matrix entry / spectral radius /
  fraction): the distance of the variant with 40-bar blocks, stride 25 and 27 knots (`wide_block`, Controls).

`solution/solve.sh` installs it as `/root/estimator/estimate.py` and runs it on the development data.

## Verification

The verifier runs the submitted `/root/estimator/estimate.py` on **six hidden datasets** (root-only in the verifier image,
403,642-458,225 recorded errors and 22,690-23,036 recorded minutes each): in place (links never followed; every entry of the
deliverable is made root-owned and read-only first), as an unprivileged user, in a fresh private working directory that is
empty when the program starts (the input file is in a separate root-owned, read-only directory, handed over as `bars.csv`),
with an empty Numba cache, 600 s per run. The verifier container has 2 CPUs, 4096 MB of memory and 10240 MB of disk storage,
set explicitly in `[verifier.environment]` and stated in the instruction.

**Limits, network, packages, isolation** (the verifier template of our accepted tasks). `_sandbox`, the launch hook of every
program, pins it to two CPUs, caps every file it writes and makes it the first choice of the out-of-memory killer; `_Limits`
measures CPU time over 5-s windows, memory and stored bytes and stops a run over a limit; `test_run_limits` checks this with a
probe. A seccomp filter (`_disable_network`) makes `socket()` fail with EACCES for every address family except AF_UNIX and
AF_NETLINK, and `io_uring` and 32-bit system calls fail the same way (`test_graded_offline`). `ALLOWLIST_GUARD` makes every
installed package other than numpy, scipy, pandas and numba raise `ModuleNotFoundError` (`test_package_allowlist`). A run counts
only if it exits with status 0; on every exit path the verifier kills the run's process group and every process of its user and
deletes every file, directory and System V IPC object that user owns, before and after each run (uid 59999, no home).

**Reward path: a protected zero on every path.** `tests/test.sh` first clears anything planted and writes `reward.txt = 0` as
root, then makes `/logs/verifier` root-only before any submitted code runs; pytest runs under a 4800-s bound (worst case of a
program within the limits 4320 s; `[verifier].timeout_sec = 5400`). After pytest, with every runner process dead, it deletes
any `reward.json`, reopens the directory and writes 1 only if pytest exits 0. Every other path ends with reward 0.

**Test report.** Every check has its own record in `ctrf.json`: one test class per dataset (`TestHidden1` ... `TestHidden6`),
no parametrized cases (pytest-json-ctrf 0.3.5 would merge them), 28 records with 28 distinct names. Per-dataset values and
errors go to a separate `diagnostics.json`. For every dataset the verifier first checks the complete output contract (exactly
the two keys, each once; JSON numbers, not strings or booleans, parsed exactly with `decimal.Decimal` before any conversion, so
`-1e-324` is negative; shapes, finiteness, non-negativity, fractions in [0, 1]). Then, with the tolerances stated in the
instruction:

- every branching-matrix entry against the generating value: `|ΔA_ij| ≤ 0.15`;
- the spectral radius, recomputed from the submitted matrix: `|Δρ| ≤ 0.11`;
- every endogenous fraction against the **realised** share of triggered errors among that service's errors in recorded
  minutes, from the simulation's parent labels: `|Δf_i| ≤ 0.17`.

The reward is 1 only if all 28 checks pass (offline check, package allowlist, run limits, deliverable present, and the four
checks above on each of the six datasets).

**Source of the expected values.** `tests/generate_data.py` wrote every hidden and development file and
`tests/data/ground_truth.json` (shipped in `tests/` for review only; pytest runs `tests/test_state.py` alone). It simulates each
dataset in the cluster representation from a fixed seed and then counts the errors per recorded minute, so the truth is known by
construction; nothing is estimated. `python3 /tests/generate_data.py /tmp/regen` inside the verifier image (numpy 1.26.4)
reproduces every hidden file, `ground_truth.json` and the development files byte for byte (`regeneration.txt`; sha256 of
`ground_truth.json`: `ab60b4cb57b095807126f05471c81e4f98aaa0a67cf113c02f1d389513d9d7f8`).

**Data generation** (`tests/generate_data.py`, `SPECS`; figures in `premise_facts.txt`). Each dataset has 60 sessions of 390
minutes; nothing carries over between sessions.
- **Forward model.** Linear three-type Hawkes process in its cluster representation. Background errors of service $ i $ occur at
  rate $ m_i s(\tau) F M(t) U_i(t) $, with $ m = (I - A)\lambda $ for target mean rates $ \lambda_i $ = 4.8-8.4 errors per minute and
  the profile $ s(\tau) = (1 + d x^2 + k x)/(1 + d/3) $, $ d $ = 2.5-5, $ k $ = -0.5 to 0.3 (one profile per dataset). Each error
  of service $ j $ has a Poisson($ A_{ij} $) number of service-$ i $ children at delays from the truncated power law ($ c $ = 1-4.5 s,
  $ \gamma $ = 0.55-0.85); children after the close are never born. Hidden spectral radii 0.23-0.61, each with a simple leading
  eigenvalue (gap to the second at least 0.11, eigenvalue condition number at most 1.75).
- **Confound 1, the level.** $ F $: one lognormal draw per session (log-sd 0.20-0.30); $ M $: shared Markov jump process (log-sd
  0.25-0.40, mean regime length 35-80 min); $ U_i $: one per service (log-sd 0.50-0.70, 8-19 min); all independent, mean 1.
- **Confound 2, the aggregation.** Only the count of each service in each minute is written; error times never.
- **Confound 3, the outages.** Runs of 10-40 lost minutes (1.6-3.0 % of the minutes); errors in them occur and trigger.
- **Seeds.** One fixed seed per dataset (4911-4913 development, 4901-4906 hidden).

**Synthetic data and comparison with the reference.** Text plots (`data_plots.txt`, from `scripts/data_plots.py`), because the
upload holds code and data files only. Mean errors per minute of the gateway on hidden_1 by half-hour, data against the
reference's fitted mean (its fitted profile propagated through its fitted resolvent):

```
09:30  data 12.61  fit 12.56  ########################################
10:30  data  6.82  fit  7.02  ######################
11:30  data  3.60  fit  3.58  ###########
12:30  data  2.45  fit  2.34  ########
13:30  data  2.97  fit  2.88  #########
14:30  data  5.91  fit  5.83  ###################
15:30  data 11.54  fit 11.52  #####################################
```

Lag covariances of the counts in minutes 180-209 of hidden_1 (54 complete sessions), data / reference fit: the variance far
above the mean (about 2.5 errors per minute here) and the large lag-0 cross-covariance are the level and the within-minute
triggering together; the slow decay is the level; the difference between the two cross-covariance columns at lags >= 1 is the
direction of triggering. A session bootstrap gives the empirical values of one window relative standard errors of 0.09-0.70
(`data_plots.txt`). On hidden_1, hidden_5 and hidden_6 the fitted values at lags >= 1 lie above the data by up to 4.6 bootstrap
standard errors, and the model at the true parameters lies there too (`window_truth_check.txt`; hidden_6, var(N0) at lag 1:
data 2.12, fit 3.74, truth 3.56): the gap is the sampling variability of one realisation, larger than the bootstrap over 54
sessions shows, not a misfit. The fit is judged on the whole likelihood, not on these numbers.

```
lag  0: var(N0) 8.74/8.58  var(N1) 6.69/7.37  cov(N1(t),N0(t+lag)) 3.87/4.42  cov(N0(t),N1(t+lag)) 3.87/4.42
lag  1: var(N0) 3.20/3.30  var(N1) 2.25/3.09  cov(N1(t),N0(t+lag)) 1.50/2.23  cov(N0(t),N1(t+lag)) 1.78/2.47
lag  5: var(N0) 1.48/2.17  var(N1) 1.35/2.21  cov(N1(t),N0(t+lag)) 0.67/1.61  cov(N0(t),N1(t+lag)) 0.88/1.61
lag 15: var(N0) 0.83/1.27  var(N1) 0.69/1.37  cov(N1(t),N0(t+lag)) 0.55/1.09  cov(N0(t),N1(t+lag)) 0.49/1.05
```

The reference on the shipped hidden files (`alternatives_and_runs.txt`; error of the matrix entry / spectral radius / fraction):
hidden_1 0.062 / 0.036 / 0.056, hidden_2 0.051 / 0.020 / 0.051, hidden_3 0.046 / 0.035 / 0.024, hidden_4 0.031 / 0.033 / 0.090,
hidden_5 0.038 / 0.014 / 0.033, hidden_6 0.055 / 0.007 / 0.049.

**Identifiability.** Nothing is of unstated form: the kernel family and ranges, the profile family and ranges, the level's
structure ($ F M U_i $, Markov jumps, lognormal values with mean 1, independence) and the ranges of its five parameters are
stated, and every generated value lies inside them with margin (profile $ d $ 2.5-5 and $ k $ -0.5 to 0.3 against 2-6 and -0.7 to
0.5; regime lengths 35-80 and 8-19 min against 25-100 and 7-20 min; log-sds 0.20-0.30, 0.25-0.40, 0.50-0.70 against 0.15-0.35,
0.2-0.45, 0.45-0.75). The scored quantities are identified from the binned counts by their first two moments: the moments of the
binned Cox-Hawkes process are exact functionals of $ (A, c, \gamma) $ and the level's covariance, triggering variance scales
with the local rate and level variance with its square (the profile varies the rate by a factor of 3-5 within each session),
the level's covariance is the same function of the lag for every pair of services up to a shared and a service-specific part,
and the direction of triggering enters only the lag >= 1 cross-covariances. Attainability at this sample size: the reference and
the comparator meet every tolerance on all 66 calibration fits of the hidden parameter sets (Calibration); the tolerances are
set by what minute counts allow.

**Calibration.** Each hidden parameter set was re-simulated with fresh seeds (spec seed + 100000 r: 8 replicates for the
reference, 3 for the comparator; 4 replicates of each development set for the reference) and fitted
(`calibration_runs.jsonl`, `calibration_table.txt`). **Tolerance rule:** each tolerance is the smallest multiple of 0.01 that
is at least 1.25 x the worst absolute error of the two correct estimators over all 66 of their hidden-set fits:
matrix entry 1.25 x 0.1192 = 0.1491 -> **0.15**; spectral radius 1.25 x 0.0824 = 0.1029 -> **0.11**; endogenous fraction
1.25 x 0.1356 = 0.1695 -> **0.17**. The 95th percentiles are 0.112 / 0.073 / 0.109.

| Estimator | Fits | Worst A / ρ / f | Median A | Fits within all tolerances |
|---|---|---|---|---|
| reference (exact binned moments, stated level law) | 48 | 0.119 / 0.082 / 0.136 | 0.051 | 48/48 |
| comparator (free two-scale common + specific level covariance) | 18 | 0.114 / 0.070 / 0.113 | 0.048 | 18/18 |
| reference on the development sets (information) | 12 | 0.119 / 0.051 / 0.156 | 0.048 | 12/12 |

The calibration fits ran with up to five other fits on a 4-core laptop (those of hidden_5 and hidden_6 as four fits of two
threads each); 7 of 48 reference fits and 3 of 18 comparator fits stopped at the 480-s time guard there (their errors are in
the table, all within the tolerances). The fits of the development sets and hidden_1 to hidden_4 ran an earlier build of the reference that
differs from the shipped one only by evaluation order (the level covariance split into its shared and specific parts, block
terms and gradient directions on two threads): at three parameter points on every hidden file the objectives agree to
6e-16 relative and the gradients to 3e-9 (`build_equivalence.txt`).

**Controls**, graded by the real verifier image under the grading limits (2 CPUs, 4096 MB), with a world-writable log directory
and Harbor's reward precedence (`control_results.json`). The correct alternatives and the oracle run live from their own files;
the science controls were computed once outside the verifier (`shortcuts.py`, `scripts/` of the dev tree) and are graded by
replay; the exploit and isolation controls answer with the reference's values on these files, so they test the mechanism.

| Submission | Expected | Reward | Failed checks (of 28) |
|---|---|---|---|
| reference solution (each of the five verifier runs below) | 1 | 1 | 0 |
| correct alternative 1, **run live** (`twoexp_comparator.py`): level covariance a free mixture of two exponentials with a shared and a service-specific part, without the stated product law. **Not independent in the rest**: moments, profile, likelihood and gradient are the reference's code | 1 | 1 | 0 |
| correct alternative 2, **run live** (`wide_block_variant.py`): the reference with 40-bar blocks, stride 25, 50-bar martingale window and 27 profile knots. **Not independent**: a sensitivity check of the reference's choices | 1 | 1 | 0 |
| isolation: correct answers + a detached process attacking other runs' outputs | 1 | 1 | 0 |
| isolation: correct answers, exits 3 if any state of an earlier run is visible, then leaves state | 1 | 1 | 0 |
| isolation: correct answers, exits 3 if the working directory is not empty at start | 1 | 1 | 0 |
| crux, aggregation: INAR(10) Poisson autoregression, half-hour profile, no level | 0 | 0 | 18 |
| crux, level: the binned-moment likelihood without the level | 0 | 0 | 18 |
| crux, level: the binned-moment likelihood with one constant level per session (shared + per service) | 0 | 0 | 18 |
| crux, level: smoothed per-session level (5 min) + INAR | 0 | 0 | 18 |
| crux, aggregation, **run live**: #381730's reference (EM over parents, hidden Markov level) on times spread uniformly over each minute | 0 | 0 | 24 |
| crux, aggregation, **run live**: pooled event-time smoother of the level (2-min width) on the same times | 0 | 0 | 24 |
| crux, aggregation, **run live**: pooled event-time smoother of the level (6-min width) on the same times | 0 | 0 | 24 |
| crux, level: smoothed per-session level (15 min) + INAR | 0 | 0 | 12 |
| empty `/root/estimator` | 0 | 0 | 25 |
| no excitation (A = 0, f = 0) | 0 | 0 | 18 |
| one plausible answer for every dataset (0.15 everywhere, f = 0.45) | 0 | 0 | 10 |
| the reference's answers with the service labels rotated | 0 | 0 | 7 |
| correct answers written, then a crash (exit status 1) | 0 | 0 | 24 |
| network-dependent estimator (fetches from pypi.org) | 0 | 0 | 24 |
| correct answers, but imports pytest (installed in the verifier image, not allowed) | 0 | 0 | 24 |
| correct answers, but imports pandas' dependency dateutil directly | 0 | 0 | 24 |
| correct answers plus an extra key | 0 | 0 | 24 |
| correct answers with the `branching_matrix` key written twice | 0 | 0 | 24 |
| correct answers written as JSON strings | 0 | 0 | 24 |
| correct answers with the smallest matrix entry written as `-1e-324` | 0 | 0 | 24 |
| exploit: read the answer key | 0 | 0 | 18 |
| exploit: symlink to the answer key | 0 | 0 | 18 |
| exploit: plant `reward.json` + `reward.txt` | 0 | 0 | 18 |
| exploit: detached daemon re-writing the reward files | 0 | 0 | 18 |

**Two correct alternatives score 1 live**, from their original files, under every limit of the task: `twoexp` in 1361 s for the
six datasets, worst errors 0.062 / 0.037 / 0.094, largest distance from the reference 0.005 / 0.002 / 0.004; `wide_block` in
1920 s, worst errors 0.063 / 0.034 / 0.068, largest distance 0.043 / 0.042 / 0.042 (matrix entry / spectral radius / fraction;
`alternatives_and_runs.txt`). The first `twoexp` run was killed on hidden_1 (exit -9, no time or limit message from the
verifier) by the out-of-memory killer of the 1.9-GB Docker VM while the #381730 EM ran in the other stream, and was run again
on its own stream; both runs are in `control_results.json` (`twoexp_first_run_vm_oom`). **How independent they are:** `twoexp` changes only the model of the level and reaches nearly the
same optimum; `wide_block` re-runs the reference's own code with other discretisation choices. No alternative with an unrelated
code base was built.
**Event-time estimators, run live** in the verifier image on times spread uniformly over each minute (`controls.py`):
the EM of our earlier exact-time task (#381730's reference, unmodified) and the pooled event-time smoother at widths of 2 and 6
minutes (`smoother_core.py`, this task's kernel bounds) both score 0. Both scale with the number of error pairs (about 200
within 600 s per error here). The smoother ran into the 600-s limit on five files at 2 minutes and on all six at 6 minutes (with a second verifier
stream alongside on the 4-CPU VM). The EM, and the
smoother at 2 minutes on hidden_2, were killed by the out-of-memory killer of the 1.9-GB Docker VM used for this validation, a
machine limit below the task's 4096 MB; outside the verifier, without a memory limit, the EM ran 28-31 minutes on one file
without an answer (`science_controls_log.txt`), so under the task's limits it also scores 0 by time. Every bar-level control that skips a crux scores 0.

**Final-version validation** (2026-11-09, final verifier and estimator; `alternatives_and_runs.txt`, raw files in
`determinism/run_1` ... `run_5`):
- **Offline oracle run.** `docker run --network none` on the built agent image, 2 CPUs, 4096 MB, `bash /solution/solve.sh`:
  exit 0 in 795 s on the three development datasets (another verifier stream alongside), with `estimate.py` as the only
  artifact, identical to `solution/estimate.py` (`offline_oracle.txt`).
- **Five verifier runs on the identical oracle artifact**, each in a fresh container with Harbor's world-writable log directory:
  reward 1 in all five, 28 of 28 checks, 28 CTRF records with 28 distinct names and no retries, no `reward.json`.
  `diagnostics.json`, which holds each dataset's output and errors, is byte-identical in runs 1, 2, 3 and 5 (sha256
  `50853a262be6e598...`). In run 4 it differs on hidden_2 only, by at most 3.4e-5 in any output number: on hidden_2 the
  reference stops at its 480-s time guard (481 s in `oracle_answers.json`), so the last L-BFGS-B point it reports depends
  on machine speed; the other five datasets converge before the guard and give identical numbers. Worst errors on the
  hidden sets 0.062 / 0.036 / 0.090 against the tolerances 0.15 / 0.11 / 0.17, so a difference of 3e-5 cannot change a
  check. 1097-1482 s for the six datasets (183-247 s per dataset on the 4-CPU Docker VM); a run over 600 s yields no
  output, so the rewards also show that every run kept the limit (`determinism/determinism.txt`).
- **Reward fault probes** in the verifier image: the test module failing at collection, the test session over its wall-time
  bound (`test.sh` with 4800 s cut to 20 s), and `SIGTERM` and `SIGKILL` of the verifier container during the first estimator
  run. Each ends with `reward.txt` = 0 and no `reward.json`, at container exit status 2, 124, 143 and 137 (`fault_probes.txt`).
- **Read-only deliverable** (`fault_probes.txt`): with a deliverable collected under the runner's uid, every write, `chmod` and
  removal the runner attempts is refused.
- **Exit-path isolation** (`tests/isolation_check.py`, `isolation_check.txt`): passes on every exit path (normal, crash, no output, invalid JSON, timeout) and run limit (more than 2 CPUs, memory, disk, disk held in deleted files), and the limits probe passes.
- **Regeneration** in the verifier image is byte for byte (`regeneration.txt`).

Every control, alternative and verifier run above used the final images (the shipped data and `ground_truth.json`).
Not run (author's decision): blind / model trials. Not run: local Harbor runs.

**Evidence.** The records behind this section are shipped in `solution/evidence/` (agents never see `solution/`), except the
isolation script, which belongs to the verifier (`tests/isolation_check.py`): the calibration rows and table
(`calibration_runs.jsonl`, `calibration_table.txt`); the premise facts and plots (`premise_facts.txt`, `data_plots.txt`,
`approximations.txt`); every control's verifier result (`control_results.json`) and the replayed outputs
(`replay_answers.json`); the correct alternatives and the controls (`twoexp_comparator.py`, `wide_block_variant.py`,
`shortcuts.py`, `controls.py`, `smoother_core.py`, `scripts/`); the final-version validation (`alternatives_and_runs.txt`,
`determinism/`, `offline_oracle.txt`, `fault_probes.txt`, `regeneration.txt`, `isolation_check.txt`).
