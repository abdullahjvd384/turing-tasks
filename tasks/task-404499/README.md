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
   onset $ c \in [1, 5] $ s: XX-XX % of the triggered errors fall in their parent's minute (`premise_facts.txt`). Inside
   a minute the order of events, and hence the direction of triggering, is gone; within-minute triggering shows only as
   **extra variance and lag-0 covariance of the counts**, which is exactly where the hidden level also puts its
   variance. What still separates them is second order: triggering adds variance proportional to the local rate, the
   level adds variance proportional to its square, and the time-of-day profile moves the rate by a factor of 3-5 in
   every session; the direction of cross-excitation survives only in the **asymmetry of the cross-covariances at lags
   of one minute or more** (the kernel's tail).
   - **Bin-level autoregressions** (INAR(p) / Poisson autoregression of each count on lagged counts, Kirchner 2016,
     2017) cannot use lag 0 and read the level as excitation: XX-XX error in the matrix (Controls).
   - **Spreading each minute's errors uniformly over the minute and running a continuous-time Hawkes estimator** (the
     reference of our earlier task on exact times, an EM with the level integrated out) splits same-minute pairs between
     both directions: XX.
   - The consistent approach is the exact law of the binned counts: their first and second moments are exact
     functionals of the resolvent of the kernel, binned exactly, inside a likelihood (here a Gaussian composite
     likelihood; Cheysson & Lang 2022 for the stationary case without a level).
2. **A hidden three-factor activity level with shared parts.** The background is a profile times
   $ L_i = F \, M(t) \, U_i(t) $: a day factor and a traffic regime shared by the three services (they carry the same
   orders) and a health regime per service. The shared factors put a large **symmetric** covariance on every pair of
   services at every lag (lag-0 cross-covariance XX % of the variance on hidden_X), which a model without them reads as
   mutual excitation; the health regimes (mean length 8-19 minutes) are persistent within the kernel's 10-minute tail.
   - Without the level (the binned-moment likelihood itself, level removed): XX.
   - One constant level per session and service (a random effect): XX.
   - A smoothed level (pooled smoother at 5 and 15 minutes, then autoregression): XX.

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

PREMISE_TABLE_PLACEHOLDER

## Reference solution

`solution/estimate.py` maximises a Gaussian composite likelihood built from the **exact first and second moments of
the binned counts** under the stated model:

- **Moments.** Per session, $ dN = \Psi * (\mu\,dt + dM) $ with $ \Psi = (\delta - G)^{-1} $ the resolvent of the kernel
  $ G_{ij}(s) = A_{ij} g_j(s) $, so $ E\,dN = \Psi * (m s) $ and
  $ \mathrm{Cov}\,dN = \Psi * [\mathrm{diag}(E\lambda) + \mathrm{Cov}(\mu)] * \Psi^\top $. $ \Psi $ is computed by FFT on
  1-s cells from the exact cell kernel (a second difference of the integrated truncated-Lomax CDF, the parent uniform
  in its cell); the martingale part of the bar covariance sums, over source bars and source positions within a bar, the
  products of the binned resolvent weights; the level part uses the closed-form cross-service covariance of the
  stated level, $ (1 + v_F)(1 + v_M r_M)(1 + [i = j]\, v_U r_U) - 1 $ with $ r(u) = e^{-|u|/	au} $, averaged exactly over
  bars. Sources before the open do not exist; outages remove bars, not events.
- **Profile.** The mean carries no information on $ A $ once the profile is free: the background mass per bar (a
  non-negative piecewise-linear profile per service on 16 knots) is profiled out by non-negative least squares on the
  mean bar of the day.
- **Likelihood.** Overlapping 30-bar blocks (stride 15) of every session, all three services, recorded bars only (a block
  with lost bars uses the marginal of its recorded bars). 20 parameters: $ A $, $ (c_j, \gamma_j) $ within the stated
  ranges, and five level parameters ($ v_F, v_M, 	au_M, v_U, 	au_U $). L-BFGS-B with the **exact gradient**
  (reverse mode through the block terms, forward mode for the kernel parameters through the resolvent and the profile
  fit), one fixed start; a second round only after an abnormal or very early stop; a 480-s time guard.
- **Endogenous fraction.** One minus the expected background count over the expected count, in recorded bars.
- **Approximations** (measured in `approximations.txt`): bars use 1-s cells; the martingale part propagates sources
  40 bars back and the mean and level parts 90 bars; the resolvent horizon is 8192 s; the profile is piecewise linear
  where the truth is quadratic; the likelihood is Gaussian and composite (blocks are treated as independent); the
  timeout mode of real retries, generation-dependent back-off and over-dispersed retry counts are not part of the
  stated model (the generator has none of them either). APPROX_PLACEHOLDER

`solution/solve.sh` installs it as `/root/estimator/estimate.py` and runs it on the development data.

## Verification

VERIFICATION_PLACEHOLDER
