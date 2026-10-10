# incubation-period-truncated-linelist

Write an estimator that recovers the median and 95th percentile of an emerging infection's incubation-period distribution from right-truncated outbreak line lists with interval-censored exposure windows and day-level onsets, graded on hidden line lists.

## Difficulty

The incubation period sets quarantine and contact-tracing policy, and in an emerging outbreak it is
estimated from a line list that is still filling up. Each case has an exposure window (first and
last possible day of infection) and an onset day, and a case is listed only if its onset falls on
or before the study end day $T$. The deliverable is an estimator of the median and the 95th
percentile, graded on six unseen line lists.

The inclusion rule, the day conventions, the 21-day maximum and the fact that windows were
recorded independently of where in them the infection fell are all stated. Two things are not:
the **epidemic curve** and the **family of the incubation distribution**. The crux has three
layers, and each defeats a standard, published approach:

1. **Right truncation.** Long incubations of recent infections are missing. The textbook doubly
   interval-censored fit that ignores this (the early COVID-19 traveller analyses) reads the
   median TBD days and the 95th percentile up to TBD days short.
2. **The epidemic curve inside the window.** Because windows are coarsened at random, a case's
   infection time given its window follows the *epidemic curve* on that window, not a uniform
   distribution. The field default (Reich et al. 2009, the `coarseDataTools` package used by
   Lauer et al. 2020: uniform within the window, with the truncation correction) therefore
   places infections too early while the outbreak grows and the curve also enters the
   truncation normaliser. With windows of up to three weeks this biases the median by up to
   TBD days. Assuming one exponential growth rate (Linton et al. 2020) fails when the growth
   rate changes, for example under control measures.
3. **The upper tail is mostly extrapolation.** Under truncation the 95th percentile is seen only
   through the minority of cases infected long before $T$, so a parametric fit decides it by its
   family: a lognormal fitted to Weibull-shaped data overshoots by TBD days, and picking the
   best of the four textbook families (lognormal, gamma, Weibull, log-logistic) still misses a
   two-component incubation distribution by TBD days.

Only an analysis that estimates the epidemic curve jointly with a flexible incubation density
inside the truncated, doubly censored likelihood passes all six line lists. Every flawed fit runs
without complaint and gives a plausible answer, and an agent's check on its own simulations
passes whenever the simulation encodes the same assumption (uniform exposures, a lognormal
incubation). The structure is discoverable from the data: case counts grow over calendar time,
so infections cannot be uniform inside wide windows; restricting to narrow windows (which is
unbiased) and comparing exposes the drift; and narrow-window cases show the shape of the delay
distribution. Such restriction alone is too imprecise to pass. The data are synthetic, so the
truth is known exactly. This is work for infectious-disease epidemiologists and biostatisticians
who estimate epidemiological delay distributions.

## Reference solution

`solution/estimate.py` maximises a penalised joint likelihood of the epidemic curve and the
incubation distribution:

- **Likelihood.** For case $i$ the contribution is
  $\int_{L_i}^{R_i+1} h(e)\,[F(O_i+1-e)-F(O_i-e)]\,de$, and the product over cases is divided by
  $\left(\int_0^{T+1} h(e)\,F(T+1-e)\,de\right)^n$, the probability that an infection is listed.
  The windows drop out because they are coarsened at random.
- **Epidemic curve.** $\log h$ is piecewise linear with knots every 5 days and a penalty on its
  second differences.
- **Incubation density.** A mixture of 24 lognormal components at fixed log-locations between
  0.5 and 24 days, each truncated to the stated 21-day maximum, with free weights and a penalty
  on the third differences of the log-weights, so its unpenalised shape is lognormal-like and
  the far tail is never extrapolated as a power law. It is started from a lognormal fit.
- **Integration.** Midpoint rule on a quarter-day lattice. On this lattice every CDF argument
  falls on the same grid, so one evaluation of $F$ serves the whole likelihood. Analytic
  gradients and L-BFGS-B are used. The quantiles are read from the fitted $F$.

It takes TBD s per line list at the grading limits. `solution/solve.sh` installs it as
`/root/estimator/estimate.py` and runs it on the development data.

## Verification

TBD
