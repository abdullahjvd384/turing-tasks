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
