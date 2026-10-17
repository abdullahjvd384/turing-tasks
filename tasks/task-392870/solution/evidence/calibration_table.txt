Tolerances 0.20 (median) / 0.40 (q95) days. Rule: each tolerance is the larger of (a) the smallest multiple of 0.05 that is at least 1.2 x the reference's worst absolute error over its 60 calibration fits (1.2 x 0.160 = 0.192 -> 0.20; 1.2 x 0.329 = 0.395 -> 0.40) and (b) the smallest multiple of 0.05 above the largest quantile gap the stated model leaves unidentified (0.168 -> 0.20; 0.367 -> 0.40): median 0.20, q95 0.40.

| Estimator | Fits | Worst median error | Worst q95 error | Ticket files passed | All six passed, same replicate |
|---|---|---|---|---|---|
| reference (BIC-selected stay-position factors, lognormal-mixture sieve) | 60 | +0.16 | -0.33 | 100% | **100%** (10/10) |
| informational: coarser sieve, half-day lattice, 7-day knots, BIC selection | 60 | +0.22 | -0.45 | 95% | **80%** (8/10) |
| variant: smoothed-histogram dormancy density, BIC selection | 60 | +0.15 | -0.28 | 100% | **100%** (10/10) |
| export rule ignored: truncation on the activation day (the single-truncation default) | 24 | -0.36 | -1.12 | 33% | **0%** (0/4) |
| free factors for the first and last three days, no selection | 24 | -0.66 | -0.82 | 88% | **50%** (2/4) |
| smooth position profile over the first and last seven days | 24 | -0.42 | -0.39 | 71% | **0%** (0/4) |
| relative risk ignored (risk follows the attack intensity only) | 24 | +0.96 | +0.76 | 17% | **0%** (0/4) |
| one fitted ticket curve for window weights and truncation (exposure-window method) | 24 | +2.74 | +2.31 | 0% | **0%** (0/4) |
| truncation ignored, uniform within the stay, lognormal | 24 | +2.00 | +3.00 | 12% | **0%** (0/4) |
| uniform within the stay, truncation handled, lognormal (Reich et al. 2009) | 24 | +3.41 | +6.93 | 0% | **0%** (0/4) |
| correct position factors and attack intensity, lognormal dormancy | 24 | -0.65 | +1.75 | 17% | **0%** (0/4) |
| correct position factors, best of lognormal / gamma / Weibull / log-logistic | 24 | -0.65 | -1.00 | 54% | **0%** (0/4) |
