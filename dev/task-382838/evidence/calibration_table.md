Tolerances 0.20 (median) / 0.40 (q95) days. Rule: each tolerance is the larger of (a) the smallest multiple of 0.05 that is at least 1.2 x the reference's worst absolute error over its 60 calibration fits (1.2 x 0.148 = 0.178 -> 0.20; 1.2 x 0.278 = 0.334 -> 0.35) and (b) the smallest multiple of 0.05 above the largest quantile gap the stated model leaves unidentified (0.168 -> 0.20; 0.367 -> 0.40): median 0.20, q95 0.40.

| Estimator | Fits | Worst median error | Worst q95 error | Report files passed | All six passed, same replicate |
|---|---|---|---|---|---|
| reference (BIC-selected stay-position factors, lognormal-mixture sieve) | 60 | +0.15 | +0.28 | 100% | **100%** (10/10) |
| variant: coarser sieve, half-day lattice, 7-day knots, BIC selection | 60 | +0.19 | +0.41 | 98% | **90%** (9/10) |
| variant: smoothed-histogram latency density, BIC selection | 60 | -0.12 | -0.25 | 100% | **100%** (10/10) |
| free factors for the first and last three days, no selection | 24 | +0.80 | +0.64 | 79% | **50%** (2/4) |
| smooth position profile over the first and last seven days | 24 | -0.42 | +0.35 | 67% | **0%** (0/4) |
| relative risk ignored (risk follows the contamination intensity only) | 24 | +0.94 | +0.75 | 17% | **0%** (0/4) |
| one fitted report curve for window weights and truncation (exposure-window method) | 24 | +2.86 | +2.71 | 0% | **0%** (0/4) |
| truncation ignored, uniform within the stay, lognormal | 24 | +2.49 | +3.80 | 29% | **0%** (0/4) |
| uniform within the stay, truncation handled, lognormal (Reich et al. 2009) | 24 | +2.88 | +5.40 | 12% | **0%** (0/4) |
| correct position factors and contamination intensity, lognormal latency | 24 | +0.65 | +1.36 | 17% | **0%** (0/4) |
| correct position factors, best of lognormal / gamma / Weibull / log-logistic | 24 | -0.65 | -0.88 | 58% | **0%** (0/4) |
