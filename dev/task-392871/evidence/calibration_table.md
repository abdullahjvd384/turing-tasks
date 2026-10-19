Tolerances 0.20 (median) / 0.60 (q95) days. Rule: each tolerance is the smallest multiple of 0.05 that is at least 1.2 x the largest of (a) the reference's worst absolute error over its 51 calibration fits, (b) the structurally independent method's worst absolute error over its 51 fits and (c) the largest quantile gap the stated model leaves unidentified. Median: 1.2 x max(0.135, 0.136, 0.155) = 0.186 -> 0.20; 95th percentile: 1.2 x max(0.280, 0.471, 0.329) = 0.565 -> 0.60.

| Estimator | Fits | Worst median error | Worst q95 error | Claim files passed | All six passed, same replicate |
|---|---|---|---|---|---|
| reference (BIC-selected stay-position factors, lognormal-mixture sieve) | 51 | -0.13 | -0.28 | 100% | **100%** (10/10) |
| informational, deliberately coarsened numerics (16-component sieve, half-day lattice, 7-day knots): biased on hidden_4 in every replicate, not a correct method at this precision | 51 | -0.80 | -0.80 | 88% | **50%** (5/10) |
| structurally independent correct method: separately written likelihood and claim-delay EM (not the reference code), smoothed-histogram latency density instead of the lognormal-mixture sieve, BIC selection | 51 | +0.14 | -0.47 | 100% | **100%** (10/10) |
| portal start ignored: claim day <= T only (the one-sided double-truncation template) | 16 | -0.09 | +0.18 | 100% | **100%** (4/4) |
| claim delay ignored: truncation on the failure day (the single-truncation default) | 16 | -0.25 | -0.66 | 88% | **50%** (2/4) |
| free factors for the first and last three days, no selection | 16 | -0.19 | -0.38 | 100% | **100%** (4/4) |
| informational variant: smooth position profile over the first and last seven days | 16 | -0.21 | -0.33 | 94% | **75%** (3/4) |
| relative risk ignored (risk follows the exposure intensity only) | 16 | -0.96 | -0.68 | 50% | **0%** (0/4) |
| one fitted claim curve for window weights and truncation (exposure-window method) | 16 | +1.78 | +1.96 | 0% | **0%** (0/4) |
| truncation ignored, uniform within the stay, lognormal | 16 | +1.78 | +1.78 | 0% | **0%** (0/4) |
| uniform within the stay, truncation handled, lognormal (Reich et al. 2009) | 16 | +2.01 | +3.20 | 0% | **0%** (0/4) |
| correct position factors and exposure intensity, lognormal latency | 16 | -0.73 | +0.59 | 44% | **0%** (0/4) |
| correct position factors, best of lognormal / gamma / Weibull / log-logistic | 16 | +0.79 | +0.67 | 56% | **0%** (0/4) |
