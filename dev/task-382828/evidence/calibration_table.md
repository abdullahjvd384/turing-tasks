Tolerances 0.30 (median) / 0.50 (q95) days. Rule: each tolerance is the smallest multiple of 0.05 that is at least 1.2 x the largest of (a) the reference's worst absolute error over its 30 calibration fits, (b) the structurally independent method's worst absolute error over its 6 fits and (c) the largest quantile gap the stated model leaves unidentified. Median: 1.2 x max(0.248, 0.160, 0.188) = 0.298 -> 0.30; 95th percentile: 1.2 x max(0.228, 0.197, 0.395) = 0.474 -> 0.50.

| Estimator | Fits | Worst median error | Worst q95 error | Report files passed | All six passed, same replicate |
|---|---|---|---|---|---|
| reference (irrigation-time exposure, free six-day arrival and dispatch profile, lognormal-mixture sieve) | 30 | -0.25 | -0.23 | 100% | **100%** (5/5) |
| structurally independent correct method: separately written likelihood and report-delay EM (not the reference code), smoothed-histogram latency density instead of the lognormal-mixture sieve, BIC choice between no profile and the full six-day profile | 6 | -0.16 | -0.20 | 100% | **100%** (1/1) |
