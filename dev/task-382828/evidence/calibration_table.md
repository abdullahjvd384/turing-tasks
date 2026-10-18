reference fits: 60
Tolerances 0.25 (median) / 0.40 (q95) days. Rule: each tolerance is the larger of (a) the smallest multiple of 0.05 that is at least 1.2 x the reference's worst absolute error over its 60 calibration fits (1.2 x 0.202 = 0.243 -> 0.25; 1.2 x 0.255 = 0.305 -> 0.35) and (b) the smallest multiple of 0.05 above the largest quantile gap the stated model leaves unidentified (0.168 -> 0.20; 0.367 -> 0.40): median 0.25, q95 0.40.

| Estimator | Fits | Worst median error | Worst q95 error | Report files passed | All six passed, same replicate |
|---|---|---|---|---|---|
| reference (BIC-selected stay-position factors, lognormal-mixture sieve) | 60 | +0.20 | -0.25 | 100% | **100%** (10/10) |
| structurally independent correct method: separately written likelihood and report-delay EM (not the reference code), smoothed-histogram latency density instead of the lognormal-mixture sieve, BIC selection | 6 | -0.13 | -0.22 | 100% | **100%** (1/1) |
