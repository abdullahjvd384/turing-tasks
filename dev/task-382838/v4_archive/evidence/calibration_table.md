Tolerances 0.15 (median) / 0.40 (q95) days. Rule: each tolerance is the larger of (a) the smallest multiple of 0.05 that is at least 1.2 x the reference's worst absolute error over its 18 calibration fits (1.2 x 0.084 = 0.101 -> 0.15; 1.2 x 0.158 = 0.189 -> 0.20) and (b) the smallest multiple of 0.05 above the largest quantile gap the stated model leaves unidentified (0.133 -> 0.15; 0.367 -> 0.40): median 0.15, q95 0.40.

| Estimator | Fits | Worst median error | Worst q95 error | Report files passed | All six passed, same replicate |
|---|---|---|---|---|---|
| reference (BIC-selected stay-position factors, lognormal-mixture sieve) | 18 | +0.08 | -0.16 | 100% | **100%** (3/3) |
| structurally independent correct method: separately written likelihood engine (not the reference code), smoothed-histogram latency density instead of the lognormal-mixture sieve, BIC selection | 18 | +0.10 | +0.17 | 100% | **100%** (3/3) |
