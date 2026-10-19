Tolerances 0.20 (median) / 0.55 (q95) days. Rule: each tolerance is the larger of (a) the smallest multiple of 0.05 that is at least 1.2 x the reference's worst absolute error over its 30 calibration fits (1.2 x 0.164 = 0.197 -> 0.20; 1.2 x 0.433 = 0.520 -> 0.55) and (b) the smallest multiple of 0.05 above the largest quantile gap the stated model leaves unidentified (0.168 -> 0.20; 0.367 -> 0.40): median 0.20, q95 0.55.

| Estimator | Fits | Worst median error | Worst q95 error | Report files passed | All six passed, same replicate |
|---|---|---|---|---|---|
| reference (BIC-selected stay-position factors, lognormal-mixture sieve) | 30 | +0.16 | +0.43 | 100% | **100%** (5/5) |
| structurally independent correct method: separately written likelihood engine (not the reference code), smoothed-histogram latency density instead of the lognormal-mixture sieve, BIC selection | 30 | +0.19 | +0.47 | 100% | **100%** (5/5) |
