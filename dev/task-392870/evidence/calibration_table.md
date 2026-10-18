Tolerances 0.25 (median) / 0.40 (q95) days. Rule: each tolerance is the larger of (a) the smallest multiple of 0.05 that is at least 1.2 x the reference's worst absolute error over its 60 calibration fits (1.2 x 0.170 = 0.204 -> 0.25; 1.2 x 0.333 = 0.400 -> 0.40) and (b) the smallest multiple of 0.05 above the largest quantile gap the stated model leaves unidentified (0.168 -> 0.20; 0.367 -> 0.40): median 0.25, q95 0.40.

| Estimator | Fits | Worst median error | Worst q95 error | Ticket files passed | All six passed, same replicate |
|---|---|---|---|---|---|
| reference (BIC-selected stay-position factors, lognormal-mixture sieve) | 60 | +0.17 | -0.33 | 100% | **100%** (10/10) |
| structurally independent correct method: separately written likelihood engine (not the reference code), smoothed-histogram dormancy density instead of the lognormal-mixture sieve, BIC selection | 24 | +0.16 | +0.30 | 100% | **100%** (4/4) |
| reporting routes ignored: one ticket-delay distribution for all devices (the v1 reference) | 24 | -0.29 | -1.07 | 58% | **0%** (0/4) |
| per-route delay distributions, but each device's own observed route used for every possible activation day | 24 | -0.26 | -1.02 | 58% | **0%** (0/4) |
| export rule ignored: truncation on the activation day (the single-truncation default) | 24 | +0.59 | -1.75 | 33% | **0%** (0/4) |
| relative risk ignored (risk follows the attack intensity only) | 24 | +0.99 | +0.96 | 17% | **0%** (0/4) |
| one fitted ticket curve for window weights and truncation (exposure-window method) | 24 | +2.55 | +2.00 | 0% | **0%** (0/4) |
| truncation ignored, uniform within the stay, lognormal | 24 | +1.61 | +2.30 | 0% | **0%** (0/4) |
| uniform within the stay, truncation handled, lognormal (Reich et al. 2009) | 24 | +4.29 | +8.25 | 0% | **0%** (0/4) |
| correct position factors and attack intensity, lognormal dormancy | 24 | -0.66 | +2.23 | 12% | **0%** (0/4) |
