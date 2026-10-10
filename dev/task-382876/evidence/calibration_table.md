| Estimator | Fits | Median error: median / worst | q95 error: median / worst | Line lists passed | All six passed, same replicate |
|---|---|---|---|---|---|
| reference (flexible curve + lognormal-mixture sieve, joint likelihood) | 120 | -0.01 / -0.19 | -0.03 / +0.92 | 100% | **100%** (20/20) |
| variant: coarser sieve (16 components, half-day lattice, 7-day knots) | 120 | -0.00 / +0.22 | +0.05 / +1.06 | 99% | **95%** (19/20) |
| variant: smoothed-histogram incubation density | 120 | -0.01 / -0.21 | -0.05 / -0.84 | 100% | **100%** (20/20) |
| truncation ignored (lognormal, uniform in window) | 120 | -0.51 / -0.74 | -1.22 / -3.10 | 0% | **0%** (0/20) |
| uniform in window + truncation, lognormal (Reich 2009 / coarseDataTools) | 120 | +0.28 / +0.84 | +0.72 / +2.46 | 12% | **0%** (0/20) |
| uniform in window + truncation, flexible density | 120 | +0.32 / +0.75 | +0.39 / +1.31 | 33% | **0%** (0/20) |
| one exponential growth rate + flexible density | 120 | +0.03 / +0.55 | +0.04 / +1.71 | 72% | **0%** (0/20) |
| flexible curve + lognormal | 120 | -0.01 / -0.52 | -0.06 / +1.82 | 56% | **0%** (0/20) |
| flexible curve + best of lognormal / gamma / Weibull / log-logistic | 120 | +0.03 / +0.35 | -0.15 / -1.71 | 77% | **0%** (0/20) |
| reference method on windows of at most 2 days only | 120 | -0.08 / -1.05 | -0.21 / -3.52 | 57% | **0%** (0/20) |

reference fit time in-process: median 15.9 s, max 42.9 s
