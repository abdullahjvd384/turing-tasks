# Calibration v4 (6 replicates x 6 hidden parameter sets, fresh seeds)

Each fit is scored like a hidden survey: zero-point, slope and the four scatter quantiles (10th and 90th percentiles at η = 2.3 and 2.7) against the generating values. "Worst quantile error" is the largest of the four absolute errors over all fits; "smallest" is the best fit's largest quantile error.

Tolerances: zero_point 0.04 mag, slope 0.26 mag/dex, scatter quantiles 0.11 mag.

Rule: zero_point: reference worst 0.0318 x 1.25 = 0.0398; mix_alt worst 0.0358; max = 0.0398 -> smallest multiple of 0.005 at or above it = 0.04
Rule: slope: reference worst 0.2008 x 1.25 = 0.2511; mix_alt worst 0.2027; max = 0.2511 -> smallest multiple of 0.01 at or above it = 0.26
Rule: scatter quantiles: reference worst 0.0878 x 1.25 = 0.1098; mix_alt worst 0.0586; max = 0.1098 -> smallest multiple of 0.005 at or above it = 0.11

| Estimator | Has the width-dependent shape | Fits | Worst \|Δa\| | Worst \|Δb\| | Worst quantile error | Surveys passed | All six passed, same replicate | Same, zero-point and slope only |
|---|---|---|---|---|---|---|---|---|
| reference (two-population zero-mean scatter with width-dependent fraction, flexible width function, r² distance prior) (`reference`) | yes | 36 | 0.0318 | 0.2008 | 0.0878 (smallest 0.0073) | 100% | 6/6 | 6/6 |
| positive variant: other knots, separate scale for the second population (`mix_alt`) | yes | 36 | 0.0358 | 0.2027 | 0.0586 (smallest 0.0065) | 100% | 6/6 | 6/6 |
| one normal scatter with width-dependent spread (fixed shape) (`fixed_shape`) | no | 36 | 0.0631 | 0.4256 | 0.3600 (smallest 0.1325) | 0% | 0/6 | 0/6 |
| one normal scatter with constant spread (`const_scatter`) | no | 36 | 0.0802 | 0.7045 | 0.2517 (smallest 0.1368) | 0% | 0/6 | 0/6 |
| width-dependent two-population scatter, cz taken as the exact distance (`mix_cz_exact`) | yes | 36 | 0.0275 | 0.1798 | 0.0699 (smallest 0.0107) | 100% | 6/6 | 6/6 |
| fixed-shape scatter + cz taken as the exact distance (`fixed_cz_exact`) | no | 36 | 0.0571 | 0.3942 | 0.3427 (smallest 0.1237) | 0% | 0/6 | 0/6 |
| fixed-shape scatter + normal width function + log-linear spread + symmetric distance errors (`typical_careful`) | no | 36 | 0.0388 | 0.3021 | 0.2901 (smallest 0.1306) | 0% | 0/6 | 4/6 |
| two-population scatter with a constant fraction (skewed, shape independent of width) (`const_mix`) | no | 36 | 0.0651 | 1.1637 | 0.2491 (smallest 0.0668) | 11% | 0/6 | 0/6 |
| constant-fraction two-population scatter + normal width function + log-linear spread + symmetric distance errors (`const_mix_careless`) | no | 36 | 0.1204 | 1.2863 | 0.2685 (smallest 0.0875) | 0% | 0/6 | 0/6 |
| reference zero-point and slope + raw percentiles of the observed residuals (`observed_quantiles`) | no | 36 | 0.0318 | 0.2008 | 0.9291 (smallest 0.5921) | 0% | 0/6 | 6/6 |
