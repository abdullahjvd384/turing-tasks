# Calibration v5 (6 replicates x 6 hidden parameter sets, fresh seeds)

Each fit is scored like a hidden survey: zero-point, slope and the six scatter quantiles (10th and 90th percentiles at η = 2.35, 2.55 and 2.75) against the generating values. "Worst quantile error" is the largest of the six absolute errors over all fits; "smallest" is the best fit's largest quantile error.

Tolerances: zero_point 0.03 mag, slope 0.13 mag/dex, scatter quantiles 0.15 mag.

Rule: zero_point: reference worst 0.0208 x 1.25 = 0.0260; mix_alt worst 0.0190; max = 0.0260 -> smallest multiple of 0.005 at or above it = 0.03
Rule: slope: reference worst 0.1039 x 1.25 = 0.1298; mix_alt worst 0.0937; max = 0.1298 -> smallest multiple of 0.01 at or above it = 0.13
Rule: scatter quantiles: reference worst 0.1181 x 1.25 = 0.1476; mix_alt worst 0.1057; max = 0.1476 -> smallest multiple of 0.005 at or above it = 0.15

| Estimator | Resolves the shape along the whole axis | Fits | Worst \|Δa\| | Worst \|Δb\| | Worst quantile error | Surveys passed | All six passed, same replicate | Same, zero-point and slope only |
|---|---|---|---|---|---|---|---|---|
| reference: two-population zero-mean scatter, fraction a free function of line width (17 knots, 0.05 dex), flexible width function, r² distance prior (`reference`) | yes | 36 | 0.0208 | 0.1039 | 0.1181 (smallest 0.0092) | 100% | 6/6 | 6/6 |
| positive variant: 14 knots 0.06 dex apart (shifted), separate scale for the second population, other spread and width-function knots (`mix_alt`) | yes | 36 | 0.0190 | 0.0937 | 0.1057 (smallest 0.0124) | 100% | 6/6 | 6/6 |
