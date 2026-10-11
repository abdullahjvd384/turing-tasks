# Calibration v2 (6 replicates x 6 hidden parameter sets, fresh seeds)

Tolerances: zero_point 0.03 mag, slope 0.20 mag/dex.

| Estimator | Fits | Worst \|Δa\| / \|Δb\| | Median Δb | Surveys passed | All six passed, same replicate |
|---|---|---|---|---|---|
| reference (two-population zero-mean scatter, flexible width function, r² distance prior) | 36 | 0.024 / 0.144 | +0.028 | 100% | 6/6 |
| variant: other knots, separate scale for the second population | 36 | 0.025 / 0.197 | +0.038 | 100% | 6/6 |
| one normal scatter with width-dependent spread (fixed shape) | 36 | 0.033 / 0.291 | +0.150 | 78% | 1/6 |
| one normal scatter with constant spread | 36 | 0.062 / 0.820 | +0.414 | 28% | 0/6 |
| normal width function + log-linear spread + symmetric distance errors | 36 | 0.059 / 0.288 | -0.011 | 58% | 0/6 |
| two-population scatter, cz taken as the exact distance | 36 | 0.025 / 0.136 | -0.026 | 100% | 6/6 |
| fixed-shape scatter, cz taken as the exact distance | 36 | 0.018 / 0.207 | +0.092 | 97% | 5/6 |
