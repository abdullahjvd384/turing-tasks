correct-estimator worst errors over 36 fits: A 0.0794, |rho| 0.1207, f 0.1191
rule (smallest multiple of 0.01 >= 1.25 x worst): TOL_A 0.10 (1.25 x 0.0794 = 0.0993), TOL_RHO 0.16 (1.25 x 0.1207 = 0.1509), TOL_F 0.15 (1.25 x 0.1191 = 0.1489)

| Estimator | Fits | Worst A / abs(rho) / f | Datasets passed | All six passed, same replicate |
|---|---|---|---|---|
| oracle | 18 | 0.078 / 0.102 / 0.096 | 18/18 | 3/3 |
| mmpp | 18 | 0.079 / 0.121 / 0.119 | 18/18 | 3/3 |
| jitter_times | 18 | 0.187 / 0.186 / 0.235 | 6/18 | 0/3 |
| redraw_times | 18 | 0.183 / 0.157 / 0.208 | 5/18 | 0/3 |
| smoother_1p5min | 18 | 0.550 / 0.386 / 0.530 | 0/18 | 0/3 |
| smoother_1min | 18 | 0.551 / 0.378 / 0.521 | 0/18 | 0/3 |

Per hidden set (worst over replicates):
| Set | Estimator | Fits | Worst A / abs(rho) / f | Passed |
|---|---|---|---|---|
| hidden/dataset_1 | oracle | 3 | 0.052 / 0.102 / 0.095 | 3/3 |
| hidden/dataset_1 | mmpp | 3 | 0.064 / 0.121 / 0.119 | 3/3 |
| hidden/dataset_1 | jitter_times | 3 | 0.151 / 0.186 / 0.235 | 0/3 |
| hidden/dataset_1 | redraw_times | 3 | 0.149 / 0.157 / 0.208 | 0/3 |
| hidden/dataset_1 | smoother_1p5min | 3 | 0.386 / 0.168 / 0.197 | 0/3 |
| hidden/dataset_1 | smoother_1min | 3 | 0.386 / 0.159 / 0.181 | 0/3 |
| hidden/dataset_2 | oracle | 3 | 0.043 / 0.027 / 0.096 | 3/3 |
| hidden/dataset_2 | mmpp | 3 | 0.055 / 0.050 / 0.094 | 3/3 |
| hidden/dataset_2 | jitter_times | 3 | 0.109 / 0.097 / 0.130 | 2/3 |
| hidden/dataset_2 | redraw_times | 3 | 0.110 / 0.085 / 0.121 | 1/3 |
| hidden/dataset_2 | smoother_1p5min | 3 | 0.284 / 0.098 / 0.162 | 0/3 |
| hidden/dataset_2 | smoother_1min | 3 | 0.283 / 0.094 / 0.151 | 0/3 |
| hidden/dataset_3 | oracle | 3 | 0.070 / 0.029 / 0.070 | 3/3 |
| hidden/dataset_3 | mmpp | 3 | 0.078 / 0.030 / 0.080 | 3/3 |
| hidden/dataset_3 | jitter_times | 3 | 0.076 / 0.016 / 0.071 | 3/3 |
| hidden/dataset_3 | redraw_times | 3 | 0.067 / 0.018 / 0.069 | 3/3 |
| hidden/dataset_3 | smoother_1p5min | 3 | 0.469 / 0.244 / 0.530 | 0/3 |
| hidden/dataset_3 | smoother_1min | 3 | 0.469 / 0.228 / 0.521 | 0/3 |
| hidden/dataset_4 | oracle | 3 | 0.078 / 0.041 / 0.070 | 3/3 |
| hidden/dataset_4 | mmpp | 3 | 0.079 / 0.028 / 0.073 | 3/3 |
| hidden/dataset_4 | jitter_times | 3 | 0.187 / 0.082 / 0.190 | 0/3 |
| hidden/dataset_4 | redraw_times | 3 | 0.183 / 0.072 / 0.164 | 0/3 |
| hidden/dataset_4 | smoother_1p5min | 3 | 0.497 / 0.386 / 0.409 | 0/3 |
| hidden/dataset_4 | smoother_1min | 3 | 0.497 / 0.378 / 0.381 | 0/3 |
| hidden/dataset_5 | oracle | 3 | 0.057 / 0.046 / 0.051 | 3/3 |
| hidden/dataset_5 | mmpp | 3 | 0.051 / 0.070 / 0.084 | 3/3 |
| hidden/dataset_5 | jitter_times | 3 | 0.090 / 0.103 / 0.193 | 1/3 |
| hidden/dataset_5 | redraw_times | 3 | 0.092 / 0.094 / 0.206 | 1/3 |
| hidden/dataset_5 | smoother_1p5min | 3 | 0.418 / 0.252 / 0.305 | 0/3 |
| hidden/dataset_5 | smoother_1min | 3 | 0.406 / 0.240 / 0.296 | 0/3 |
| hidden/dataset_6 | oracle | 3 | 0.071 / 0.047 / 0.065 | 3/3 |
| hidden/dataset_6 | mmpp | 3 | 0.070 / 0.048 / 0.071 | 3/3 |
| hidden/dataset_6 | jitter_times | 3 | 0.121 / 0.069 / 0.140 | 0/3 |
| hidden/dataset_6 | redraw_times | 3 | 0.125 / 0.062 / 0.109 | 0/3 |
| hidden/dataset_6 | smoother_1p5min | 3 | 0.550 / 0.188 / 0.289 | 0/3 |
| hidden/dataset_6 | smoother_1min | 3 | 0.551 / 0.171 / 0.279 | 0/3 |
