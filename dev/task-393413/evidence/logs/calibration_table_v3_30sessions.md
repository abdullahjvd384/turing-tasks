correct-estimator worst errors over 36 fits: A 0.0964, |rho| 0.0579, f 0.1548
rule (smallest multiple of 0.01 >= 1.25 x worst): TOL_A 0.13 (1.25 x 0.0964 = 0.1205), TOL_RHO 0.08 (1.25 x 0.0579 = 0.0723), TOL_F 0.20 (1.25 x 0.1548 = 0.1934)

| Estimator | Fits | Worst A / abs(rho) / f | Datasets passed | All six passed, same replicate |
|---|---|---|---|---|
| oracle | 18 | 0.090 / 0.052 / 0.142 | 18/18 | 3/3 |
| mmpp | 18 | 0.096 / 0.058 / 0.155 | 18/18 | 3/3 |
| jitter_times | 18 | 0.145 / 0.080 / 0.133 | 16/18 | 1/3 |
| fixed_labels | 18 | 0.171 / 0.070 / 0.190 | 16/18 | 1/3 |
| drop_unmapped | 18 | 0.169 / 0.113 / 0.129 | 13/18 | 0/3 |
| smoother_1p5min | 18 | 0.469 / 0.237 / 0.423 | 0/18 | 0/3 |

Per hidden set (worst over replicates):
| Set | Estimator | Fits | Worst A / abs(rho) / f | Passed |
|---|---|---|---|---|
| hidden/dataset_1 | oracle | 3 | 0.050 / 0.052 / 0.070 | 3/3 |
| hidden/dataset_1 | mmpp | 3 | 0.048 / 0.029 / 0.059 | 3/3 |
| hidden/dataset_1 | jitter_times | 3 | 0.145 / 0.080 / 0.133 | 1/3 |
| hidden/dataset_1 | fixed_labels | 3 | 0.123 / 0.037 / 0.067 | 3/3 |
| hidden/dataset_1 | drop_unmapped | 3 | 0.135 / 0.061 / 0.106 | 2/3 |
| hidden/dataset_1 | smoother_1p5min | 3 | 0.320 / 0.175 / 0.205 | 0/3 |
| hidden/dataset_2 | oracle | 3 | 0.090 / 0.029 / 0.092 | 3/3 |
| hidden/dataset_2 | mmpp | 3 | 0.079 / 0.058 / 0.104 | 3/3 |
| hidden/dataset_2 | jitter_times | 3 | 0.091 / 0.046 / 0.102 | 3/3 |
| hidden/dataset_2 | fixed_labels | 3 | 0.123 / 0.039 / 0.068 | 3/3 |
| hidden/dataset_2 | drop_unmapped | 3 | 0.121 / 0.113 / 0.112 | 1/3 |
| hidden/dataset_2 | smoother_1p5min | 3 | 0.327 / 0.115 / 0.205 | 0/3 |
| hidden/dataset_3 | oracle | 3 | 0.088 / 0.032 / 0.142 | 3/3 |
| hidden/dataset_3 | mmpp | 3 | 0.096 / 0.038 / 0.155 | 3/3 |
| hidden/dataset_3 | jitter_times | 3 | 0.075 / 0.037 / 0.121 | 3/3 |
| hidden/dataset_3 | fixed_labels | 3 | 0.171 / 0.070 / 0.190 | 1/3 |
| hidden/dataset_3 | drop_unmapped | 3 | 0.169 / 0.078 / 0.129 | 1/3 |
| hidden/dataset_3 | smoother_1p5min | 3 | 0.428 / 0.178 / 0.423 | 0/3 |
| hidden/dataset_4 | oracle | 3 | 0.060 / 0.043 / 0.096 | 3/3 |
| hidden/dataset_4 | mmpp | 3 | 0.055 / 0.051 / 0.073 | 3/3 |
| hidden/dataset_4 | jitter_times | 3 | 0.074 / 0.068 / 0.123 | 3/3 |
| hidden/dataset_4 | fixed_labels | 3 | 0.117 / 0.037 / 0.062 | 3/3 |
| hidden/dataset_4 | drop_unmapped | 3 | 0.125 / 0.065 / 0.122 | 3/3 |
| hidden/dataset_4 | smoother_1p5min | 3 | 0.469 / 0.237 / 0.281 | 0/3 |
| hidden/dataset_5 | oracle | 3 | 0.037 / 0.028 / 0.067 | 3/3 |
| hidden/dataset_5 | mmpp | 3 | 0.052 / 0.037 / 0.097 | 3/3 |
| hidden/dataset_5 | jitter_times | 3 | 0.073 / 0.026 / 0.094 | 3/3 |
| hidden/dataset_5 | fixed_labels | 3 | 0.094 / 0.025 / 0.062 | 3/3 |
| hidden/dataset_5 | drop_unmapped | 3 | 0.122 / 0.079 / 0.118 | 3/3 |
| hidden/dataset_5 | smoother_1p5min | 3 | 0.405 / 0.183 / 0.237 | 0/3 |
| hidden/dataset_6 | oracle | 3 | 0.052 / 0.022 / 0.066 | 3/3 |
| hidden/dataset_6 | mmpp | 3 | 0.049 / 0.024 / 0.059 | 3/3 |
| hidden/dataset_6 | jitter_times | 3 | 0.071 / 0.028 / 0.072 | 3/3 |
| hidden/dataset_6 | fixed_labels | 3 | 0.122 / 0.025 / 0.072 | 3/3 |
| hidden/dataset_6 | drop_unmapped | 3 | 0.111 / 0.063 / 0.098 | 3/3 |
| hidden/dataset_6 | smoother_1p5min | 3 | 0.426 / 0.198 / 0.314 | 0/3 |
