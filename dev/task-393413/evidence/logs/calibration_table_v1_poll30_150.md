correct-estimator worst errors over 36 fits: A 0.0989, |rho| 0.0659, f 0.1227
rule (smallest multiple of 0.01 >= 1.25 x worst): TOL_A 0.13 (1.25 x 0.0989 = 0.1236), TOL_RHO 0.09 (1.25 x 0.0659 = 0.0824), TOL_F 0.16 (1.25 x 0.1227 = 0.1533)

| Estimator | Fits | Worst A / abs(rho) / f | Datasets passed | All six passed, same replicate |
|---|---|---|---|---|
| oracle | 18 | 0.099 / 0.066 / 0.123 | 18/18 | 3/3 |
| mmpp | 18 | 0.098 / 0.062 / 0.100 | 18/18 | 3/3 |
| jitter_times | 18 | 0.247 / 0.122 / 0.217 | 7/18 | 0/3 |
| fixed_labels | 18 | 0.160 / 0.092 / 0.155 | 15/18 | 1/3 |
| drop_unmapped | 18 | 0.181 / 0.099 / 0.148 | 12/18 | 0/3 |
| smoother_1p5min | 18 | 0.593 / 0.247 / 0.433 | 0/18 | 0/3 |
| smoother_1min | 18 | 0.593 / 0.235 / 0.424 | 0/18 | 0/3 |

Per hidden set (worst over replicates):
| Set | Estimator | Fits | Worst A / abs(rho) / f | Passed |
|---|---|---|---|---|
| hidden/dataset_1 | oracle | 3 | 0.083 / 0.049 / 0.123 | 3/3 |
| hidden/dataset_1 | mmpp | 3 | 0.084 / 0.062 / 0.089 | 3/3 |
| hidden/dataset_1 | jitter_times | 3 | 0.247 / 0.122 / 0.217 | 0/3 |
| hidden/dataset_1 | fixed_labels | 3 | 0.126 / 0.044 / 0.086 | 3/3 |
| hidden/dataset_1 | drop_unmapped | 3 | 0.127 / 0.080 / 0.134 | 3/3 |
| hidden/dataset_1 | smoother_1p5min | 3 | 0.431 / 0.171 / 0.301 | 0/3 |
| hidden/dataset_1 | smoother_1min | 3 | 0.430 / 0.153 / 0.300 | 0/3 |
| hidden/dataset_2 | oracle | 3 | 0.086 / 0.066 / 0.065 | 3/3 |
| hidden/dataset_2 | mmpp | 3 | 0.076 / 0.042 / 0.091 | 3/3 |
| hidden/dataset_2 | jitter_times | 3 | 0.223 / 0.036 / 0.124 | 0/3 |
| hidden/dataset_2 | fixed_labels | 3 | 0.135 / 0.067 / 0.055 | 2/3 |
| hidden/dataset_2 | drop_unmapped | 3 | 0.109 / 0.073 / 0.072 | 3/3 |
| hidden/dataset_2 | smoother_1p5min | 3 | 0.396 / 0.123 / 0.245 | 0/3 |
| hidden/dataset_2 | smoother_1min | 3 | 0.396 / 0.108 / 0.244 | 0/3 |
| hidden/dataset_3 | oracle | 3 | 0.048 / 0.028 / 0.104 | 3/3 |
| hidden/dataset_3 | mmpp | 3 | 0.056 / 0.056 / 0.085 | 3/3 |
| hidden/dataset_3 | jitter_times | 3 | 0.080 / 0.072 / 0.135 | 3/3 |
| hidden/dataset_3 | fixed_labels | 3 | 0.160 / 0.092 / 0.155 | 1/3 |
| hidden/dataset_3 | drop_unmapped | 3 | 0.151 / 0.069 / 0.141 | 1/3 |
| hidden/dataset_3 | smoother_1p5min | 3 | 0.593 / 0.206 / 0.433 | 0/3 |
| hidden/dataset_3 | smoother_1min | 3 | 0.593 / 0.194 / 0.424 | 0/3 |
| hidden/dataset_4 | oracle | 3 | 0.061 / 0.037 / 0.068 | 3/3 |
| hidden/dataset_4 | mmpp | 3 | 0.092 / 0.036 / 0.076 | 3/3 |
| hidden/dataset_4 | jitter_times | 3 | 0.178 / 0.065 / 0.167 | 1/3 |
| hidden/dataset_4 | fixed_labels | 3 | 0.105 / 0.027 / 0.077 | 3/3 |
| hidden/dataset_4 | drop_unmapped | 3 | 0.147 / 0.075 / 0.145 | 1/3 |
| hidden/dataset_4 | smoother_1p5min | 3 | 0.482 / 0.232 / 0.383 | 0/3 |
| hidden/dataset_4 | smoother_1min | 3 | 0.471 / 0.212 / 0.382 | 0/3 |
| hidden/dataset_5 | oracle | 3 | 0.059 / 0.029 / 0.072 | 3/3 |
| hidden/dataset_5 | mmpp | 3 | 0.061 / 0.054 / 0.100 | 3/3 |
| hidden/dataset_5 | jitter_times | 3 | 0.118 / 0.080 / 0.171 | 2/3 |
| hidden/dataset_5 | fixed_labels | 3 | 0.121 / 0.037 / 0.079 | 3/3 |
| hidden/dataset_5 | drop_unmapped | 3 | 0.122 / 0.090 / 0.134 | 3/3 |
| hidden/dataset_5 | smoother_1p5min | 3 | 0.487 / 0.247 / 0.296 | 0/3 |
| hidden/dataset_5 | smoother_1min | 3 | 0.487 / 0.235 / 0.284 | 0/3 |
| hidden/dataset_6 | oracle | 3 | 0.099 / 0.033 / 0.091 | 3/3 |
| hidden/dataset_6 | mmpp | 3 | 0.098 / 0.051 / 0.092 | 3/3 |
| hidden/dataset_6 | jitter_times | 3 | 0.165 / 0.074 / 0.144 | 1/3 |
| hidden/dataset_6 | fixed_labels | 3 | 0.123 / 0.044 / 0.088 | 3/3 |
| hidden/dataset_6 | drop_unmapped | 3 | 0.181 / 0.099 / 0.148 | 1/3 |
| hidden/dataset_6 | smoother_1p5min | 3 | 0.583 / 0.165 / 0.359 | 0/3 |
| hidden/dataset_6 | smoother_1min | 3 | 0.583 / 0.141 / 0.358 | 0/3 |
