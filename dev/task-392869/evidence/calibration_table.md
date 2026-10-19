correct-estimator worst errors over 36 fits: A 0.0853, |rho| 0.0789, f 0.0984
rule (smallest multiple of 0.01 >= 1.25 x worst): TOL_A 0.11 (1.25 x 0.0853 = 0.1066), TOL_RHO 0.10 (1.25 x 0.0789 = 0.0986), TOL_F 0.13 (1.25 x 0.0984 = 0.1231)

| Estimator | Fits | Worst A / abs(rho) / f | Datasets passed | All six passed, same replicate |
|---|---|---|---|---|
| jitter_times | 18 | 0.163 / 0.070 / 0.159 | 9/18 | 0/3 |
| oracle | 18 | 0.070 / 0.079 / 0.098 | 18/18 | 3/3 |
| mmpp | 18 | 0.085 / 0.079 / 0.096 | 18/18 | 3/3 |
| smoother_1p5min | 18 | 0.449 / 0.382 / 0.501 | 0/18 | 0/3 |
| smoother_1min | 18 | 0.448 / 0.358 / 0.482 | 0/18 | 0/3 |

Per hidden set (worst over replicates):
| Set | Estimator | Fits | Worst A / abs(rho) / f | Passed |
|---|---|---|---|---|
| hidden/dataset_1 | jitter_times | 3 | 0.155 / 0.057 / 0.159 | 0/3 |
| hidden/dataset_1 | oracle | 3 | 0.070 / 0.036 / 0.057 | 3/3 |
| hidden/dataset_1 | mmpp | 3 | 0.085 / 0.053 / 0.079 | 3/3 |
| hidden/dataset_1 | smoother_1p5min | 3 | 0.249 / 0.164 / 0.244 | 0/3 |
| hidden/dataset_1 | smoother_1min | 3 | 0.247 / 0.128 / 0.200 | 0/3 |
| hidden/dataset_2 | jitter_times | 3 | 0.138 / 0.022 / 0.075 | 1/3 |
| hidden/dataset_2 | oracle | 3 | 0.049 / 0.018 / 0.050 | 3/3 |
| hidden/dataset_2 | mmpp | 3 | 0.049 / 0.002 / 0.067 | 3/3 |
| hidden/dataset_2 | smoother_1p5min | 3 | 0.226 / 0.164 / 0.242 | 0/3 |
| hidden/dataset_2 | smoother_1min | 3 | 0.233 / 0.147 / 0.226 | 0/3 |
| hidden/dataset_3 | jitter_times | 3 | 0.034 / 0.021 / 0.060 | 3/3 |
| hidden/dataset_3 | oracle | 3 | 0.032 / 0.023 / 0.060 | 3/3 |
| hidden/dataset_3 | mmpp | 3 | 0.035 / 0.024 / 0.073 | 3/3 |
| hidden/dataset_3 | smoother_1p5min | 3 | 0.411 / 0.259 / 0.501 | 0/3 |
| hidden/dataset_3 | smoother_1min | 3 | 0.410 / 0.240 / 0.482 | 0/3 |
| hidden/dataset_4 | jitter_times | 3 | 0.095 / 0.030 / 0.116 | 3/3 |
| hidden/dataset_4 | oracle | 3 | 0.042 / 0.046 / 0.098 | 3/3 |
| hidden/dataset_4 | mmpp | 3 | 0.047 / 0.049 / 0.096 | 3/3 |
| hidden/dataset_4 | smoother_1p5min | 3 | 0.449 / 0.382 / 0.488 | 0/3 |
| hidden/dataset_4 | smoother_1min | 3 | 0.448 / 0.358 / 0.465 | 0/3 |
| hidden/dataset_5 | jitter_times | 3 | 0.142 / 0.070 / 0.133 | 2/3 |
| hidden/dataset_5 | oracle | 3 | 0.059 / 0.044 / 0.078 | 3/3 |
| hidden/dataset_5 | mmpp | 3 | 0.058 / 0.075 / 0.092 | 3/3 |
| hidden/dataset_5 | smoother_1p5min | 3 | 0.245 / 0.202 / 0.267 | 0/3 |
| hidden/dataset_5 | smoother_1min | 3 | 0.244 / 0.168 / 0.229 | 0/3 |
| hidden/dataset_6 | jitter_times | 3 | 0.163 / 0.045 / 0.102 | 0/3 |
| hidden/dataset_6 | oracle | 3 | 0.066 / 0.079 / 0.095 | 3/3 |
| hidden/dataset_6 | mmpp | 3 | 0.066 / 0.079 / 0.095 | 3/3 |
| hidden/dataset_6 | smoother_1p5min | 3 | 0.389 / 0.186 / 0.269 | 0/3 |
| hidden/dataset_6 | smoother_1min | 3 | 0.388 / 0.135 / 0.224 | 0/3 |
