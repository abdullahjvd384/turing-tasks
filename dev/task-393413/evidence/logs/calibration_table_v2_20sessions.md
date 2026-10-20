correct-estimator worst errors over 72 fits: A 0.0786, |rho| 0.0776, f 0.1113
rule (smallest multiple of 0.01 >= 1.25 x worst): TOL_A 0.10 (1.25 x 0.0786 = 0.0982), TOL_RHO 0.10 (1.25 x 0.0776 = 0.0970), TOL_F 0.14 (1.25 x 0.1113 = 0.1391)

| Estimator | Fits | Worst A / abs(rho) / f | Datasets passed | All six passed, same replicate |
|---|---|---|---|---|
| oracle | 36 | 0.079 / 0.075 / 0.111 | 36/36 | 6/6 |
| mmpp | 36 | 0.078 / 0.078 / 0.100 | 36/36 | 6/6 |
| jitter_times | 36 | 0.158 / 0.104 / 0.176 | 23/36 | 0/6 |
| fixed_labels | 36 | 0.162 / 0.104 / 0.181 | 12/36 | 0/6 |
| drop_unmapped | 36 | 0.163 / 0.113 / 0.178 | 9/36 | 0/6 |
| smoother_1p5min | 36 | 0.549 / 0.317 / 0.446 | 0/36 | 0/6 |
| smoother_1min | 36 | 0.537 / 0.304 / 0.435 | 0/36 | 0/6 |

Per hidden set (worst over replicates):
| Set | Estimator | Fits | Worst A / abs(rho) / f | Passed |
|---|---|---|---|---|
| hidden/dataset_1 | oracle | 6 | 0.054 / 0.068 / 0.111 | 6/6 |
| hidden/dataset_1 | mmpp | 6 | 0.070 / 0.044 / 0.083 | 6/6 |
| hidden/dataset_1 | jitter_times | 6 | 0.158 / 0.078 / 0.151 | 1/6 |
| hidden/dataset_1 | fixed_labels | 6 | 0.114 / 0.057 / 0.122 | 3/6 |
| hidden/dataset_1 | drop_unmapped | 6 | 0.140 / 0.076 / 0.131 | 1/6 |
| hidden/dataset_1 | smoother_1p5min | 6 | 0.322 / 0.176 / 0.207 | 0/6 |
| hidden/dataset_1 | smoother_1min | 6 | 0.307 / 0.160 / 0.190 | 0/6 |
| hidden/dataset_2 | oracle | 6 | 0.054 / 0.075 / 0.089 | 6/6 |
| hidden/dataset_2 | mmpp | 6 | 0.049 / 0.058 / 0.075 | 6/6 |
| hidden/dataset_2 | jitter_times | 6 | 0.110 / 0.104 / 0.176 | 1/6 |
| hidden/dataset_2 | fixed_labels | 6 | 0.142 / 0.072 / 0.078 | 1/6 |
| hidden/dataset_2 | drop_unmapped | 6 | 0.105 / 0.075 / 0.067 | 4/6 |
| hidden/dataset_2 | smoother_1p5min | 6 | 0.388 / 0.187 / 0.292 | 0/6 |
| hidden/dataset_2 | smoother_1min | 6 | 0.378 / 0.177 / 0.281 | 0/6 |
| hidden/dataset_3 | oracle | 6 | 0.073 / 0.031 / 0.101 | 6/6 |
| hidden/dataset_3 | mmpp | 6 | 0.065 / 0.060 / 0.088 | 6/6 |
| hidden/dataset_3 | jitter_times | 6 | 0.074 / 0.043 / 0.104 | 6/6 |
| hidden/dataset_3 | fixed_labels | 6 | 0.162 / 0.104 / 0.181 | 0/6 |
| hidden/dataset_3 | drop_unmapped | 6 | 0.161 / 0.094 / 0.178 | 1/6 |
| hidden/dataset_3 | smoother_1p5min | 6 | 0.411 / 0.201 / 0.446 | 0/6 |
| hidden/dataset_3 | smoother_1min | 6 | 0.411 / 0.188 / 0.435 | 0/6 |
| hidden/dataset_4 | oracle | 6 | 0.062 / 0.058 / 0.080 | 6/6 |
| hidden/dataset_4 | mmpp | 6 | 0.063 / 0.056 / 0.095 | 6/6 |
| hidden/dataset_4 | jitter_times | 6 | 0.130 / 0.081 / 0.153 | 4/6 |
| hidden/dataset_4 | fixed_labels | 6 | 0.153 / 0.050 / 0.089 | 1/6 |
| hidden/dataset_4 | drop_unmapped | 6 | 0.163 / 0.082 / 0.126 | 0/6 |
| hidden/dataset_4 | smoother_1p5min | 6 | 0.549 / 0.317 / 0.353 | 0/6 |
| hidden/dataset_4 | smoother_1min | 6 | 0.537 / 0.304 / 0.339 | 0/6 |
| hidden/dataset_5 | oracle | 6 | 0.079 / 0.045 / 0.073 | 6/6 |
| hidden/dataset_5 | mmpp | 6 | 0.078 / 0.078 / 0.100 | 6/6 |
| hidden/dataset_5 | jitter_times | 6 | 0.094 / 0.042 / 0.105 | 6/6 |
| hidden/dataset_5 | fixed_labels | 6 | 0.107 / 0.051 / 0.075 | 4/6 |
| hidden/dataset_5 | drop_unmapped | 6 | 0.151 / 0.113 / 0.165 | 2/6 |
| hidden/dataset_5 | smoother_1p5min | 6 | 0.448 / 0.243 / 0.293 | 0/6 |
| hidden/dataset_5 | smoother_1min | 6 | 0.435 / 0.229 / 0.280 | 0/6 |
| hidden/dataset_6 | oracle | 6 | 0.055 / 0.037 / 0.078 | 6/6 |
| hidden/dataset_6 | mmpp | 6 | 0.072 / 0.049 / 0.067 | 6/6 |
| hidden/dataset_6 | jitter_times | 6 | 0.101 / 0.041 / 0.098 | 5/6 |
| hidden/dataset_6 | fixed_labels | 6 | 0.112 / 0.046 / 0.090 | 3/6 |
| hidden/dataset_6 | drop_unmapped | 6 | 0.147 / 0.081 / 0.130 | 1/6 |
| hidden/dataset_6 | smoother_1p5min | 6 | 0.436 / 0.167 / 0.288 | 0/6 |
| hidden/dataset_6 | smoother_1min | 6 | 0.435 / 0.144 / 0.278 | 0/6 |
