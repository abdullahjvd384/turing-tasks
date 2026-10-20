correct-estimator worst errors over 36 fits: A 0.0980, |rho| 0.0848, f 0.1074
rule (smallest multiple of 0.01 >= 1.25 x worst): TOL_A 0.13 (1.25 x 0.0980 = 0.1225), TOL_RHO 0.11 (1.25 x 0.0848 = 0.1060), TOL_F 0.14 (1.25 x 0.1074 = 0.1343)

| Estimator | Fits | Worst A / abs(rho) / f | Datasets passed | All six passed, same replicate |
|---|---|---|---|---|
| oracle | 18 | 0.091 / 0.062 / 0.081 | 18/18 | 3/3 |
| mmpp | 18 | 0.098 / 0.085 / 0.107 | 18/18 | 3/3 |
| ignore_sampling | 18 | 0.191 / 0.186 / 0.213 | 0/18 | 0/3 |
| rescale_sampling | 18 | 0.277 / 0.372 / 0.213 | 0/18 | 0/3 |
| session_level | 18 | 0.261 / 0.392 / 0.603 | 0/18 | 0/3 |
| rescale_session | 18 | 0.700 / 1.196 / 0.546 | 0/18 | 0/3 |
| smoother_1p5min | 18 | 0.264 / 0.219 / 0.490 | 2/18 | 0/3 |
| smoother_1min | 18 | 0.249 / 0.192 / 0.461 | 5/18 | 0/3 |

Per hidden set (worst over replicates):
| Set | Estimator | Fits | Worst A / abs(rho) / f | Passed |
|---|---|---|---|---|
| hidden/dataset_1 | oracle | 3 | 0.042 / 0.031 / 0.050 | 3/3 |
| hidden/dataset_1 | mmpp | 3 | 0.045 / 0.062 / 0.079 | 3/3 |
| hidden/dataset_1 | ignore_sampling | 3 | 0.189 / 0.186 / 0.185 | 0/3 |
| hidden/dataset_1 | rescale_sampling | 3 | 0.209 / 0.300 / 0.185 | 0/3 |
| hidden/dataset_1 | session_level | 3 | 0.177 / 0.314 / 0.358 | 0/3 |
| hidden/dataset_1 | rescale_session | 3 | 0.543 / 1.057 / 0.265 | 0/3 |
| hidden/dataset_1 | smoother_1p5min | 3 | 0.112 / 0.128 / 0.190 | 1/3 |
| hidden/dataset_1 | smoother_1min | 3 | 0.098 / 0.092 / 0.153 | 2/3 |
| hidden/dataset_2 | oracle | 3 | 0.062 / 0.062 / 0.063 | 3/3 |
| hidden/dataset_2 | mmpp | 3 | 0.057 / 0.080 / 0.094 | 3/3 |
| hidden/dataset_2 | ignore_sampling | 3 | 0.191 / 0.113 / 0.197 | 0/3 |
| hidden/dataset_2 | rescale_sampling | 3 | 0.277 / 0.320 / 0.197 | 0/3 |
| hidden/dataset_2 | session_level | 3 | 0.189 / 0.392 / 0.426 | 0/3 |
| hidden/dataset_2 | rescale_session | 3 | 0.700 / 1.121 / 0.350 | 0/3 |
| hidden/dataset_2 | smoother_1p5min | 3 | 0.134 / 0.219 / 0.262 | 0/3 |
| hidden/dataset_2 | smoother_1min | 3 | 0.124 / 0.192 / 0.235 | 0/3 |
| hidden/dataset_3 | oracle | 3 | 0.091 / 0.032 / 0.081 | 3/3 |
| hidden/dataset_3 | mmpp | 3 | 0.088 / 0.022 / 0.070 | 3/3 |
| hidden/dataset_3 | ignore_sampling | 3 | 0.148 / 0.169 / 0.171 | 0/3 |
| hidden/dataset_3 | rescale_sampling | 3 | 0.245 / 0.372 / 0.171 | 0/3 |
| hidden/dataset_3 | session_level | 3 | 0.261 / 0.305 / 0.603 | 0/3 |
| hidden/dataset_3 | rescale_session | 3 | 0.561 / 1.061 / 0.546 | 0/3 |
| hidden/dataset_3 | smoother_1p5min | 3 | 0.264 / 0.146 / 0.490 | 0/3 |
| hidden/dataset_3 | smoother_1min | 3 | 0.249 / 0.124 / 0.461 | 0/3 |
| hidden/dataset_4 | oracle | 3 | 0.091 / 0.023 / 0.056 | 3/3 |
| hidden/dataset_4 | mmpp | 3 | 0.098 / 0.052 / 0.088 | 3/3 |
| hidden/dataset_4 | ignore_sampling | 3 | 0.179 / 0.159 / 0.201 | 0/3 |
| hidden/dataset_4 | rescale_sampling | 3 | 0.171 / 0.256 / 0.201 | 0/3 |
| hidden/dataset_4 | session_level | 3 | 0.216 / 0.367 / 0.408 | 0/3 |
| hidden/dataset_4 | rescale_session | 3 | 0.539 / 1.196 / 0.302 | 0/3 |
| hidden/dataset_4 | smoother_1p5min | 3 | 0.122 / 0.175 / 0.205 | 0/3 |
| hidden/dataset_4 | smoother_1min | 3 | 0.111 / 0.146 / 0.175 | 2/3 |
| hidden/dataset_5 | oracle | 3 | 0.055 / 0.033 / 0.064 | 3/3 |
| hidden/dataset_5 | mmpp | 3 | 0.063 / 0.085 / 0.104 | 3/3 |
| hidden/dataset_5 | ignore_sampling | 3 | 0.135 / 0.179 / 0.213 | 0/3 |
| hidden/dataset_5 | rescale_sampling | 3 | 0.151 / 0.271 / 0.213 | 0/3 |
| hidden/dataset_5 | session_level | 3 | 0.164 / 0.334 / 0.353 | 0/3 |
| hidden/dataset_5 | rescale_session | 3 | 0.467 / 1.053 / 0.263 | 0/3 |
| hidden/dataset_5 | smoother_1p5min | 3 | 0.120 / 0.204 / 0.215 | 0/3 |
| hidden/dataset_5 | smoother_1min | 3 | 0.114 / 0.180 / 0.194 | 0/3 |
| hidden/dataset_6 | oracle | 3 | 0.053 / 0.054 / 0.080 | 3/3 |
| hidden/dataset_6 | mmpp | 3 | 0.069 / 0.073 / 0.107 | 3/3 |
| hidden/dataset_6 | ignore_sampling | 3 | 0.180 / 0.142 / 0.185 | 0/3 |
| hidden/dataset_6 | rescale_sampling | 3 | 0.188 / 0.274 / 0.185 | 0/3 |
| hidden/dataset_6 | session_level | 3 | 0.169 / 0.333 / 0.370 | 0/3 |
| hidden/dataset_6 | rescale_session | 3 | 0.552 / 1.064 / 0.290 | 0/3 |
| hidden/dataset_6 | smoother_1p5min | 3 | 0.153 / 0.169 / 0.217 | 1/3 |
| hidden/dataset_6 | smoother_1min | 3 | 0.137 / 0.140 / 0.187 | 1/3 |
