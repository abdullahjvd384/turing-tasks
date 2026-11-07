correct-estimator worst errors over 36 fits: A 0.09305, |rho| 0.07137, f 0.09475
rule (smallest multiple of 0.01 >= 1.25 x worst): TOL_A 0.12 (1.25 x 0.09305 = 0.1163), TOL_RHO 0.09 (1.25 x 0.07137 = 0.0892), TOL_F 0.12 (1.25 x 0.09475 = 0.1184)

| Estimator | Fits | Worst A / abs(rho) / f | Datasets passed | All six passed, same replicate |
|---|---|---|---|---|
| oracle | 18 | 0.093 / 0.071 / 0.095 | 18/18 | 3/3 |
| ignore_sampling | 18 | 0.199 / 0.244 / 0.264 | 0/18 | 0/3 |
| rescale_sampling | 18 | 0.269 / 0.371 / 0.264 | 0/18 | 0/3 |
| session_level | 18 | 0.257 / 0.392 / 0.605 | 0/18 | 0/3 |
| rescale_session | 18 | 0.696 / 1.219 / 0.549 | 0/18 | 0/3 |
| smoother_1p5min | 18 | 0.264 / 0.219 / 0.490 | 3/18 | 0/3 |
| smoother_1min | 18 | 0.249 / 0.192 / 0.461 | 0/18 | 0/3 |
| mmpp | 18 | 0.076 / 0.069 / 0.081 | 18/18 | 3/3 |

Per hidden set (worst over replicates):
| Set | Estimator | Fits | Worst A / abs(rho) / f | Passed |
|---|---|---|---|---|
| hidden/dataset_1 | oracle | 3 | 0.052 / 0.031 / 0.038 | 3/3 |
| hidden/dataset_1 | ignore_sampling | 3 | 0.196 / 0.177 / 0.191 | 0/3 |
| hidden/dataset_1 | rescale_sampling | 3 | 0.162 / 0.249 / 0.191 | 0/3 |
| hidden/dataset_1 | session_level | 3 | 0.176 / 0.348 / 0.362 | 0/3 |
| hidden/dataset_1 | rescale_session | 3 | 0.552 / 1.144 / 0.275 | 0/3 |
| hidden/dataset_1 | smoother_1p5min | 3 | 0.124 / 0.207 / 0.231 | 0/3 |
| hidden/dataset_1 | smoother_1min | 3 | 0.118 / 0.192 / 0.216 | 0/3 |
| hidden/dataset_1 | mmpp | 3 | 0.054 / 0.064 / 0.075 | 3/3 |
| hidden/dataset_2 | oracle | 3 | 0.043 / 0.061 / 0.066 | 3/3 |
| hidden/dataset_2 | ignore_sampling | 3 | 0.198 / 0.123 / 0.211 | 0/3 |
| hidden/dataset_2 | rescale_sampling | 3 | 0.269 / 0.300 / 0.211 | 0/3 |
| hidden/dataset_2 | session_level | 3 | 0.188 / 0.392 / 0.427 | 0/3 |
| hidden/dataset_2 | rescale_session | 3 | 0.696 / 1.125 / 0.352 | 0/3 |
| hidden/dataset_2 | smoother_1p5min | 3 | 0.134 / 0.219 / 0.262 | 0/3 |
| hidden/dataset_2 | smoother_1min | 3 | 0.124 / 0.192 / 0.235 | 0/3 |
| hidden/dataset_2 | mmpp | 3 | 0.057 / 0.069 / 0.076 | 3/3 |
| hidden/dataset_3 | oracle | 3 | 0.093 / 0.028 / 0.078 | 3/3 |
| hidden/dataset_3 | ignore_sampling | 3 | 0.152 / 0.178 / 0.181 | 0/3 |
| hidden/dataset_3 | rescale_sampling | 3 | 0.247 / 0.371 / 0.181 | 0/3 |
| hidden/dataset_3 | session_level | 3 | 0.257 / 0.306 / 0.605 | 0/3 |
| hidden/dataset_3 | rescale_session | 3 | 0.562 / 1.065 / 0.549 | 0/3 |
| hidden/dataset_3 | smoother_1p5min | 3 | 0.264 / 0.146 / 0.490 | 0/3 |
| hidden/dataset_3 | smoother_1min | 3 | 0.249 / 0.124 / 0.461 | 0/3 |
| hidden/dataset_3 | mmpp | 3 | 0.076 / 0.013 / 0.056 | 3/3 |
| hidden/dataset_4 | oracle | 3 | 0.045 / 0.031 / 0.083 | 3/3 |
| hidden/dataset_4 | ignore_sampling | 3 | 0.184 / 0.205 / 0.230 | 0/3 |
| hidden/dataset_4 | rescale_sampling | 3 | 0.170 / 0.238 / 0.230 | 0/3 |
| hidden/dataset_4 | session_level | 3 | 0.183 / 0.368 / 0.410 | 0/3 |
| hidden/dataset_4 | rescale_session | 3 | 0.555 / 1.219 / 0.309 | 0/3 |
| hidden/dataset_4 | smoother_1p5min | 3 | 0.146 / 0.203 / 0.239 | 0/3 |
| hidden/dataset_4 | smoother_1min | 3 | 0.134 / 0.177 / 0.211 | 0/3 |
| hidden/dataset_4 | mmpp | 3 | 0.059 / 0.055 / 0.080 | 3/3 |
| hidden/dataset_5 | oracle | 3 | 0.074 / 0.071 / 0.095 | 3/3 |
| hidden/dataset_5 | ignore_sampling | 3 | 0.156 / 0.244 / 0.264 | 0/3 |
| hidden/dataset_5 | rescale_sampling | 3 | 0.085 / 0.103 / 0.264 | 0/3 |
| hidden/dataset_5 | session_level | 3 | 0.137 / 0.281 / 0.298 | 0/3 |
| hidden/dataset_5 | rescale_session | 3 | 0.374 / 0.881 / 0.195 | 0/3 |
| hidden/dataset_5 | smoother_1p5min | 3 | 0.117 / 0.051 / 0.084 | 3/3 |
| hidden/dataset_5 | smoother_1min | 3 | 0.153 / 0.146 / 0.182 | 0/3 |
| hidden/dataset_5 | mmpp | 3 | 0.065 / 0.055 / 0.069 | 3/3 |
| hidden/dataset_6 | oracle | 3 | 0.052 / 0.035 / 0.053 | 3/3 |
| hidden/dataset_6 | ignore_sampling | 3 | 0.199 / 0.179 / 0.215 | 0/3 |
| hidden/dataset_6 | rescale_sampling | 3 | 0.179 / 0.223 / 0.215 | 0/3 |
| hidden/dataset_6 | session_level | 3 | 0.180 / 0.337 / 0.373 | 0/3 |
| hidden/dataset_6 | rescale_session | 3 | 0.625 / 1.043 / 0.294 | 0/3 |
| hidden/dataset_6 | smoother_1p5min | 3 | 0.175 / 0.172 / 0.207 | 0/3 |
| hidden/dataset_6 | smoother_1min | 3 | 0.164 / 0.148 / 0.183 | 0/3 |
| hidden/dataset_6 | mmpp | 3 | 0.062 / 0.065 / 0.081 | 3/3 |
