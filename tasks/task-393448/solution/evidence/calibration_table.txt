correct-estimator worst errors over 36 fits: A 0.0838, |rho| 0.0973, f 0.1014
rule (smallest multiple of 0.01 >= 1.25 x worst): TOL_A 0.11 (1.25 x 0.0838 = 0.1047), TOL_RHO 0.13 (1.25 x 0.0973 = 0.1217), TOL_F 0.13 (1.25 x 0.1014 = 0.1268)

| Estimator | Fits | Worst A / abs(rho) / f | Datasets passed | All six passed, same replicate |
|---|---|---|---|---|
| oracle | 18 | 0.076 / 0.097 / 0.101 | 18/18 | 3/3 |
| mmpp | 18 | 0.084 / 0.058 / 0.077 | 18/18 | 3/3 |
| mask_lockout | 18 | 0.301 / 0.296 / 0.094 | 1/18 | 0/3 |
| session_level | 18 | 0.340 / 0.380 / 0.511 | 0/18 | 0/3 |
| mask_session | 18 | 0.603 / 0.910 / 0.543 | 0/18 | 0/3 |
| ignore_lockout | 18 | 0.380 / 0.285 / 0.182 | 0/18 | 0/3 |
| smoother_1p5min | 18 | 0.380 / 0.119 / 0.261 | 0/18 | 0/3 |
| smoother_1min | 18 | 0.380 / 0.167 / 0.214 | 0/18 | 0/3 |

Per hidden set (worst over replicates):
| Set | Estimator | Fits | Worst A / abs(rho) / f | Passed |
|---|---|---|---|---|
| hidden/dataset_1 | oracle | 3 | 0.075 / 0.049 / 0.078 | 3/3 |
| hidden/dataset_1 | mmpp | 3 | 0.048 / 0.038 / 0.042 | 3/3 |
| hidden/dataset_1 | mask_lockout | 3 | 0.200 / 0.223 / 0.072 | 0/3 |
| hidden/dataset_1 | session_level | 3 | 0.144 / 0.325 / 0.347 | 0/3 |
| hidden/dataset_1 | mask_session | 3 | 0.348 / 0.719 / 0.376 | 0/3 |
| hidden/dataset_1 | ignore_lockout | 3 | 0.340 / 0.147 / 0.090 | 0/3 |
| hidden/dataset_1 | smoother_1p5min | 3 | 0.340 / 0.054 / 0.161 | 0/3 |
| hidden/dataset_1 | smoother_1min | 3 | 0.340 / 0.144 / 0.116 | 0/3 |
| hidden/dataset_2 | oracle | 3 | 0.075 / 0.097 / 0.101 | 3/3 |
| hidden/dataset_2 | mmpp | 3 | 0.045 / 0.058 / 0.077 | 3/3 |
| hidden/dataset_2 | mask_lockout | 3 | 0.148 / 0.214 / 0.039 | 0/3 |
| hidden/dataset_2 | session_level | 3 | 0.171 / 0.364 / 0.401 | 0/3 |
| hidden/dataset_2 | mask_session | 3 | 0.309 / 0.646 / 0.411 | 0/3 |
| hidden/dataset_2 | ignore_lockout | 3 | 0.360 / 0.153 / 0.149 | 0/3 |
| hidden/dataset_2 | smoother_1p5min | 3 | 0.360 / 0.027 / 0.147 | 0/3 |
| hidden/dataset_2 | smoother_1min | 3 | 0.360 / 0.137 / 0.101 | 0/3 |
| hidden/dataset_3 | oracle | 3 | 0.076 / 0.033 / 0.054 | 3/3 |
| hidden/dataset_3 | mmpp | 3 | 0.050 / 0.037 / 0.042 | 3/3 |
| hidden/dataset_3 | mask_lockout | 3 | 0.301 / 0.296 / 0.046 | 0/3 |
| hidden/dataset_3 | session_level | 3 | 0.340 / 0.293 / 0.511 | 0/3 |
| hidden/dataset_3 | mask_session | 3 | 0.603 / 0.705 / 0.543 | 0/3 |
| hidden/dataset_3 | ignore_lockout | 3 | 0.380 / 0.285 / 0.182 | 0/3 |
| hidden/dataset_3 | smoother_1p5min | 3 | 0.380 / 0.043 / 0.261 | 0/3 |
| hidden/dataset_3 | smoother_1min | 3 | 0.380 / 0.141 / 0.214 | 0/3 |
| hidden/dataset_4 | oracle | 3 | 0.038 / 0.018 / 0.033 | 3/3 |
| hidden/dataset_4 | mmpp | 3 | 0.054 / 0.022 / 0.048 | 3/3 |
| hidden/dataset_4 | mask_lockout | 3 | 0.203 / 0.232 / 0.087 | 0/3 |
| hidden/dataset_4 | session_level | 3 | 0.203 / 0.380 / 0.420 | 0/3 |
| hidden/dataset_4 | mask_session | 3 | 0.483 / 0.910 / 0.452 | 0/3 |
| hidden/dataset_4 | ignore_lockout | 3 | 0.340 / 0.104 / 0.105 | 0/3 |
| hidden/dataset_4 | smoother_1p5min | 3 | 0.340 / 0.071 / 0.176 | 0/3 |
| hidden/dataset_4 | smoother_1min | 3 | 0.340 / 0.158 / 0.139 | 0/3 |
| hidden/dataset_5 | oracle | 3 | 0.072 / 0.031 / 0.032 | 3/3 |
| hidden/dataset_5 | mmpp | 3 | 0.084 / 0.044 / 0.058 | 3/3 |
| hidden/dataset_5 | mask_lockout | 3 | 0.163 / 0.177 / 0.094 | 1/3 |
| hidden/dataset_5 | session_level | 3 | 0.165 / 0.348 / 0.374 | 0/3 |
| hidden/dataset_5 | mask_session | 3 | 0.360 / 0.734 / 0.396 | 0/3 |
| hidden/dataset_5 | ignore_lockout | 3 | 0.280 / 0.125 / 0.067 | 0/3 |
| hidden/dataset_5 | smoother_1p5min | 3 | 0.280 / 0.119 / 0.240 | 0/3 |
| hidden/dataset_5 | smoother_1min | 3 | 0.280 / 0.085 / 0.206 | 0/3 |
| hidden/dataset_6 | oracle | 3 | 0.062 / 0.054 / 0.074 | 3/3 |
| hidden/dataset_6 | mmpp | 3 | 0.054 / 0.038 / 0.062 | 3/3 |
| hidden/dataset_6 | mask_lockout | 3 | 0.236 / 0.258 / 0.057 | 0/3 |
| hidden/dataset_6 | session_level | 3 | 0.174 / 0.329 / 0.364 | 0/3 |
| hidden/dataset_6 | mask_session | 3 | 0.440 / 0.821 / 0.396 | 0/3 |
| hidden/dataset_6 | ignore_lockout | 3 | 0.380 / 0.104 / 0.136 | 0/3 |
| hidden/dataset_6 | smoother_1p5min | 3 | 0.380 / 0.076 / 0.082 | 0/3 |
| hidden/dataset_6 | smoother_1min | 3 | 0.380 / 0.167 / 0.167 | 0/3 |
