correct-estimator worst errors over 36 fits: A 0.0865, |rho| 0.0637, f 0.1215
rule (smallest multiple of 0.01 >= 1.25 x worst): TOL_A 0.11 (1.25 x 0.0865 = 0.1081), TOL_RHO 0.08 (1.25 x 0.0637 = 0.0796), TOL_F 0.16 (1.25 x 0.1215 = 0.1519)

| Estimator | Fits | Worst A / abs(rho) / f | Datasets passed | All six passed, same replicate |
|---|---|---|---|---|
| oracle | 18 | 0.080 / 0.064 / 0.111 | 18/18 | 3/3 |
| mmpp | 18 | 0.087 / 0.059 / 0.121 | 18/18 | 3/3 |
| no_offsets | 18 | 0.273 / 0.141 / 0.249 | 7/18 | 0/3 |
| global_offset | 18 | 0.280 / 0.112 / 0.276 | 1/18 | 0/3 |
| smoother_1p5min | 6 | 0.286 / 0.454 / 0.500 | 0/6 | 0/1 |
| smoother_1min | 6 | 0.257 / 0.387 / 0.455 | 0/6 | 0/1 |

Per hidden set (worst over replicates):
| Set | Estimator | Fits | Worst A / abs(rho) / f | Passed |
|---|---|---|---|---|
| hidden/dataset_1 | oracle | 3 | 0.041 / 0.064 / 0.097 | 3/3 |
| hidden/dataset_1 | mmpp | 3 | 0.038 / 0.059 / 0.082 | 3/3 |
| hidden/dataset_1 | no_offsets | 3 | 0.230 / 0.064 / 0.139 | 1/3 |
| hidden/dataset_1 | global_offset | 3 | 0.260 / 0.015 / 0.120 | 1/3 |
| hidden/dataset_1 | smoother_1p5min | 1 | 0.152 / 0.261 / 0.305 | 0/1 |
| hidden/dataset_1 | smoother_1min | 1 | 0.138 / 0.221 / 0.267 | 0/1 |
| hidden/dataset_2 | oracle | 3 | 0.044 / 0.048 / 0.047 | 3/3 |
| hidden/dataset_2 | mmpp | 3 | 0.039 / 0.040 / 0.037 | 3/3 |
| hidden/dataset_2 | no_offsets | 3 | 0.249 / 0.141 / 0.249 | 1/3 |
| hidden/dataset_2 | global_offset | 3 | 0.259 / 0.093 / 0.276 | 0/3 |
| hidden/dataset_2 | smoother_1p5min | 1 | 0.104 / 0.191 / 0.195 | 0/1 |
| hidden/dataset_2 | smoother_1min | 1 | 0.096 / 0.170 / 0.175 | 0/1 |
| hidden/dataset_3 | oracle | 3 | 0.044 / 0.009 / 0.042 | 3/3 |
| hidden/dataset_3 | mmpp | 3 | 0.048 / 0.008 / 0.032 | 3/3 |
| hidden/dataset_3 | no_offsets | 3 | 0.075 / 0.022 / 0.070 | 3/3 |
| hidden/dataset_3 | global_offset | 3 | 0.160 / 0.101 / 0.154 | 0/3 |
| hidden/dataset_3 | smoother_1p5min | 1 | 0.286 / 0.296 / 0.500 | 0/1 |
| hidden/dataset_3 | smoother_1min | 1 | 0.257 / 0.265 / 0.455 | 0/1 |
| hidden/dataset_4 | oracle | 3 | 0.030 / 0.041 / 0.055 | 3/3 |
| hidden/dataset_4 | mmpp | 3 | 0.032 / 0.041 / 0.059 | 3/3 |
| hidden/dataset_4 | no_offsets | 3 | 0.258 / 0.068 / 0.108 | 2/3 |
| hidden/dataset_4 | global_offset | 3 | 0.277 / 0.112 / 0.098 | 0/3 |
| hidden/dataset_4 | smoother_1p5min | 1 | 0.195 / 0.454 / 0.487 | 0/1 |
| hidden/dataset_4 | smoother_1min | 1 | 0.164 / 0.387 / 0.412 | 0/1 |
| hidden/dataset_5 | oracle | 3 | 0.042 / 0.028 / 0.038 | 3/3 |
| hidden/dataset_5 | mmpp | 3 | 0.036 / 0.031 / 0.042 | 3/3 |
| hidden/dataset_5 | no_offsets | 3 | 0.230 / 0.094 / 0.185 | 0/3 |
| hidden/dataset_5 | global_offset | 3 | 0.207 / 0.012 / 0.177 | 0/3 |
| hidden/dataset_5 | smoother_1p5min | 1 | 0.135 / 0.289 / 0.312 | 0/1 |
| hidden/dataset_5 | smoother_1min | 1 | 0.123 / 0.266 / 0.287 | 0/1 |
| hidden/dataset_6 | oracle | 3 | 0.080 / 0.041 / 0.111 | 3/3 |
| hidden/dataset_6 | mmpp | 3 | 0.087 / 0.056 / 0.121 | 3/3 |
| hidden/dataset_6 | no_offsets | 3 | 0.273 / 0.101 / 0.098 | 0/3 |
| hidden/dataset_6 | global_offset | 3 | 0.280 / 0.092 / 0.260 | 0/3 |
| hidden/dataset_6 | smoother_1p5min | 1 | 0.124 / 0.204 / 0.282 | 0/1 |
| hidden/dataset_6 | smoother_1min | 1 | 0.117 / 0.167 / 0.247 | 0/1 |
