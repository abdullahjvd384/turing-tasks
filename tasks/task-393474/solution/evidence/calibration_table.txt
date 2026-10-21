correct-estimator worst errors over 30 fits (6 of them on the shipped hidden files): A 0.0448, |rho| 0.0417, f 0.0651
rule (smallest multiple of 0.01 >= 1.25 x worst): TOL_A 0.06 (1.25 x 0.0448 = 0.0559), TOL_RHO 0.06 (1.25 x 0.0417 = 0.0521), TOL_F 0.09 (1.25 x 0.0651 = 0.0814)

| Estimator | Fits | Worst A / abs(rho) / f | Datasets passed | All six passed, same replicate |
|---|---|---|---|---|
| oracle | 18 | 0.045 / 0.042 / 0.065 | 18/18 | 3/3 |
| mmpp | 12 | 0.036 / 0.016 / 0.031 | 12/12 | 2/2 |

Per hidden set (worst over replicates):
| Set | Estimator | Fits | Worst A / abs(rho) / f | Passed |
|---|---|---|---|---|
| hidden/dataset_1 | oracle | 3 | 0.037 / 0.035 / 0.043 | 3/3 |
| hidden/dataset_1 | mmpp | 2 | 0.023 / 0.011 / 0.017 | 2/2 |
| hidden/dataset_2 | oracle | 3 | 0.043 / 0.017 / 0.024 | 3/3 |
| hidden/dataset_2 | mmpp | 2 | 0.019 / 0.013 / 0.025 | 2/2 |
| hidden/dataset_3 | oracle | 3 | 0.029 / 0.011 / 0.036 | 3/3 |
| hidden/dataset_3 | mmpp | 2 | 0.036 / 0.014 / 0.031 | 2/2 |
| hidden/dataset_4 | oracle | 3 | 0.027 / 0.017 / 0.019 | 3/3 |
| hidden/dataset_4 | mmpp | 2 | 0.023 / 0.008 / 0.026 | 2/2 |
| hidden/dataset_5 | oracle | 3 | 0.032 / 0.027 / 0.045 | 3/3 |
| hidden/dataset_5 | mmpp | 2 | 0.028 / 0.010 / 0.020 | 2/2 |
| hidden/dataset_6 | oracle | 3 | 0.045 / 0.042 / 0.065 | 3/3 |
| hidden/dataset_6 | mmpp | 2 | 0.031 / 0.016 / 0.020 | 2/2 |
