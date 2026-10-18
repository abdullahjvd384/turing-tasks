# Calibration (#392762, hardened design, 2026-10-18): 3 replicates x 6 hidden sets

Tolerance rule: 1.25 x the worst error of the three correct estimators (oracle, hmm_coarse, mmpp) over all 54 fits, rounded up to the next 0.05 (cascade size) and 0.01 (load reduction): 1.25 x 0.3692 = 0.4615 -> 0.50; 1.25 x 0.0786 = 0.0983 -> 0.10.

tolerances: |dK| <= 0.5  |dR| <= 0.1

| spec | method | fits | max|dK| p50 / max | max|dR| p50 / max | dataset pass rate |
|---|---|---|---|---|---|
| hidden/dataset_1 | oracle | 3 | 0.127 / 0.213 | 0.017 / 0.044 | 100.0% |
| hidden/dataset_1 | hmm_coarse | 3 | 0.152 / 0.212 | 0.033 / 0.046 | 100.0% |
| hidden/dataset_1 | shared_ar1 | 3 | 0.142 / 0.527 | 0.029 / 0.090 | 66.7% |
| hidden/dataset_1 | mmpp | 3 | 0.141 / 0.216 | 0.025 / 0.045 | 100.0% |
| hidden/dataset_1 | indep_hmm | 3 | 2.853 / 3.928 | 0.320 / 0.374 | 0.0% |
| hidden/dataset_1 | smoother_1p5min | 3 | 1.756 / 2.700 | 0.239 / 0.292 | 0.0% |
| hidden/dataset_1 | smoother_1min | 3 | 1.408 / 2.205 | 0.205 / 0.256 | 0.0% |
| hidden/dataset_2 | oracle | 3 | 0.218 / 0.269 | 0.029 / 0.044 | 100.0% |
| hidden/dataset_2 | hmm_coarse | 3 | 0.218 / 0.265 | 0.029 / 0.036 | 100.0% |
| hidden/dataset_2 | shared_ar1 | 3 | 0.518 / 0.609 | 0.071 / 0.071 | 33.3% |
| hidden/dataset_2 | mmpp | 3 | 0.197 / 0.369 | 0.022 / 0.060 | 100.0% |
| hidden/dataset_2 | indep_hmm | 3 | 2.212 / 2.558 | 0.229 / 0.246 | 0.0% |
| hidden/dataset_2 | smoother_1p5min | 3 | 1.347 / 1.864 | 0.156 / 0.182 | 0.0% |
| hidden/dataset_2 | smoother_1min | 3 | 1.059 / 1.566 | 0.130 / 0.160 | 0.0% |
| hidden/dataset_3 | oracle | 3 | 0.114 / 0.214 | 0.038 / 0.039 | 100.0% |
| hidden/dataset_3 | hmm_coarse | 3 | 0.148 / 0.171 | 0.042 / 0.051 | 100.0% |
| hidden/dataset_3 | shared_ar1 | 3 | 0.234 / 0.249 | 0.077 / 0.082 | 100.0% |
| hidden/dataset_3 | mmpp | 3 | 0.133 / 0.203 | 0.044 / 0.046 | 100.0% |
| hidden/dataset_3 | indep_hmm | 3 | 1.703 / 1.968 | 0.438 / 0.454 | 0.0% |
| hidden/dataset_3 | smoother_1p5min | 3 | 1.418 / 2.839 | 0.323 / 0.500 | 0.0% |
| hidden/dataset_3 | smoother_1min | 3 | 0.838 / 2.376 | 0.222 / 0.454 | 0.0% |
| hidden/dataset_4 | oracle | 3 | 0.048 / 0.101 | 0.014 / 0.024 | 100.0% |
| hidden/dataset_4 | hmm_coarse | 3 | 0.215 / 0.244 | 0.047 / 0.060 | 100.0% |
| hidden/dataset_4 | shared_ar1 | 3 | 0.124 / 0.125 | 0.031 / 0.034 | 100.0% |
| hidden/dataset_4 | mmpp | 3 | 0.129 / 0.141 | 0.032 / 0.035 | 100.0% |
| hidden/dataset_4 | indep_hmm | 3 | 2.810 / 2.900 | 0.406 / 0.444 | 0.0% |
| hidden/dataset_4 | smoother_1p5min | 3 | 2.000 / 2.032 | 0.316 / 0.348 | 0.0% |
| hidden/dataset_4 | smoother_1min | 3 | 1.096 / 1.265 | 0.226 / 0.231 | 0.0% |
| hidden/dataset_5 | oracle | 3 | 0.206 / 0.210 | 0.039 / 0.042 | 100.0% |
| hidden/dataset_5 | hmm_coarse | 3 | 0.160 / 0.264 | 0.029 / 0.042 | 100.0% |
| hidden/dataset_5 | shared_ar1 | 3 | 0.145 / 0.500 | 0.029 / 0.071 | 100.0% |
| hidden/dataset_5 | mmpp | 3 | 0.193 / 0.242 | 0.036 / 0.046 | 100.0% |
| hidden/dataset_5 | indep_hmm | 3 | 4.013 / 4.652 | 0.383 / 0.398 | 0.0% |
| hidden/dataset_5 | smoother_1p5min | 3 | 3.402 / 4.107 | 0.344 / 0.361 | 0.0% |
| hidden/dataset_5 | smoother_1min | 3 | 3.006 / 3.676 | 0.317 / 0.339 | 0.0% |
| hidden/dataset_6 | oracle | 3 | 0.130 / 0.225 | 0.029 / 0.053 | 100.0% |
| hidden/dataset_6 | hmm_coarse | 3 | 0.165 / 0.358 | 0.031 / 0.079 | 100.0% |
| hidden/dataset_6 | shared_ar1 | 3 | 0.276 / 0.288 | 0.053 / 0.065 | 100.0% |
| hidden/dataset_6 | mmpp | 3 | 0.106 / 0.303 | 0.028 / 0.070 | 100.0% |
| hidden/dataset_6 | indep_hmm | 3 | 2.760 / 3.671 | 0.356 / 0.422 | 0.0% |
| hidden/dataset_6 | smoother_1p5min | 3 | 1.987 / 2.133 | 0.282 / 0.311 | 0.0% |
| hidden/dataset_6 | smoother_1min | 3 | 1.583 / 1.649 | 0.250 / 0.257 | 0.0% |
