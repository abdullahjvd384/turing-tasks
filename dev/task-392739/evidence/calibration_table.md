tolerances: |dA|<=0.1  |drho|<=0.07  |df|<=0.1

| spec | method | fits | maxA p50 / max | rho p50 / max | maxf p50 / max | dataset pass rate |
|---|---|---|---|---|---|---|
| hidden/dataset_1 | oracle | 3 | 0.022 / 0.037 | 0.020 / 0.028 | 0.032 / 0.034 | 100.0% |
| hidden/dataset_1 | shared_ar1 | 3 | 0.038 / 0.115 | 0.070 / 0.197 | 0.081 / 0.219 | 66.7% |
| hidden/dataset_1 | indep_hmm | 3 | 0.131 / 0.164 | 0.326 / 0.331 | 0.339 / 0.349 | 0.0% |
| hidden/dataset_2 | oracle | 3 | 0.025 / 0.040 | 0.025 / 0.025 | 0.027 / 0.029 | 100.0% |
| hidden/dataset_2 | shared_ar1 | 3 | 0.030 / 0.087 | 0.038 / 0.168 | 0.041 / 0.178 | 66.7% |
| hidden/dataset_2 | indep_hmm | 3 | 0.101 / 0.113 | 0.195 / 0.211 | 0.206 / 0.224 | 0.0% |
| hidden/dataset_3 | oracle | 3 | 0.032 / 0.035 | 0.009 / 0.020 | 0.039 / 0.044 | 100.0% |
| hidden/dataset_3 | shared_ar1 | 3 | 0.049 / 0.061 | 0.007 / 0.015 | 0.055 / 0.066 | 100.0% |
| hidden/dataset_3 | indep_hmm | 3 | 0.250 / 0.252 | 0.190 / 0.204 | 0.365 / 0.386 | 0.0% |
| hidden/dataset_4 | oracle | 3 | 0.037 / 0.050 | 0.041 / 0.042 | 0.048 / 0.076 | 100.0% |
| hidden/dataset_4 | shared_ar1 | 3 | 0.045 / 0.080 | 0.050 / 0.091 | 0.075 / 0.131 | 66.7% |
| hidden/dataset_4 | indep_hmm | 3 | 0.238 / 0.239 | 0.543 / 0.558 | 0.565 / 0.578 | 0.0% |
| hidden/dataset_5 | oracle | 3 | 0.045 / 0.065 | 0.048 / 0.050 | 0.069 / 0.085 | 100.0% |
| hidden/dataset_5 | shared_ar1 | 3 | 0.042 / 0.047 | 0.006 / 0.009 | 0.040 / 0.046 | 100.0% |
| hidden/dataset_5 | indep_hmm | 3 | 0.170 / 0.175 | 0.347 / 0.366 | 0.375 / 0.376 | 0.0% |
| hidden/dataset_6 | oracle | 3 | 0.034 / 0.057 | 0.006 / 0.013 | 0.030 / 0.057 | 100.0% |
| hidden/dataset_6 | shared_ar1 | 3 | 0.056 / 0.059 | 0.042 / 0.058 | 0.063 / 0.076 | 100.0% |
| hidden/dataset_6 | indep_hmm | 3 | 0.185 / 0.205 | 0.347 / 0.348 | 0.342 / 0.367 | 0.0% |

hidden datasets, all fits pooled:
| method | fits | worst maxA | worst rho | worst maxf | dataset pass rate | P(all 6 pass, same replicate) | median signed rho range |
|---|---|---|---|---|---|---|---|
| oracle | 18 | 0.065 | 0.050 | 0.085 | 100.0% | 100% of 3 | -0.048 .. +0.041 |
| shared_ar1 | 18 | 0.115 | 0.197 | 0.219 | 83.3% | 33% of 3 | -0.003 .. +0.070 |
| indep_hmm | 18 | 0.252 | 0.558 | 0.578 | 0.0% | 0% of 3 | +0.190 .. +0.543 |

## Structurally independent comparator (finite-state Markov-modulated shared level)

Same 18 hidden-set replicates (`calibration_mmpp.jsonl`; the reference was refitted alongside and
reproduces its worst errors 0.065 / 0.050 / 0.085 exactly).

| Estimator | Fits | Worst A / abs(rho) / f | Datasets passed | All six passed, same replicate |
|---|---|---|---|---|
| finite-state MMPP level (14 free levels, learned jump distribution) | 18 | 0.068 / 0.076 / 0.089 | 17/18 | 2/3 |

Only miss: hidden/dataset_4 replicate 1, rho error +0.076 (tolerance 0.07). On the six hidden sets
themselves, graded by the real verifier: reward 1, no check failed.

