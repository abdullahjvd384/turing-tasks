tolerances: |dA|<=0.1  |drho|<=0.07  |df|<=0.1

| spec | method | fits | maxA p50 / max | rho p50 / max | maxf p50 / max | dataset pass rate |
|---|---|---|---|---|---|---|
| dev/dataset_1 | oracle | 7 | 0.022 / 0.037 | 0.005 / 0.020 | 0.024 / 0.030 | 100.0% |
| dev/dataset_1 | fixed_effects | 7 | 0.087 / 0.105 | 0.109 / 0.117 | 0.121 / 0.137 | 0.0% |
| dev/dataset_1 | session_level | 7 | 0.143 / 0.179 | 0.133 / 0.173 | 0.153 / 0.191 | 0.0% |
| dev/dataset_1 | re_expmix | 7 | 0.058 / 0.073 | 0.039 / 0.059 | 0.064 / 0.123 | 85.7% |
| dev/dataset_1 | re_gamma | 7 | 0.022 / 0.038 | 0.005 / 0.022 | 0.025 / 0.028 | 100.0% |
| dev/dataset_2 | oracle | 7 | 0.032 / 0.046 | 0.012 / 0.016 | 0.026 / 0.056 | 100.0% |
| dev/dataset_2 | fixed_effects | 7 | 0.114 / 0.128 | 0.128 / 0.132 | 0.141 / 0.154 | 0.0% |
| dev/dataset_2 | session_level | 7 | 0.067 / 0.105 | 0.045 / 0.061 | 0.068 / 0.093 | 85.7% |
| dev/dataset_2 | re_expmix | 7 | 0.033 / 0.051 | 0.009 / 0.035 | 0.029 / 0.070 | 100.0% |
| dev/dataset_2 | re_gamma | 7 | 0.032 / 0.046 | 0.012 / 0.016 | 0.026 / 0.056 | 100.0% |
| dev/dataset_3 | oracle | 6 | 0.028 / 0.043 | 0.016 / 0.052 | 0.025 / 0.047 | 100.0% |
| dev/dataset_3 | fixed_effects | 6 | 0.074 / 0.088 | 0.057 / 0.068 | 0.106 / 0.114 | 16.7% |
| dev/dataset_3 | session_level | 6 | 0.129 / 0.178 | 0.170 / 0.186 | 0.166 / 0.190 | 0.0% |
| dev/dataset_3 | re_expmix | 6 | 0.046 / 0.076 | 0.067 / 0.148 | 0.047 / 0.103 | 50.0% |
| dev/dataset_3 | re_gamma | 6 | 0.028 / 0.044 | 0.017 / 0.051 | 0.024 / 0.047 | 100.0% |
| hidden/dataset_1 | oracle | 20 | 0.023 / 0.045 | 0.011 / 0.031 | 0.027 / 0.049 | 100.0% |
| hidden/dataset_1 | fixed_effects | 20 | 0.091 / 0.101 | 0.111 / 0.126 | 0.121 / 0.137 | 0.0% |
| hidden/dataset_1 | session_level | 7 | 0.175 / 0.190 | 0.175 / 0.187 | 0.199 / 0.211 | 0.0% |
| hidden/dataset_1 | re_expmix | 6 | 0.032 / 0.056 | 0.023 / 0.042 | 0.038 / 0.068 | 100.0% |
| hidden/dataset_1 | re_gamma | 7 | 0.029 / 0.039 | 0.014 / 0.019 | 0.025 / 0.036 | 100.0% |
| hidden/dataset_2 | oracle | 20 | 0.026 / 0.057 | 0.007 / 0.026 | 0.025 / 0.044 | 100.0% |
| hidden/dataset_2 | fixed_effects | 20 | 0.140 / 0.164 | 0.113 / 0.139 | 0.146 / 0.162 | 0.0% |
| hidden/dataset_2 | session_level | 7 | 0.059 / 0.067 | 0.046 / 0.056 | 0.058 / 0.078 | 100.0% |
| hidden/dataset_2 | re_expmix | 6 | 0.035 / 0.046 | 0.013 / 0.033 | 0.032 / 0.083 | 100.0% |
| hidden/dataset_2 | re_gamma | 7 | 0.027 / 0.037 | 0.008 / 0.026 | 0.025 / 0.044 | 100.0% |
| hidden/dataset_3 | oracle | 20 | 0.032 / 0.092 | 0.012 / 0.049 | 0.027 / 0.091 | 100.0% |
| hidden/dataset_3 | fixed_effects | 20 | 0.102 / 0.136 | 0.132 / 0.167 | 0.138 / 0.151 | 0.0% |
| hidden/dataset_3 | session_level | 7 | 0.545 / 0.580 | 0.148 / 0.161 | 0.523 / 0.566 | 0.0% |
| hidden/dataset_3 | re_expmix | 6 | 0.052 / 0.114 | 0.020 / 0.046 | 0.064 / 0.114 | 83.3% |
| hidden/dataset_3 | re_gamma | 7 | 0.024 / 0.098 | 0.014 / 0.051 | 0.028 / 0.096 | 100.0% |
| hidden/dataset_4 | oracle | 20 | 0.025 / 0.055 | 0.010 / 0.038 | 0.026 / 0.048 | 100.0% |
| hidden/dataset_4 | fixed_effects | 20 | 0.072 / 0.097 | 0.079 / 0.097 | 0.083 / 0.100 | 10.0% |
| hidden/dataset_4 | session_level | 5 | 0.316 / 0.372 | 0.315 / 0.376 | 0.348 / 0.389 | 0.0% |
| hidden/dataset_4 | re_expmix | 5 | 0.048 / 0.107 | 0.053 / 0.073 | 0.095 / 0.137 | 60.0% |
| hidden/dataset_4 | re_gamma | 5 | 0.026 / 0.049 | 0.011 / 0.026 | 0.028 / 0.047 | 100.0% |
| hidden/dataset_5 | oracle | 20 | 0.025 / 0.040 | 0.012 / 0.021 | 0.021 / 0.045 | 100.0% |
| hidden/dataset_5 | fixed_effects | 20 | 0.099 / 0.119 | 0.112 / 0.123 | 0.120 / 0.140 | 0.0% |
| hidden/dataset_5 | session_level | 7 | 0.167 / 0.210 | 0.170 / 0.178 | 0.187 / 0.207 | 0.0% |
| hidden/dataset_5 | re_expmix | 6 | 0.029 / 0.049 | 0.012 / 0.025 | 0.032 / 0.046 | 100.0% |
| hidden/dataset_5 | re_gamma | 7 | 0.028 / 0.038 | 0.011 / 0.017 | 0.019 / 0.031 | 100.0% |
| hidden/dataset_6 | oracle | 20 | 0.021 / 0.065 | 0.008 / 0.024 | 0.023 / 0.053 | 100.0% |
| hidden/dataset_6 | fixed_effects | 20 | 0.044 / 0.078 | 0.055 / 0.069 | 0.068 / 0.094 | 100.0% |
| hidden/dataset_6 | session_level | 6 | 0.037 / 0.049 | 0.050 / 0.057 | 0.061 / 0.069 | 100.0% |
| hidden/dataset_6 | re_expmix | 6 | 0.029 / 0.052 | 0.013 / 0.027 | 0.036 / 0.045 | 100.0% |
| hidden/dataset_6 | re_gamma | 6 | 0.017 / 0.025 | 0.006 / 0.010 | 0.021 / 0.033 | 100.0% |

hidden datasets, all fits pooled:
| method | fits | worst maxA | worst rho | worst maxf | dataset pass rate | P(all 6 pass, same replicate) | median signed rho range |
|---|---|---|---|---|---|---|---|
| oracle | 120 | 0.092 | 0.049 | 0.091 | 100.0% | 100% of 20 | -0.008 .. +0.010 |
| fixed_effects | 120 | 0.164 | 0.167 | 0.162 | 18.3% | 0% of 20 | -0.132 .. -0.055 |
| session_level | 39 | 0.580 | 0.376 | 0.566 | 33.3% | 0% of 5 | +0.046 .. +0.315 |
| re_expmix | 35 | 0.114 | 0.073 | 0.137 | 91.4% | 40% of 5 | +0.003 .. +0.053 |
| re_gamma | 39 | 0.098 | 0.051 | 0.096 | 100.0% | 100% of 5 | -0.005 .. +0.011 |
