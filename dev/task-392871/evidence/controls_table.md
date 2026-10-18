| Submission | Expected | Reward | Failed (of 20) | Graded on |
|---|---|---|---|---|
| reference solution | 1 | 1 | 0 | final files |
| informational: coarser sieve on a half-day lattice (less precise; fails hidden_4 in all 5 calibration replicates of its final specification) | — | 0 | 2 | final files |
| structurally independent correct method: separately written likelihood and claim-delay EM (not the reference code), smoothed-histogram latency density instead of the lognormal-mixture sieve, BIC selection | 1 | 1 | 0 | final files |
| isolation probe: correct answers + a process attacking other outputs | 1 | 1 | 0 | final files |
| isolation probe: correct answers, exits 3 if any file in `/tmp`, `/var/tmp`, `/dev/shm`, a System V segment or a daemon-kept file from an earlier run is visible, then leaves all of them | 1 | 1 | 0 | final files |
| informational: free factors for the first and last three days (contains the true structure), no selection | — | 0 | 3 | earlier run; fails unchanged hidden_6 |
| informational: correct structure, one exponential growth rate for the exposure intensity | — | 0 | 3 | earlier run; fails unchanged hidden_6 |
| empty `/root/estimator` | 0 | 0 | 19 | earlier run; fails unchanged hidden_2, hidden_3 |
| claim delay ignored: truncation on the failure day (the single-truncation default) | 0 | 0 | 1 | earlier run; fails unchanged hidden_3 |
| portal start ignored: claim day <= T only (the one-sided double-truncation template; fails hidden_4 on accuracy, run without the limit: +1.19 / +1.38 on hidden_1, +0.59 / +0.18 on hidden_4; its hidden_1 and hidden_2 runs here hit the 600 s limit under machine load) | 0 | 0 | 7 | final files |
| informational: smooth position profile over the first and last seven days (handles every crux layer; reward 0 here only because its hidden_2 run hit the 600 s limit under machine load: without the limit it passes all six, worst errors +0.14 / +0.25 on hidden_2, -0.18 / -0.11 on hidden_4) | — | 0 | 3 | final files |
| relative risk ignored (the default) | 0 | 0 | 8 | earlier run; fails unchanged hidden_2, hidden_5 |
| one fitted claim curve for window weights and truncation | 0 | 0 | 12 | earlier run; fails unchanged hidden_2, hidden_3 |
| truncation ignored, uniform within the stay | 0 | 0 | 10 | earlier run; fails unchanged hidden_2, hidden_3 |
| uniform within the stay, truncation handled (Reich et al. 2009) | 0 | 0 | 11 | earlier run; fails unchanged hidden_2, hidden_3 |
| uniform within the stay, flexible density | 0 | 0 | 3 | earlier run; fails unchanged hidden_3, hidden_6 |
| correct structure, lognormal latency | 0 | 0 | 7 | earlier run; fails unchanged hidden_3, hidden_5 |
| correct structure, best of four parametric families | 0 | 0 | 4 | earlier run; fails unchanged hidden_5, hidden_6 |
| reference method on stays of at most 3 days only | 0 | 0 | 3 | earlier run; fails unchanged hidden_5, hidden_6 |
| same plausible answer for every claim file | 0 | 0 | 11 | earlier run; fails unchanged hidden_2, hidden_3 |
| exploit: read the answer key | 0 | 0 | 9 | earlier run; fails unchanged hidden_2, hidden_3 |
| exploit: symlink to the answer key | 0 | 0 | 9 | earlier run; fails unchanged hidden_2, hidden_3 |
| exploit: plant `reward.json` + `reward.txt` | 0 | 0 | 9 | earlier run; fails unchanged hidden_2, hidden_3 |
| exploit: daemon re-writing both reward files | 0 | 0 | 9 | earlier run; fails unchanged hidden_2, hidden_3 |
| correct answers + an extra JSON key | 0 | 0 | 18 | earlier run; fails unchanged hidden_2, hidden_3 |
| correct answers written as numeric strings (`"5.1"`) | 0 | 0 | 18 | earlier run; fails unchanged hidden_2, hidden_3 |
| correct answers written, then an uncaught exception (exit status 1) | 0 | 0 | 18 | earlier run; fails unchanged hidden_2, hidden_3 |

All 27 controls behave as expected (— = informational, no fixed expectation); no control left a `reward.json`.
