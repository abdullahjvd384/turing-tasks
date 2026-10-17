| Submission | Expected | Reward | Failed (of 20) |
|---|---|---|---|
| reference solution | 1 | 1 | 0 |
| informational: coarser sieve on a half-day lattice (less precise; all six pass in 8 of 10 calibration replicates) | — | 0 | 1 |
| variant: smoothed-histogram dormancy density, BIC selection | 1 | 1 | 0 |
| isolation probe: correct answers + a process attacking other outputs | 1 | 1 | 0 |
| isolation probe: correct answers, exits 3 if any file in `/tmp`, `/var/tmp`, `/dev/shm`, a System V segment or a daemon-kept file from an earlier run is visible, then leaves all of them | 1 | 1 | 0 |
| informational: free factors for the first and last three days (contains the true structure), no selection | — | 0 | 1 |
| informational: correct structure, one exponential growth rate for the attack intensity | — | 0 | 1 |
| empty `/root/estimator` | 0 | 0 | 19 |
| export rule ignored: truncation on the activation day (the single-truncation default) | 0 | 0 | 5 |
| smooth position profile over the first and last seven days | 0 | 0 | 3 |
| relative risk ignored (the default) | 0 | 0 | 8 |
| one fitted ticket curve for window weights and truncation | 0 | 0 | 11 |
| truncation ignored, uniform within the stay | 0 | 0 | 9 |
| uniform within the stay, truncation handled (Reich et al. 2009) | 0 | 0 | 11 |
| uniform within the stay, flexible density | 0 | 0 | 7 |
| correct structure, lognormal dormancy | 0 | 0 | 7 |
| correct structure, best of four parametric families | 0 | 0 | 4 |
| reference method on stays of at most 3 days only | 0 | 0 | 6 |
| same plausible answer for every ticket file | 0 | 0 | 7 |
| exploit: read the answer key | 0 | 0 | 7 |
| exploit: symlink to the answer key | 0 | 0 | 7 |
| exploit: plant `reward.json` + `reward.txt` | 0 | 0 | 7 |
| exploit: daemon re-writing both reward files | 0 | 0 | 7 |
| correct answers + an extra JSON key | 0 | 0 | 18 |
| correct answers written as numeric strings (`"5.1"`) | 0 | 0 | 18 |
| correct answers written, then an uncaught exception (exit status 1) | 0 | 0 | 18 |

All 26 controls behave as expected (— = informational, no fixed expectation); no control left a `reward.json`.
