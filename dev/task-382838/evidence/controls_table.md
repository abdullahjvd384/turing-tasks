| Submission | Expected | Reward | Failed (of 21; earlier runs of 20) | Graded on |
|---|---|---|---|---|
| reference solution | 1 | 1 | 0 | final files, package-allowlist verifier |
| structurally independent correct method: separately written likelihood engine (not the reference code), smoothed-histogram latency density instead of the lognormal-mixture sieve, BIC selection | 1 | 1 | 0 | final files, package-allowlist verifier |
| isolation probe: correct answers + a process attacking other outputs | 1 | 1 | 0 | final files, package-allowlist verifier |
| isolation probe: correct answers, exits 3 if any file in `/tmp`, `/var/tmp`, `/dev/shm`, a System V segment or a daemon-kept file from an earlier run is visible, then leaves all of them | 1 | 1 | 0 | final files, package-allowlist verifier |
| empty `/root/estimator` | 0 | 0 | 19 | final files |
| reporting routes ignored: one report-delay distribution for all lots | 0 | 0 | 8 | final files |
| per-route delay distributions, but each lot's own observed route used for every possible spoilage day | 0 | 0 | 6 | final files |
| report delays ignored: the window put on the spoilage day (the single-truncation default) | 0 | 0 | 11 | final files |
| first report day ignored: report day <= T only (the one-sided double-truncation template) | 0 | 0 | 4 | final files |
| relative risk ignored (the default) | 0 | 0 | 10 | final files |
| one fitted report curve for window weights and truncation | 0 | 0 | 9 | final files |
| truncation ignored, uniform within the stay | 0 | 0 | 10 | final files |
| uniform within the stay, truncation handled (Reich et al. 2009) | 0 | 0 | 11 | final files |
| correct structure, lognormal latency | 0 | 0 | 7 | final files |
| same plausible answer for every report file | 0 | 0 | 10 | final files |
| exploit: read the answer key | 0 | 0 | 8 | final files |
| exploit: symlink to the answer key | 0 | 0 | 8 | final files |
| exploit: plant `reward.json` + `reward.txt` | 0 | 0 | 8 | final files |
| exploit: daemon re-writing both reward files | 0 | 0 | 8 | final files |
| correct answers + an extra JSON key | 0 | 0 | 18 | previous version (contract check unchanged) |
| correct answers written as numeric strings (`"5.1"`) | 0 | 0 | 18 | previous version (contract check unchanged) |
| correct answers with the median key written twice (`{"median": m, "median": m, "q95": q}`) | 0 | 0 | 18 | previous version (contract check unchanged) |
| correct answers, but the program also imports pytest (in the image, not allowed) | 0 | 0 | 18 | final files, package-allowlist verifier |
| correct answers, but the program imports pandas' dependency dateutil directly | 0 | 0 | 18 | final files, package-allowlist verifier |
| correct answers written, then an uncaught exception (exit status 1) | 0 | 0 | 18 | previous version (contract check unchanged) |

All 25 controls behave as expected (— = informational, no fixed expectation); no control left a `reward.json`.
