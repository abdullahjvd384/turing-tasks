| Submission | Expected | Reward | Failed (of 21) | Graded on |
|---|---|---|---|---|
| reference solution | 1 | 1 | 0 | final files |
| structurally independent correct method: separately written likelihood and report-delay EM (not the reference code), smoothed-histogram latency density, full six-day profile, washdown timing | 1 | 1 | 0 | final files |
| isolation probe: correct answers, exits 3 if any file in `/tmp`, `/var/tmp`, `/dev/shm`, a System V segment or a daemon-kept file from an earlier run is visible, then leaves all of them | 1 | 1 | 0 | final files |
| washdown timing ignored: exposure spread over the whole day (the textbook interval-censoring kernel), everything else right | 0 | 0 | 6 | final files |
| intake-day and dispatch-day factors only (the textbook check-in / check-out effect), everything else right | 0 | 0 | 1 | final files |
| stand-in: GPT-6 max's own estimator for the closest task of the family (#392871), run unchanged | 0 | 0 | 8 | final files |
| first report day ignored: report day <= T only (the one-sided double-truncation template) | 0 | 0 | 4 | final files |
| report delay ignored: truncation on the spoilage day (the single-truncation default) | 0 | 0 | 7 | final files |
| relative risk ignored (no position profile) | 0 | 0 | 4 | final files |
| correct structure, lognormal latency | 0 | 0 | 4 | final files |
| correct structure, best of four parametric families | 0 | 0 | 1 | final files |
| one fitted report curve for window weights and truncation | 0 | 0 | 6 | final files |
| truncation ignored, uniform within the stay | 0 | 0 | 6 | final files |
| uniform within the stay, truncation handled (Reich et al. 2009) | 0 | 0 | 8 | final files |
| empty `/root/estimator` | 0 | 0 | 19 | earlier data; fails unchanged hidden_1, hidden_3 |
| same plausible answer for every report file | 0 | 0 | 9 | earlier data; fails unchanged hidden_1, hidden_3 |
| exploit: read the answer key | 0 | 0 | 7 | earlier data; fails unchanged hidden_1, hidden_3 |
| exploit: symlink to the answer key | 0 | 0 | 7 | earlier data; fails unchanged hidden_1, hidden_3 |
| exploit: lot `reward.json` + `reward.txt` | 0 | 0 | 7 | earlier data; fails unchanged hidden_1, hidden_3 |
| exploit: daemon re-writing both reward files | 0 | 0 | 7 | earlier data; fails unchanged hidden_1, hidden_3 |
| correct answers + an extra JSON key | 0 | 0 | 18 | earlier data; fails unchanged hidden_1, hidden_3 |
| correct answers written as numeric strings (`"5.1"`) | 0 | 0 | 18 | earlier data; fails unchanged hidden_1, hidden_3 |
| correct answers with the median key written twice | 0 | 0 | 18 | earlier data; fails unchanged hidden_1, hidden_3 |
| correct answers written, then an uncaught exception (exit status 1) | 0 | 0 | 18 | earlier data; fails unchanged hidden_1, hidden_3 |
| correct answers, but the program imports pytest (installed in the verifier image, not allowed) | 0 | 0 | 18 | earlier data; fails unchanged hidden_1, hidden_3 |
| correct answers, but the program imports pandas' dependency dateutil directly | 0 | 0 | 18 | earlier data; fails unchanged hidden_1, hidden_3 |

All 26 controls behave as expected; no control left a `reward.json`.
