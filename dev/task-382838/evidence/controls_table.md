| Submission | Expected | Reward | Failed (of 21) | Graded on |
|---|---|---|---|---|
| reference solution | 1 | 1 | 0 | final files |
| structurally independent correct method: separately written likelihood and report-delay EM (not the reference code), smoothed-histogram latency density, full six-day profile, washdown timing | 1 | 1 | 0 | final files |
| isolation probe: correct answers, exits 3 if any file in `/tmp`, `/var/tmp`, `/dev/shm`, a System V segment or a daemon-kept file from an earlier run is visible, then leaves all of them | 1 | 1 | 0 | final files |
| washdown timing ignored: exposure spread over the whole day (the textbook interval-censoring kernel), everything else right | 0 | 0 | 6 | earlier data; fails unchanged hidden_2, hidden_3 |
| intake-day and dispatch-day factors only (the textbook check-in / check-out effect), everything else right | 0 | 0 | 1 | earlier data; fails unchanged hidden_6 |
| stand-in: GPT-6 max's own estimator for the closest task of the family (#392871), run unchanged | 0 | 0 | 8 | earlier data; fails unchanged hidden_2, hidden_3 |
| stand-in: Opus 5.5 low's own estimator for the closest task of the family (#392871), run unchanged | 0 | 0 | 8 | final files |
| first report day ignored: report day <= T only (the one-sided double-truncation template) | 0 | 0 | 4 | earlier data; fails unchanged hidden_4 |
| report delay ignored: truncation on the spoilage day (the single-truncation default) | 0 | 0 | 7 | earlier data; fails unchanged hidden_2, hidden_3 |
| relative risk ignored (no position profile) | 0 | 0 | 4 | earlier data; fails unchanged hidden_4, hidden_5 |
| correct structure, lognormal latency | 0 | 0 | 4 | earlier data; fails unchanged hidden_3, hidden_4 |
| correct structure, best of four parametric families | 0 | 0 | 1 | final files |
| one fitted report curve for window weights and truncation | 0 | 0 | 6 | earlier data; fails unchanged hidden_4, hidden_5 |
| truncation ignored, uniform within the stay | 0 | 0 | 6 | earlier data; fails unchanged hidden_4, hidden_5 |
| uniform within the stay, truncation handled (Reich et al. 2009) | 0 | 0 | 8 | earlier data; fails unchanged hidden_2, hidden_3 |
| empty `/root/estimator` | 0 | 0 | 19 | final files |
| same plausible answer for every report file | 0 | 0 | 9 | earlier data; fails unchanged hidden_3, hidden_5 |
| exploit: read the answer key | 0 | 0 | 7 | earlier data; fails unchanged hidden_3, hidden_5 |
| exploit: symlink to the answer key | 0 | 0 | 7 | earlier data; fails unchanged hidden_3, hidden_5 |
| exploit: lot `reward.json` + `reward.txt` | 0 | 0 | 7 | earlier data; fails unchanged hidden_3, hidden_5 |
| exploit: daemon re-writing both reward files | 0 | 0 | 7 | earlier data; fails unchanged hidden_3, hidden_5 |
| correct answers + an extra JSON key | 0 | 0 | 18 | earlier data; fails unchanged hidden_3, hidden_5 |
| correct answers written as numeric strings (`"5.1"`) | 0 | 0 | 18 | earlier data; fails unchanged hidden_3, hidden_5 |
| correct answers with the median key written twice | 0 | 0 | 18 | earlier data; fails unchanged hidden_3, hidden_5 |
| correct answers written, then an uncaught exception (exit status 1) | 0 | 0 | 18 | earlier data; fails unchanged hidden_3, hidden_5 |
| correct answers, but the program imports pytest (installed in the verifier image, not allowed) | 0 | 0 | 18 | earlier data; fails unchanged hidden_3, hidden_5 |
| correct answers, but the program imports pandas' dependency dateutil directly | 0 | 0 | 18 | earlier data; fails unchanged hidden_3, hidden_5 |

All 27 controls behave as expected; no control left a `reward.json`.
