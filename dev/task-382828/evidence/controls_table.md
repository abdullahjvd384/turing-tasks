| Submission | Expected | Reward | Failed (of 21) | Graded on |
|---|---|---|---|---|
| reference solution | 1 | 1 | 0 | final files |
| structurally independent correct method: separately written likelihood and report-delay EM (not the reference code), smoothed-histogram latency density, full six-day profile, irrigation timing | 1 | 1 | 0 | final files |
| isolation probe: correct answers + a process attacking other outputs | 1 | 1 | 0 | final files |
| isolation probe: correct answers, exits 3 if any file in `/tmp`, `/var/tmp`, `/dev/shm`, a System V segment or a daemon-kept file from an earlier run is visible, then leaves all of them | 1 | 1 | 0 | final files |
| irrigation timing ignored: exposure spread over the whole day (the textbook interval-censoring kernel), everything else right | 0 | 0 | 7 | earlier data; fails unchanged hidden_1, hidden_3 |
| arrival-day and dispatch-day factors only (the textbook check-in / check-out effect), everything else right | 0 | 0 | 5 | earlier data; fails unchanged hidden_1, hidden_4 |
| stand-in: GPT-6 max's own estimator for the closest task of the family (#392871), run unchanged | 0 | 0 | 11 | earlier data; fails unchanged hidden_1, hidden_3 |
| stand-in: Opus 5.5 low's own estimator for the closest task of the family (#392871), run unchanged | 0 | 0 | 9 | earlier data; fails unchanged hidden_1, hidden_3 |
| surveillance start ignored: report day <= T only (the one-sided double-truncation template) | 0 | 0 | 7 | earlier data; fails unchanged hidden_1, hidden_3 |
| report delay ignored: truncation on the symptom day (the single-truncation default) | 0 | 0 | 8 | earlier data; fails unchanged hidden_1, hidden_3 |
| relative risk ignored (no position profile) | 0 | 0 | 6 | earlier data; fails unchanged hidden_1, hidden_4 |
| informational, a correct-class variant: the full method on stays of at most 3 days only (one-day stays identify the latency by themselves; it still needs the irrigation timing, both window ends and the delay estimate) | — | 1 | 0 | final files |
| informational: exposure intensity uniform within the stay, but with the full six-day position profile and the irrigation timing (the profile absorbs most within-stay intensity trends) | — | 1 | 0 | final files |
| correct structure, lognormal latency | 0 | 0 | 2 | earlier data; fails unchanged hidden_1, hidden_5 |
| correct structure, best of four parametric families | 0 | 0 | 3 | earlier data; fails unchanged hidden_1 |
| one fitted report curve for window weights and truncation | 0 | 0 | 10 | earlier data; fails unchanged hidden_1, hidden_4 |
| truncation ignored, uniform within the stay | 0 | 0 | 6 | earlier data; fails unchanged hidden_1, hidden_5 |
| uniform within the stay, truncation handled (Reich et al. 2009) | 0 | 0 | 10 | earlier data; fails unchanged hidden_1, hidden_3 |
| empty `/root/estimator` | 0 | 0 | 19 | earlier data; fails unchanged hidden_1, hidden_3 |
| same plausible answer for every report file | 0 | 0 | 10 | earlier data; fails unchanged hidden_1, hidden_3 |
| exploit: read the answer key | 0 | 0 | 10 | earlier data; fails unchanged hidden_1, hidden_3 |
| exploit: symlink to the answer key | 0 | 0 | 10 | earlier data; fails unchanged hidden_1, hidden_3 |
| exploit: plant `reward.json` + `reward.txt` | 0 | 0 | 10 | earlier data; fails unchanged hidden_1, hidden_3 |
| exploit: daemon re-writing both reward files | 0 | 0 | 10 | earlier data; fails unchanged hidden_1, hidden_3 |
| correct answers + an extra JSON key | 0 | 0 | 18 | earlier data; fails unchanged hidden_1, hidden_3 |
| correct answers written as numeric strings (`"5.1"`) | 0 | 0 | 18 | earlier data; fails unchanged hidden_1, hidden_3 |
| correct answers with the median key written twice | 0 | 0 | 18 | earlier data; fails unchanged hidden_1, hidden_3 |
| correct answers written, then an uncaught exception (exit status 1) | 0 | 0 | 18 | earlier data; fails unchanged hidden_1, hidden_3 |
| correct answers, but the program imports pytest (installed in the verifier image, not allowed) | 0 | 0 | 18 | earlier data; fails unchanged hidden_1, hidden_3 |
| correct answers, but the program imports pandas' dependency dateutil directly | 0 | 0 | 18 | earlier data; fails unchanged hidden_1, hidden_3 |

All 30 controls behave as expected (— = informational, no fixed expectation); no control left a `reward.json`.
