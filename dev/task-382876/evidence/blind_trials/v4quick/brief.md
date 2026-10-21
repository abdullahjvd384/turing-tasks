# Incubation Period Estimation from Visitor Line Lists

The three development line lists are located in `C:/Users/abdul/inc_trials/v4quick/data/outbreak_1`, `C:/Users/abdul/inc_trials/v4quick/data/outbreak_2`, and `C:/Users/abdul/inc_trials/v4quick/data/outbreak_3`. Each comes from an outbreak of an emerging respiratory infection in city X and contains exported cases who were infected while visiting the city. No ground truth is provided.

Each directory contains `cases.csv` (for example `C:/Users/abdul/inc_trials/v4quick/data/outbreak_1/cases.csv`) and `study.json` (for example `C:/Users/abdul/inc_trials/v4quick/data/outbreak_1/study.json`). The CSV columns are `case_id`, `arrival`, `departure`, and `onset`. The JSON keys are `study_end_day`, denoted by $ T $, and `last_departure_day`, denoted by $ T_B $.

Days are integer indices beginning at day 0 of the outbreak, with day $ d $ representing the interval $ [d, d+1) $. A visitor's stay is $ [\text{arrival}, \text{departure}+1) $, and symptoms begin during the recorded `onset` day. The values satisfy $ 0 \le \text{arrival} \le \text{departure} \le T_B $ and $ \text{arrival} \le \text{onset} \le T $; symptom onset may occur before or after departure.

Visitors chose their arrival dates and stay durations independently of the epidemic and their own infection status. Daily visitor arrivals varied over time, and their counts are not provided. Departures ceased after day $ T_B $ because of a travel ban, and visitors who remained in the city at that point are absent from the line lists.

While a visitor is in city X, their instantaneous infection risk is the city's force of infection at that time, which is unknown, multiplied by a relative risk shared by all visitors in a given line list. The relative risk of a day is the product of an arrival factor, which depends only on the number of days since arrival (0 on the arrival day), and a departure factor, which depends only on the number of days until departure (0 on the departure day). Both factors equal 1 from 6 days on; their values for 0 to 5 days are unknown and their form is not given. The relative risk is never less than one twentieth of its largest value. A visitor's probability of infection is proportional to their total risk over the visit, and infections acquired outside city X did not occur.

The force of infection begins at day 0. Its log-growth rate $ r(t) $ stays between $ -0.1 $ and $ +0.3 $ per day, and $ |r(t) - r(s)| \le 0.15 $ whenever $ |t - s| \le 7 $ days.

Incubation periods, measured from infection to symptom onset, are independent across cases and independent of infection time and length of stay. They follow a continuous distribution whose family is unspecified, with no incubation period exceeding 21 days. Its density $ f(x) $, in units of per day for an incubation period of $ x $ days, is unimodal, satisfies $ |f'(x)| \le 0.3 $ for $ 0 < x < 21 $, and satisfies $ |f''(x)| \le 0.4 $ for $ 1 \le x \le 20 $. Every infected visitor whose symptom-onset day is at or before $ T $ appears in the line list.

Place the program at `C:/Users/abdul/inc_trials/v4quick/estimator/estimate.py`. Helper files may also be placed in `C:/Users/abdul/inc_trials/v4quick/estimator/`, and the entire directory will be collected. Run the program as:

`python3 C:/Users/abdul/inc_trials/v4quick/estimator/estimate.py --data-dir <DIR> --output <FILE>`

The supplied `<DIR>` contains `cases.csv` and `study.json` in the format described above. The output must be one JSON object with exactly two keys, whose values are JSON numbers (not strings): `median`, the median incubation period in days, and `q95`, the 95th percentile in days. Both values must be finite and satisfy $ 0 < \text{median} < \text{q95} $.

The grader uses six hidden line lists from the same general data family, with different epidemic forces, relative-risk functions, visitor counts, stay durations, and incubation distributions. Each hidden list contains 22,000–24,000 cases, with $ T $ between 50 and 58, $ T_B $ between 40 and 44, and stays of 1–21 days. The development lists contain 1,200–1,900 cases.

Each run has a 600-second wall-clock limit, 2 CPUs, 4096 MB of memory and 10240 MB of disk storage, no network access, and runs as an unprivileged user in a fresh working directory, which is also `$HOME`. The Numba cache starts empty. During grading, creating any socket other than a local `AF_UNIX` or `AF_NETLINK` socket fails with a permission error, and so do `io_uring` and 32-bit system calls. After each run, all of its processes are stopped and every file it created, in the working directory, in `/tmp` or anywhere else, is deleted before the next run. A run counts only if the program exits with status 0. The directories `C:/Users/abdul/inc_trials/v4quick/estimator/` and the supplied `--data-dir` are read-only. Temporary and cache files may be written in the working directory, in `/tmp` or anywhere else the unprivileged user can write.

At grading time, only Python 3.11's standard library and `numpy==1.26.4`, `scipy==1.13.1`, `pandas==2.2.2`, and `numba==0.60.0` are available. Packages installed during development will not be available.

For each hidden line list, the grader requires the absolute error of `median` to be at most 0.25 days and that of `q95` to be at most 0.55 days, using the true incubation-distribution quantiles. The task passes only if both estimates meet their respective tolerances on all six hidden line lists. There is no partial credit.

You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.


---
Path mapping for this sandbox: during grading the data directory is /root/data and the program is /root/estimator/estimate.py (run with python3 on Linux); here they are C:/Users/abdul/inc_trials/v4quick/data and C:/Users/abdul/inc_trials/v4quick/estimator. Use `python` (Python 3.11 with numpy 1.26.4, scipy 1.13.1, pandas 2.2.2, numba 0.60.0).
