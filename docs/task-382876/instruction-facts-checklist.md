# instruction.md — facts checklist (incubation-period-truncated-linelist, #382876)

**You write `tasks/task-382876/instruction.md` yourself, in your own words.** This file lists the
facts it must contain; it is not a draft. About one page of prose. No canary line. Brief a
colleague; do not explain the statistics and do not name a method.

## A. The data (inputs)

- [ ] Three development line lists: `/root/data/outbreak_1`, `/root/data/outbreak_2`,
      `/root/data/outbreak_3`. Each is one outbreak of an emerging respiratory infection.
- [ ] Each directory has `cases.csv` (e.g. `/root/data/outbreak_1/cases.csv`) with columns
      `case_id`, `exposure_start`, `exposure_end`, `onset`, and `study.json`
      (e.g. `/root/data/outbreak_1/study.json`) with one key, `study_end_day` (the integer $ T $).
- [ ] Days are integers counted from day 0 of the outbreak; day $ d $ is the interval
      $ [d, d+1) $ (midnight to midnight).
- [ ] The infection happened at some moment during days `exposure_start` … `exposure_end`
      (inclusive), i.e. in $ [\text{exposure\_start}, \text{exposure\_end} + 1) $.
      $ 0 \le $ `exposure_start` $ \le $ `exposure_end` $ \le $ `onset`.
- [ ] `onset` is the day symptoms began.
- [ ] No ground truth is given for the development line lists.

## B. How the data arose (the facts that make the answer unique)

- [ ] Inclusion: a case can be in the list only if its onset day is $ \le T $. The list is a random
      sample of those cases; every such case had the same chance to be listed, whatever its dates.
- [ ] Infections occurred over time according to the outbreak's epidemic curve (the infection rate
      over calendar time), which is **not given**. It starts at day 0 and is smooth: its growth
      rate (the derivative of the log infection rate) stays between about −0.15 and +0.30 per day
      and changes by at most about 0.2 per day within any 7 days.
      *(Measured from the generator: −0.12 … +0.25; at most 0.031 per day per day; at most 0.19
      over 7 days.)*
- [ ] Incubation periods (infection to symptom onset) are independent between cases and
      independent of the infection time and of the exposure window. Their distribution is
      continuous, **its family is not given**, and no incubation period exceeds 21 days.
- [ ] The windows: for each case, the period during which infection was possible was recorded
      independently of when within it the infection happened and of the incubation period, and it
      always contains the infection time. The recorded window is that period **cut to start no
      earlier than day 0 and to end no later than the onset day** (so `exposure_end` = onset can
      mean "cut at onset"). State this as a fact about the recording; do **not** add "so the
      infection time is uniform in the window" or anything about what it implies.
      *(Why it must be stated: the blind low-effort trial noticed that 20–46% of windows end on the
      onset day and read the old wording "recording does not depend on the incubation period" as
      contradicted by the data. With the cut, the recorded end depends on the onset.)*
- **Do NOT** mention: exponential growth, logistic steps, which families occur (Weibull, gamma,
  mixtures …), "uniform", "Reich", "coarseDataTools", "NPMLE", "sieve", "spline", forward or
  backward delays, the 8% early-infection design rule, or that the curve matters inside the
  window. Hiding these is the difficulty; the facts above are all that is needed for the answer
  to be well defined.

## C. The deliverable (execution contract)

- [ ] Program at `/root/estimator/estimate.py` (helper files may sit in `/root/estimator/`; the
      whole directory is collected).
- [ ] Invocation: `python3 /root/estimator/estimate.py --data-dir <DIR> --output <FILE>`;
      `<DIR>` contains `cases.csv` and `study.json` in the format above.
- [ ] Output: one JSON object with exactly two keys, `median` and `q95`, both JSON numbers (not
      strings), in days: the median and the 95th percentile of the incubation-period
      distribution (not of the listed cases' delays). Finite, $ 0 < $ `median` $ < $ `q95`.
- [ ] Graded on **6 hidden line lists** of the same kind (same format and day convention;
      different epidemic curves, incubation distributions and exposure-window patterns;
      1,200–2,800 cases each, $ T $ between 50 and 58, windows 1–21 days wide). Dev lists:
      1,200–1,900 cases. *(Check the final numbers after calibration.)*
- [ ] Each run: 600 s wall clock, 2 CPUs, 4 GB, no network, unprivileged user, empty working
      directory (= `$HOME`), nothing kept between runs; `/root/estimator/` and `--data-dir`
      read-only (temp files in the working directory or `/tmp`).
- [ ] Only the standard library plus `numpy==1.26.4`, `scipy==1.13.1`, `pandas==2.2.2`,
      `numba==0.60.0` at grading time (Python 3.11); anything installed during development is not
      available. Do not depend on files outside `/root/estimator/` and the `--data-dir`.

## D. Scoring (metric and threshold, stated once)

- [ ] For every hidden line list: |`median` − true median| ≤ **TOL_MEDIAN** days and
      |`q95` − true 95th percentile| ≤ **TOL_Q95** days (values from `tests/test_state.py` after
      calibration).
- [ ] Pass/fail: reward 1 only if both checks pass on all six hidden line lists; no partial
      credit.

## E. Closing line (last paragraph, exactly)

```
You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
```

## Say every fact once (review #437439 lesson)

No "therefore" consequences, no definition repeated in the output bullet, no "fresh working
directory" next to "empty working directory", no "read-only" next to "do not write next to
estimate.py". Math as `$ ... $` with a space inside each `$`; data files with absolute paths.
