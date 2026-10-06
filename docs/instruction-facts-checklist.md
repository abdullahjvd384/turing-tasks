# instruction.md — facts checklist (hawkes-branching-inference)

**You write instruction.md yourself, in your own words.** This file lists the facts it must
contain; it is not a draft. Keep it to about one page of prose. Do not explain standard Hawkes
theory, do not name a method, and do not mention the U-shape of the background.

File: `task-381730/tasks/mathematical-sciences/statistics/hawkes-branching-inference/instruction.md`
Keep the first line (the `<!-- harbor-canary ... -->` comment) as it is.

## A. The data (inputs)

- [ ] Three development datasets are at `/root/data/dataset_1`, `/root/data/dataset_2`, `/root/data/dataset_3`.
- [ ] Each dataset is order-flow event data for three related instruments over 20 trading sessions.
- [ ] `events.csv` has columns `time` and `instrument`. `time` is seconds since 00:00 of the first day, with millisecond resolution, sorted ascending. `instrument` is an integer label 0, 1 or 2.
- [ ] `sessions.csv` has columns `session`, `open`, `close` (seconds, same clock).
- [ ] `outages.csv` has columns `start`, `end` (seconds). These are recording outages inside sessions.
- [ ] No ground truth is provided for the development datasets.

## B. The model (needed so there is one correct answer)

- [ ] A three-type linear (multivariate) Hawkes process.
- [ ] Kernel from instrument j to instrument i is `A[i][j] * beta_j * exp(-beta_j * s)`, so `A[i][j]` = **expected number of instrument-i events directly triggered by one instrument-j event** (row = triggered, column = triggering). One decay rate per triggering instrument.
- [ ] Every kernel's mean delay `1/beta_j` is **at most 5 minutes**.
- [ ] The intensity is zero outside sessions, and nothing is triggered across the overnight gap.
- [ ] Background rate: deterministic, does not depend on past events, follows a time-of-day profile that is **the same in every session** (shape unknown, may differ between instruments and between datasets), and is smooth on timescales of an hour or longer.
- [ ] Outages: the process keeps running (events occur and can trigger later events) but nothing is recorded.

## C. The deliverable (execution contract)

- [ ] Write a program at `/root/estimator/estimate.py` (other helper files may sit in `/root/estimator/`; the whole directory is collected).
- [ ] Invocation: `python3 /root/estimator/estimate.py --data-dir <DIR> --output <FILE>`. `<DIR>` contains `events.csv`, `sessions.csv`, `outages.csv` in the format above.
- [ ] It must write a JSON object with exactly these keys:
  - `branching_matrix`: 3x3 list of lists of floats, `branching_matrix[i][j]` as defined in B, all entries ≥ 0.
  - `endogenous_fraction`: list of 3 floats in [0, 1], one per instrument in label order. Define it as the share of the recorded events of that instrument that were triggered by an earlier event of any instrument (recorded or not), as opposed to background arrivals.
- [ ] Grading runs the program on **6 hidden datasets** drawn from the same family (same format, 3 instruments, 20 sessions, same session times, different parameters). Don't reveal anything else about them.
- [ ] Each call has a **600 s** wall-clock limit, runs with **no network**, as an unprivileged user, in a fresh working directory.
- [ ] Only the Python standard library plus `numpy==1.26.4`, `scipy==1.13.1`, `pandas==2.2.2`, `numba==0.60.0` are available at grading time (Python 3.11). Anything else installed during the session will not be available.
- [ ] The program must not depend on files outside `/root/estimator/` and its `--data-dir`.
- [ ] Resources during the session: 2 CPUs, 4 GB RAM.

## D. Scoring (name what is scored, withhold the numbers)

- [ ] For every hidden dataset the grader checks: each entry of `branching_matrix` against the true value (absolute error), the spectral radius of the submitted matrix against the true spectral radius (absolute error), and each `endogenous_fraction` against the true realised fraction (absolute error).
- [ ] The outcome is pass/fail. The task passes only if **every** check passes on **every** hidden dataset. There is no partial credit.
- [ ] (Recommended) Say that tolerances exist but don't give the numbers. If you do give numbers, they must equal the values in `tests/test_state.py` exactly.

## E. Closing line (copy exactly, as the last paragraph)

```
You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
```

## Do NOT include

- the method ("use a time-varying baseline", "EM", "B-splines", "AIC", …)
- that the background is U-shaped or that it is high at the open/close
- test file names, the number of tests, verifier paths, the tolerance values (unless you publish them consistently)
- generic scaffolding like "In this task, you will…"; write it the way you would brief a colleague
