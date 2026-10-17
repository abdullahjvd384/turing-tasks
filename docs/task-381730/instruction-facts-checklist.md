# instruction.md — facts checklist (hawkes-branching-inference)

**You write instruction.md yourself, in your own words.** This file lists the facts it must
contain; it is not a draft. Keep it to about one page of prose. Do not explain standard Hawkes
theory, do not name a method, and do not mention the U-shape of the background.

File: `tasks/task-381730/instruction.md`
Keep the first line (the `<!-- harbor-canary ... -->` comment) as it is.

## A. The data (inputs)

- [ ] Three development datasets are at `/root/data/dataset_1`, `/root/data/dataset_2`, `/root/data/dataset_3`.
- [ ] Each dataset is order-flow event data for three related instruments over 20 trading sessions.
- [ ] `events.csv` has columns `time` and `instrument`. `time` is seconds since 00:00 of the first day, with millisecond resolution, sorted ascending. `instrument` is an integer label 0, 1 or 2.
- [ ] `sessions.csv` has columns `session`, `open`, `close` (seconds, same clock).
- [ ] `outages.csv` has columns `start`, `end` (seconds). These are recording outages inside sessions.
- [ ] No ground truth is provided for the development datasets.

## B. The model (needed so there is one correct answer) — v5 (2026-10-10)

- [ ] A three-type linear (multivariate) Hawkes process.
- [ ] Kernel from instrument j to instrument i is `A[i][j] * g_j(s)`, `g_j` a probability density of the reaction delay that depends only on the triggering instrument j, so `A[i][j]` = **expected number of instrument-i events directly triggered by one instrument-j event** (row = triggered, column = triggering).
- [ ] The family of `g_j` is stated exactly: proportional to `(1 + s/c_j) ** -(1 + gamma_j)` for `0 <= s <= 600` s, zero beyond, with unknown `c_j > 0` (seconds) and `gamma_j > 0`. (Do NOT add "every triggered event occurs within 10 minutes": review #437439 failed it as a restatement of "zero beyond 600 s".)
- [ ] The intensity is zero outside sessions, and nothing is triggered across the overnight gap.
- [ ] Background rate: does **not** depend on past events. It is the **product of a time-of-day shape and an activity level**:
  - the shape is the same in every session (may differ between instruments and between datasets); no features shorter than about an hour, but it can change by up to about a factor of 2 within the first or the last hour of a session (unchanged from v4);
  - the activity level of each instrument is a **random process that varies within every session**, and **its form is not given**;
  - it does not depend on the events; it is independent between instruments and between sessions; within a dataset its statistical behaviour is the same for every instrument and every session.
  - **Do NOT** mention 15-minute blocks, regimes, switching, Markov, Poisson switch times, persistence, lognormal, "random effects", "hidden Markov", "forward-backward", autocorrelation or how large or how long the swings are. Hiding the form is the difficulty (an agent's simulator then encodes its own guess); the facts above are all that is needed for the answer to be well defined.
- [ ] Outages: the process keeps running (events occur and can trigger later events) but nothing is recorded.

*(v4 wording that is now false: "The activity level of an instrument is constant over each 15-minute block ..." and "Each level is drawn independently ... from one lognormal distribution ...". Claude replaced those two sentences with a minimal factual version on 2026-10-10 — rewrite them in your own words and disclose the AI edit on the submission form.)*

**Say every fact once (review #437439, Writing quality Check 1 FAIL).** The reviewer removes any
sentence whose content follows from an earlier one: "therefore ..." consequences, a definition
repeated in the output bullet (the bullet says "`branching_matrix[i][j]` is the estimate of
$ A[i][j] $", the definition lives in the model paragraph), "fresh working directory" next to
"starts with an empty working directory", "only X are available" next to "do not depend on
packages not listed", "read-only" next to "not next to estimate.py".

## C. The deliverable (execution contract)

- [ ] Write a program at `/root/estimator/estimate.py` (other helper files may sit in `/root/estimator/`; the whole directory is collected).
- [ ] Invocation: `python3 /root/estimator/estimate.py --data-dir <DIR> --output <FILE>`. `<DIR>` contains `events.csv`, `sessions.csv`, `outages.csv` in the format above.
- [ ] It must write a JSON object with exactly these keys:
  - `branching_matrix`: 3x3 list of lists of floats, `branching_matrix[i][j]` as defined in B, all entries ≥ 0.
  - `endogenous_fraction`: list of 3 floats in [0, 1], one per instrument in label order. Define it as the share of the recorded events of that instrument that were triggered by an earlier event of any instrument (recorded or not), as opposed to background arrivals.
- [ ] Grading runs the program on **6 hidden datasets** drawn from the same family (same format, 3 instruments, 20 sessions, same session times, different parameters). Don't reveal anything else about them.
- [ ] Each call has a **600 s** wall-clock limit, runs with **no network**, as an unprivileged user, in a fresh working directory.
- [ ] **Between-run reset, exactly as the verifier does it** (L2 review #459733, 2026-10-17): after each run all of its processes are stopped and every file it created, in the working directory, in `/tmp` or anywhere else, is deleted before the next run. Never the vague "nothing is kept between runs".
- [ ] **A run counts only if the program exits with status 0** (a crash after writing a valid file scores nothing).
- [ ] Only the Python standard library plus `numpy==1.26.4`, `scipy==1.13.1`, `pandas==2.2.2`, `numba==0.60.0` are available at grading time (Python 3.11). Anything else installed during the session will not be available.
- [ ] The program must not depend on files outside `/root/estimator/` and its `--data-dir`.
- [ ] Resources during the session: 2 CPUs, 4 GB RAM.

## D. Scoring (name what is scored AND the thresholds) — v5

- [ ] For every hidden dataset the grader checks: each entry of `branching_matrix` against the true value (absolute error), the spectral radius of the submitted matrix against the true spectral radius (absolute error), and each `endogenous_fraction` against the true realised fraction (absolute error).
- [ ] **State the tolerances** (v5 decision: state the metric and the threshold, hide only the form of the structure): **0.10** for each matrix entry, **0.07** for the spectral radius, **0.10** for each endogenous fraction. They must equal `TOL_A`, `TOL_RHO`, `TOL_F` in `tests/test_state.py` exactly.
- [ ] The outcome is pass/fail. The task passes only if **every** check passes on **every** hidden dataset. There is no partial credit.

## E. Closing line (copy exactly, as the last paragraph)

```
You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
```

## Do NOT include

- the method ("use a time-varying baseline", "EM", "B-splines", "AIC", …)
- that the background is U-shaped or that it is high at the open/close
- test file names, the number of tests, verifier paths, the tolerance values (unless you publish them consistently)
- generic scaffolding like "In this task, you will…"; write it the way you would brief a colleague
