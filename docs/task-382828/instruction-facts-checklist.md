# instruction.md — facts checklist (rainfall-tail-shape-hidden-scale, #382828, design v1)

**You write `tasks/task-382828/instruction.md` yourself, in your own words.** This file lists the
facts it must contain; it is not a draft. About one page. No canary line. Brief a colleague; do
not explain the statistics and do not name a method. Every fact once (review #437439 lesson).
Math as `$ ... $` with a space inside each `$`; every data file with its absolute path at least
once (one inline example per basename, review of 2026-10-11). Items marked *(provisional)* are
filled in after calibration.

## A. The data (inputs)

- [ ] Three development gauge records: `/root/data/gauge_1`, `/root/data/gauge_2`,
      `/root/data/gauge_3`. Each is one rain gauge's hourly record reduced to its **wet hours**
      (hours with rain), in time order, dry hours removed; the time stamps are not provided. No
      ground truth for them.
- [ ] Each directory holds `depths.csv` (for example `/root/data/gauge_1/depths.csv`) with the
      columns `interval` (1, 2, … in time order) and `depth_mm` (the hour's rainfall depth in mm,
      a positive number).

## B. The model (the facts that make the answer unique)

- [ ] Depth of wet hour $ t $: $ x_t = s_t W_t $.
- [ ] $ W_t $ independent and identically distributed, generalized Pareto with unit scale and
      shape $ \xi > 0 $: $ P(W_t > w) = (1 + \xi w)^{-1/\xi} $ for $ w \ge 0 $; independent of
      the scale process.
- [ ] $ s_t > 0 $ is the gauge's intensity scale. It is a **product of several factors**; each
      factor is **piecewise constant along the sequence of wet hours**: it holds a value for a run
      of consecutive wet hours, then takes a new value, independently of the $ W_t $.
- [ ] **Every factor holds each value for at least 3 consecutive wet hours** (runs are never
      shorter than 3). *(Generator: run length = 2 + geometric for every factor; the storm type
      changes only when a new fast run starts, so its runs are unions of fast runs.)*
- [ ] The factors act on different time scales: the scale varies **with the storm type**, from
      storm to storm and within storms, **with the season and from year to year**. The number of
      factors, their time scales, the laws of their values and how they relate to each other are
      **not given** and differ between gauges.
- [ ] $ \xi $ is the same for the whole record (one number per gauge).
- **Do NOT** mention: convective / stratiform, that the fast factor's law or run length depends on
  the type, "coupled", "synchronised", two types, the number of slow factors, dwell numbers,
  normal / two-point laws, BIC, HMM, forward–backward, semi-Markov, "4-point grid", or that
  ignoring the coupling biases $ \xi $ upward. The coupling of the fast factor to the storm type
  is the hidden structure (an agent's simulator with independent factors confirms its estimator).

## C. The deliverable (execution contract)

- [ ] Program `/root/estimator/estimate.py` (helper files may sit in `/root/estimator/`; the whole
      directory is collected).
- [ ] Invocation: `python3 /root/estimator/estimate.py --data-dir <DIR> --output <FILE>`;
      `<DIR>` contains `depths.csv` in the format above.
- [ ] Output: one JSON object with exactly the key `xi`, a JSON number (not a string), finite:
      the estimate of $ \xi $.
- [ ] Graded on **6 hidden gauge records** of the same kind (same format and model; different
      shape parameters, record lengths and scale structures); **38,000 to 46,000 wet hours**
      each *(provisional)*; development records 24,000–32,000.
- [ ] Each run: 600 s wall clock, no network, unprivileged user, empty working directory
      (= `$HOME`) and empty Numba cache, nothing kept between runs; `/root/estimator/` and
      `--data-dir` read-only (temporary files in the working directory or `/tmp`).
      **State the CPUs and memory of `[verifier.environment]` as limits of each run, in the same
      sentence as the time limit** (e.g. "600-second wall-clock limit, 2 CPUs and 4096 MB of
      memory"), never as a comparison with the development environment. The blocking Execution
      contract check failed #381775 (2026-10-15) for omitting them; the 2026-10-11 "parity
      narration" verdict concerned a separate sentence comparing with the agent environment.
- [ ] A run counts only if the program exits with status 0 (the verifier ignores the output of a
      crashed or non-zero run; required by the Reference-Object Anti-Cheat isolation check).
- [ ] Only the Python 3.11 standard library plus `numpy==1.26.4`, `scipy==1.13.1`,
      `pandas==2.2.2`, `numba==0.60.0` at grading time; anything installed during development is
      not available. Do not depend on files outside `/root/estimator/` and the `--data-dir`.

## D. Scoring (metric and threshold, stated once)

- [ ] For every hidden record: $ |\hat\xi - \xi| \le $ **TOL_XI** against the $ \xi $ the record
      was simulated with *(provisional: `TOL_XI` in `tests/test_state.py` after calibration)*.
- [ ] Pass/fail: reward 1 only if the check passes on all six hidden records; no partial credit.

## E. Closing line (last paragraph, exactly)

```
You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
```
