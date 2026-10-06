# instruction.md — facts checklist (#381774 rough-volatility-inference)

**You write instruction.md yourself, in your own words.** This file lists the facts it must
contain; it is not a draft. Keep it to about one page of prose, written the way you would brief a
colleague. Do not name a method, do not explain the theory, and do not mention any of the traps
(measurement error of realized variance, daily averaging, noise, jumps).

File: `tasks/task-381774/instruction.md` (no canary line).

## A. The data (inputs)

- [ ] Three development datasets: `/root/data/dataset_1`, `/root/data/dataset_2`, `/root/data/dataset_3`.
- [ ] Each one is fifteen years (3780 trading days) of one-minute prices of a single asset.
- [ ] File `prices.csv.gz` (gzip-compressed CSV) with columns `day`, `minute`, `price`.
      `day` = trading-day index 0..3779 (consecutive trading days); `minute` = 0..390, minutes
      since the 09:30 open (0 is the open, 390 is the 16:00 close), so 391 prices per day;
      `price` = traded price in dollars, rounded to the cent.
- [ ] No ground truth is provided for the development datasets.

## B. The model (needed so that H is uniquely defined)

- [ ] Time is measured in trading days, and the volatility clock runs **only during trading
      hours**: the overnight period takes no time (one day = 09:30 to 16:00).
- [ ] Within a day the efficient log price is a continuous process with spot volatility
      `sigma_t`, plus occasional **price jumps**. Between the close and the next open the price
      can move (overnight return), and this is not part of the volatility.
- [ ] `sigma_t = c * s(time of day) * exp(X_t)`: `c` is a constant, `s` is a deterministic
      intraday pattern that is **the same every day** (shape not given), and `X` is a
      **stationary fractional Ornstein–Uhlenbeck process**:
      `dX_t = -kappa X_t dt + eta dW^H_t`, `W^H` a fractional Brownian motion with Hurst exponent
      `H`, and unknown `kappa > 0`, `eta > 0`.
- [ ] `H` is the quantity to estimate; it lies strictly between 0 and 1.
- [ ] Recorded prices are the efficient price **contaminated by small independent
      microstructure noise** and rounded to the cent.

(State the noise and the jumps plainly as properties of the data, like the outages in #381730.
Do not say how to deal with them.)

## C. The deliverable (execution contract)

- [ ] Program at `/root/estimator/estimate.py`; helper files may sit in `/root/estimator/`;
      the whole directory is collected.
- [ ] Invocation: `python3 /root/estimator/estimate.py --data-dir <DIR> --output <FILE>`.
      `<DIR>` contains `prices.csv.gz` in the format above.
- [ ] Output: a JSON object with **exactly one key**, `hurst`, whose value is a number
      (the estimate of `H`).
- [ ] Graded on **six hidden datasets** from the same family (same format, fifteen years of one-minute
      prices, different parameters). Don't reveal anything else about them.
- [ ] Each run has a **600 s** wall-clock limit, no network, runs as an unprivileged user in a
      fresh working directory.
- [ ] Only the Python standard library plus `numpy==1.26.4`, `scipy==1.13.1`, `pandas==2.2.2`,
      `numba==0.60.0` are available at grading time. Nothing installed during the session is.
- [ ] The program must not depend on anything outside `/root/estimator/` and its `--data-dir`.

## D. Scoring (name what is scored, withhold the number)

- [ ] For every hidden dataset the grader compares the submitted `hurst` with the true `H`
      using **absolute error** against a fixed tolerance.
- [ ] Pass/fail: the task passes only if **every** hidden dataset passes. No partial credit.
- [ ] (Recommended) say a tolerance exists but don't give the number. If you do give it, it must
      equal `TOL_H` in `tests/test_state.py` exactly.

## E. Closing line (copy exactly, as the last paragraph)

```
You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
```

## Do NOT include

- any method: "realized variance", "variogram", "Whittle", "pre-averaging", "bipower", "GMM"…
- that realized variance is a noisy proxy, or that the daily integral smooths the volatility
- the range or the values of `H` in the hidden datasets (beyond "between 0 and 1")
- the shape of the intraday pattern, noise level, jump frequency
- test file names, verifier paths, the tolerance value (unless published consistently)
- "In this task, you will…" scaffolding
