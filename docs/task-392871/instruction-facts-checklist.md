# instruction.md — facts checklist (latent-failure-two-sided-claims-window, #392871)

**You write `tasks/task-392871/instruction.md` yourself, in your own words** (an AI-text detector runs
on it). This lists the facts it must contain; it is not a draft. The best model is your #392870
instruction (same structure, about one page): guest network → service network, device → vehicle,
connect / disconnect → check-in / check-out, infection → exposure (to a faulty fluid batch), dormancy →
latent period (exposure → failure), activation day → failure day, ticket → warranty claim, shutdown →
recall, **plus the new portal-window facts (section B, last items)**. No canary line. Do not explain the
statistics or name a method. Every fact once. Math as `$ ... $` with a space inside each `$` (never in
code spans); every data file with its absolute path at least once. **No hedges** ("approximately",
"about N", "small", "low", "occasional"): exact bounds only. `python tools/make_upload.py --check 392871`
lints all of this.

## A. The data (inputs)

- [ ] Three development claim files: `/root/data/network_1`, `/root/data/network_2`,
      `/root/data/network_3`. Each comes from one incident in which a service network (a group of
      workshops) used a faulty fluid batch; every claimed vehicle was exposed while it was in that
      network. No ground truth.
- [ ] Each directory: `claims.csv` (e.g. `/root/data/network_1/claims.csv`) with columns `claim_id`,
      `check_in`, `check_out`, `failure`, `claim`; and `portal.json` (e.g.
      `/root/data/network_1/portal.json`) with keys `portal_start_day` ($ S $), `export_day` ($ T $)
      and `last_checkout_day` ($ T_B $).
- [ ] Days are integers counted from day 0 of the incident; day $ d $ is $ [d, d+1) $. A vehicle's stay
      is $ [\text{check\_in}, \text{check\_out} + 1) $; the vehicle failed during day `failure`; the
      warranty claim was filed on day `claim`. $ 0 \le $ `check_in` $ \le $ `check_out` $ \le T_B $,
      `check_in` $ \le $ `failure` $ \le $ `claim`, and $ S \le $ `claim` $ \le T $; failure may be
      before or after the check-out.

## B. How the data arose (the facts that make the answer unique)

- [ ] Check-in days and stay lengths were planned without regard to the faulty batch and to whether a
      vehicle would be exposed. How many vehicles checked in each day changed over time and is not
      given. *(Avoid "independent of the arrivals/events".)*
- [ ] Check-outs stopped after day $ T_B $ (a recall); vehicles still in the network then were repaired
      on site and are in no claim file.
- [ ] While in the network, a vehicle's exposure risk at a moment = the network's exposure intensity at
      that moment (not given) × a relative risk shared by all vehicles of a claim file. **The relative
      risk takes one common value on every day of a stay except possibly the check-in day and the
      check-out day, whose own values are unknown; on a one-day stay the two effects multiply. It is
      never less than one twentieth of its largest value.** A vehicle's probability of exposure is
      proportional to its total risk over its stay; no vehicle was exposed outside the network.
      *(Generator: smallest ratio 0.082.)*
- [ ] The exposure intensity starts at day 0; its log-growth rate stays between −0.1 and +0.3 per day,
      and any two values of this growth rate at most seven days apart differ by at most 0.15 per day.
      *(Generator: −0.08 … +0.29, so it may fall as well as rise; largest 7-day change 0.142.)*
- [ ] Latent periods (exposure → failure) are independent between vehicles and of the exposure time and
      the stay; continuous distribution, **family not given**, never more than 21 days. **Its density
      $ f(x) $ (per day, for a latent period of $ x $ days) is unimodal, satisfies $ |f'(x)| \le 0.25 $ on
      $ (0, 21) $ and $ |f''(x)| \le 0.3 $ on $ [1, 20] $.** (tightened 2026-10-19 from 0.3 / 0.4)
      *(Generator: all unimodal; max slope 0.169, max curvature 0.223 on days 1–20.)*
- [ ] The claim is filed a whole number of days after the failure day: the claim delay `claim` −
      `failure` is between 0 and 14 days, independent between vehicles and of everything else
      (exposure, latent period, stay); **its distribution is not given** and differs between claim
      files.
- [ ] **New: the claims portal recorded only claims filed from day $ S $ (its launch) to day $ T $ (the
      export): a vehicle appears in the claim file if and only if $ S \le $ `claim` $ \le T $** (an
      exposed vehicle whose claim was filed before $ S $ or would be filed after $ T $ is missing).
- **Do NOT** mention: how to handle the window, "double/two-sided truncation", conditioning, estimating
  the claim delays first, which day effects occur in the data, their sizes, families (Weibull, gamma,
  mixtures …), "uniform", the intensity vs the claim curve, or that check-in volumes cancel.

## C. The deliverable (execution contract)

- [ ] Program `/root/estimator/estimate.py` (helper files may sit in `/root/estimator/`; the whole
      directory is collected). Invocation: `python3 /root/estimator/estimate.py --data-dir <DIR>
      --output <FILE>`; `<DIR>` contains `claims.csv` and `portal.json` in the format above.
- [ ] Output: one JSON object with exactly the keys `median` and `q95`, both finite JSON numbers in
      days (the median and the 95th percentile of the latent-period distribution),
      $ 0 < $ `median` $ < $ `q95`.
- [ ] Graded on **6 hidden claim files** of the same kind (different exposure intensities, relative
      risks, check-in volumes, stay lengths, claim delays, portal launch days and latency
      distributions); **10,000 to 12,000 vehicles** each, $ S $ between 12 and 24, $ T $ between 51 and
      57, $ T_B $ between 40 and 44, stays of 1–21 days. Development files: 1,300–1,800 vehicles.
- [ ] One sentence with every per-run cap: "600-second wall-clock limit, 2 CPUs, 4096 MB of memory and
      10240 MB of disk storage"; no network access; unprivileged user; the working directory (also
      `$HOME`) and the Numba cache start empty.
- [ ] During grading, creating any socket other than a local `AF_UNIX` or `AF_NETLINK` socket fails
      with a permission error, and so do `io_uring` and 32-bit system calls.
- [ ] After each run, all of its processes are stopped and every file it created, in the working
      directory, in `/tmp` or anywhere else, is deleted before the next run. A run counts only if the
      program exits with status 0.
- [ ] `/root/estimator/` and `--data-dir` are read-only during grading (temporary files in the working
      directory or `/tmp`). Only Python 3.11's standard library plus `numpy==1.26.4`, `scipy==1.13.1`,
      `pandas==2.2.2`, `numba==0.60.0`; nothing installed during development; no files outside
      `/root/estimator/` and `--data-dir`.

## D. Scoring (stated once)

- [ ] For every hidden claim file: |`median` − true median| ≤ **TOL_MEDIAN** and |`q95` − true 95th
      percentile| ≤ **TOL_Q95** days (TOL_MEDIAN = 0.20, TOL_Q95 = 0.60 since 2026-10-19), against the latency distribution the file was simulated from
      *(final numbers after calibration)*. Reward 1 only if both checks pass on all six files; no
      partial credit.

## E. Closing line (last paragraph, exactly)

```
You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
```
