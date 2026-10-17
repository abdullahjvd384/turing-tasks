# instruction.md — facts checklist (incubation-period-truncated-linelist, #382876, final design v3)

**You write `tasks/task-382876/instruction.md` yourself, in your own words.** This file lists the
facts it must contain; it is not a draft. About one page. No canary line. Brief a colleague; do
not explain the statistics and do not name a method. Every fact once (review #437439 lesson).
Math as `$ ... $` with a space inside each `$`; every data file with its absolute path at least once.

## A. The data (inputs)

- [ ] Three development line lists of **exported cases**: `/root/data/outbreak_1`,
      `/root/data/outbreak_2`, `/root/data/outbreak_3`. Each comes from one outbreak of an emerging
      respiratory infection in a city X; every listed case is a visitor who was infected while
      staying in X. No ground truth for them.
- [ ] Each directory: `cases.csv` (e.g. `/root/data/outbreak_1/cases.csv`) with columns `case_id`,
      `arrival`, `departure`, `onset`; and `study.json` (e.g. `/root/data/outbreak_1/study.json`)
      with keys `study_end_day` ($ T $) and `last_departure_day` ($ T_B $).
- [ ] Days are integers counted from day 0 of the outbreak in X; day $ d $ is $ [d, d+1) $.
      The stay is $ [\text{arrival}, \text{departure} + 1) $; symptoms began during day `onset`.
      $ 0 \le $ `arrival` $ \le $ `departure` $ \le T_B $ and `arrival` $ \le $ `onset` $ \le T $;
      onset may be before or after the departure.

## B. How the data arose (the facts that make the answer unique)

- [ ] Visitors chose when to arrive and how long to stay independently of the epidemic and of
      their own infection. How many visitors arrived each day changed over time and is not given.
- [ ] Departures stopped after day $ T_B $ (a travel ban); visitors still in X then are in no
      line list.
- [ ] While in X, a visitor's risk of infection at a moment = the city's force of infection at
      that moment (not given) × a **relative risk that depends only on the position of that day in
      the visit** (how many days after the arrival day and how many days before the departure day
      it is). The relative risk is the same for all visitors of a line list; **its form is not
      given**. The risk was small; nobody was infected outside X.
      **It is never less than one twentieth of its largest value** (Identifiability, post-eval
      review 2026-10-17: without a floor, risk 0 on the arrival day vs 0 on the departure day with
      a one-day-longer incubation gives identical data). *(Generator: smallest ratio 1/15.)*
- [ ] The force of infection starts at day 0; its growth rate (derivative of its log) stays
      between about −0.1 and +0.3 per day and changes by at most about 0.15 per day within any
      7 days. *(Generator: −0.05 … +0.30; at most 0.14 over 7 days.)*
- [ ] Incubation periods (infection → onset) are independent between cases and independent of the
      infection time and of the stay; continuous distribution, **family not given**, never more
      than 21 days. **Its density $ f $ is unimodal, $ |f'(x)| \le 0.3 $ on $ (0, 21) $ and
      $ |f''(x)| \le 0.4 $ on $ [1, 20] $** (same review: onset days only reveal $ f $ through
      daily-onset probabilities; without these, two densities with the same daily law have medians
      up to 2 days apart; with them at most 0.168 d, `dev/task-382876/evidence/identifiability.py`).
      *(Generator: all unimodal, max slope 0.189, max curvature 0.218 on days 1–20.)*
- [ ] Every infected visitor whose onset day is $ \le T $ is in the line list.
- **Do NOT** mention: travel days, arrival-day or departure-day spikes or dips, transit hubs,
  "factors", BIC, smoothness of the relative risk, which positions matter, magnitudes, families
  that occur (Weibull, gamma, mixtures …), "condition on the stay", "uniform", λ vs the case curve,
  Reich / coarseDataTools / Backer / Linton, or that visitor numbers cancel. Hiding the form of the
  relative risk is the difficulty (an agent's simulator encodes its own guess, e.g. a smooth
  profile, and its checks confirm it).

## C. The deliverable (execution contract)

- [ ] Program `/root/estimator/estimate.py` (helper files may sit in `/root/estimator/`; the whole
      directory is collected).
- [ ] Invocation: `python3 /root/estimator/estimate.py --data-dir <DIR> --output <FILE>`;
      `<DIR>` contains `cases.csv` and `study.json` in the format above.
- [ ] Output: one JSON object with exactly the keys `median` and `q95`, both JSON numbers (not
      strings), in days: the median and the 95th percentile of the incubation-period distribution.
      Finite, $ 0 < $ `median` $ < $ `q95`.
- [ ] Graded on **6 hidden line lists** of the same kind (same format and day convention; different
      forces of infection, relative risks, visitor numbers, stay lengths and incubation
      distributions); **10,000 to 12,000 cases** each, $ T $ 50–58, $ T_B $ 40–44, stays 1–21 days.
      Development lists: 1,200–1,900 cases.
- [ ] Each run: 600 s wall clock, no network, unprivileged user, empty working directory
      (= `$HOME`) and empty Numba cache; `/root/estimator/` and `--data-dir` read-only (temporary
      files in the working directory or `/tmp`). **The between-run reset, exactly as the verifier
      does it, never a vague "nothing is retained/kept between runs"** (L2 review #459298,
      2026-10-17, Execution contract checks 5 and 7): after each run all of its processes are
      stopped and every file it created, in the working directory, in `/tmp` or anywhere else, is
      deleted before the next run.
      **State EVERY resource cap of `[verifier.environment]` (CPUs, memory AND storage) as limits
      of each run, in the same sentence as the time limit** ("600-second wall-clock limit, 2 CPUs,
      4096 MB of memory and 10240 MB of disk storage"; the storage cap was missing and failed
      Execution contract checks 4 and 7 on 2026-10-17), never as a comparison with the development environment. The blocking Execution
      contract check failed #381775 (2026-10-15) for omitting them; the 2026-10-11 "parity
      narration" verdict concerned a separate sentence comparing with the agent environment.
- [ ] A run counts only if the program exits with status 0 (the verifier ignores the output of a
      crashed or non-zero run; required by the Reference-Object Anti-Cheat isolation check).
- [ ] Only the Python 3.11 standard library plus `numpy==1.26.4`, `scipy==1.13.1`,
      `pandas==2.2.2`, `numba==0.60.0` at grading time; anything installed during development is
      not available. Do not depend on files outside `/root/estimator/` and the `--data-dir`.

## D. Scoring (metric and threshold, stated once)

- [ ] For every hidden line list: |`median` − true median| ≤ **TOL_MEDIAN** days and
      |`q95` − true 95th percentile| ≤ **TOL_Q95** days, against the true quantiles of the
      incubation-period distribution the outbreak was simulated from. *(Final values from
      `tests/test_state.py` after calibration; 0.20 / 0.45.)*
- [ ] Pass/fail: reward 1 only if both checks pass on all six hidden line lists; no partial credit.

## E. Closing line (last paragraph, exactly)

```
You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
```
