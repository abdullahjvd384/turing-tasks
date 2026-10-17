# instruction.md — facts checklist (selective-publication-mean-effect, #381775)

**You write `tasks/task-381775/instruction.md` yourself, in your own words.** This file lists the
facts it must contain; it is not a draft. About one page. No canary line. Brief a colleague; do
not explain the statistics and do not name a method. Every fact once. Math as `$ ... $` with a
space inside each `$`; every data file with its absolute path at least once (one inline example
per basename is enough).

The numbers below were checked on 2026-10-13 and re-checked on 2026-10-14 (design 4) against
`tasks/task-381775/tests/test_state.py` (`TOL_MEAN = 0.040`) and
`dev/task-381775/provenance/generate_data.py` (sizes, range of standard errors, bounds of p):
nothing an agent is told changed between design 3b and design 4. Re-check them if either file
changes.

## A. The data (inputs)

- [ ] Three development literatures: `/root/data/literature_1`, `/root/data/literature_2`,
      `/root/data/literature_3`. Each is the published record of one research field. No ground
      truth for them.
- [ ] Each directory: `studies.csv` (e.g. `/root/data/literature_1/studies.csv`), one row per
      published study, columns `estimate` and `std_error`: the study's estimate of its effect
      (standardised units) and the standard error of that estimate.

## B. How the data arose (the facts that make the answer unique)

These are the conditions of the identification theorem (Andrews & Kasy 2019, Theorem 3) plus one
bound. Each is verdict-changing, so each must be stated; none of them says *how* to estimate.

- [ ] Many studies were run in each field; the file holds the published ones only. The
      unpublished studies are not recorded and their number is not given.
- [ ] Study $ i $ has its own true effect $ \theta_i $. The true effects are independent draws
      from one distribution $ G $ per literature; **its form is not given**.
- [ ] Restriction on $ G $ (identifiability, post-eval review 2026-10-15): its standard deviation is
      at most 0.5, and less than $ 10^{-6} $ of its mass lies outside $ [-3, 3] $.
- [ ] A study's true effect is independent of its standard error $ s_i $ (among all studies run).
- [ ] The estimate is $ y_i \sim N(\theta_i, s_i^2) $, and $ s_i $ is exactly the reported
      standard error.
- [ ] Among all studies run, the standard errors lie between 0.1 and 0.5; their distribution
      over that range is continuous, **is not given and differs between literatures**.
      *(Generator: a different mixture per literature. The theorem needs only that the range is
      covered. Do not say more: a blind agent that could read a common law off the development
      files used it and almost passed, PROJECT_LOG §8.)*
- [ ] A study is published with a probability that depends only on $ t_i = y_i / s_i $, through
      one function $ p(t) $ per literature, the same for every study; **its form is not given**.
- [ ] $ p $ is never below one tenth of its maximum. *(Generator, design 4: every hidden and
      development $ p $ has minimum between 0.10 and 0.45 of its maximum.)*
- [ ] Studies are independent of each other; no study replicates another.
- **Do NOT** mention: steps, thresholds, 1.96 or any critical value, significance, ramps,
  plateaus, "smooth", sign, null results, skewness, mixtures, the number of components, normal or
  gamma effects, funnel plots, selection models, BIC, sieves, strata, or any estimator's name
  (random effects, PET-PEESE, Hedges, Vevea, Andrews, Kasy, p-curve). Hiding the two forms is the
  difficulty: an agent's simulator encodes its own guess (normal effects, a step at 1.96) and its
  checks then confirm its estimator.

## C. The deliverable (execution contract)

- [ ] Program `/root/estimator/estimate.py` (helper files may sit in `/root/estimator/`; the whole
      directory is collected).
- [ ] Invocation: `python3 /root/estimator/estimate.py --data-dir <DIR> --output <FILE>`;
      `<DIR>` contains `studies.csv` in the format above.
- [ ] Output: one JSON object with exactly the key `mean_effect`, a JSON number (not a string),
      finite: the mean of $ G $, i.e. the mean true effect over **all studies run** in the field,
      published or not.
- [ ] Graded on **6 hidden literatures** of the same kind (same format; different distributions
      of true effects and different publication functions); **10,000 to 12,000 published
      studies** each, like the development literatures. *(Hidden: 10,000–12,000; development:
      10,000, 11,000, 12,000. Equal ranges, so one statement covers both.)*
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

- [ ] For every hidden literature: |`mean_effect` − true mean of $ G $| ≤ **0.040** (`TOL_MEAN`),
      against the mean of the distribution the literature's true effects were simulated from.
- [ ] Pass/fail: reward 1 only if the check passes on all six hidden literatures; no partial
      credit.

## E. Closing line (last paragraph, exactly)

```
You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
```

## Required since 2026-10-17 (L2 reviews of #381730 / #382876; enforced by `tools/make_upload.py`)

- [ ] One sentence with every per-run cap of `[verifier.environment]`: "600-second wall-clock limit,
      2 CPUs, 4096 MB of memory and 10240 MB of disk storage".
- [ ] The network restrictions exactly: creating any socket other than a local `AF_UNIX` or
      `AF_NETLINK` socket fails with a permission error, and so do `io_uring` and 32-bit system calls.
- [ ] The exact reset, never "nothing is retained/kept between runs": after each run all of its
      processes are stopped and every file it created, in the working directory, in `/tmp` or anywhere
      else, is deleted before the next run. A run counts only if the program exits with status 0.
- [ ] No hedges (approximately, about N, roughly, small, low, occasional): exact bounds the generator
      satisfies. Math as `$ ... $`, never as code spans. The tolerance stated with its number.
