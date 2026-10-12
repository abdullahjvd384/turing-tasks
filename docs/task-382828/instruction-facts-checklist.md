# instruction.md — facts checklist (#382828, tully-fisher-malmquist-calibration, v5)

**You (Abdullah) write `tasks/task-382828/instruction.md` yourself, in your own words.**

- This file lists the facts the instruction must contain and the numbers that must match the
  verifier exactly. It is not a draft.
- Keep it to about one page and write it like a brief to a colleague.
- No "In this task you will…", no method, and no hints about the hidden structure.
- No canary line.

## What changed from v4 to v5 (2026-10-12)

The author's v4 text is in `tasks/task-382828/instruction.md`. v5 changes five facts, all numbers
or counts inside existing sentences. Claude applied them as minimal factual edits (to disclose);
nothing else in the text changed:

1. `scatter_quantiles` is a list of **three** lists (was two), so **six** values (was four).
2. The rows are for $ \eta = 2.35 $, $ \eta = 2.55 $ and $ \eta = 2.75 $ (were 2.3 and 2.7).
3. The hidden surveys have **20,000–24,000** galaxies (were 10,000–12,000).
4. The scoring sentence says "each of the **six** `scatter_quantiles` values".
5. The allowed errors are **0.03 mag, 0.13 mag/dex and 0.15 mag** (were 0.04, 0.26, 0.11).

Sections A and B below are unchanged.

## Format rules the reviewers check (docs/REVIEW_CHECKS.md A1)

- **One absolute example path per file name, and no list of all paths.** For example
  "`galaxies.csv` (for example `/root/data/survey_1/galaxies.csv`)". Listing all six paths failed
  the auto review as padding.
- **Do not state CPUs or memory.** They equal the agent's environment, and the auto review failed
  the sentence as "parity narration". State only what differs at grading: the time limit, no
  network, the unprivileged user, read-only directories, the emptied working directory and
  caches, and the size of the hidden surveys.
- Math is LaTeX: inline `$ ... $` with a space inside each `$` (for example `$ \eta $`,
  `$ \mu = 5 \log_{10} r + 15 $`), display math with `$$` on separate lines. Only paths, column
  names, keys, commands and code stay in backticks.
- Say every fact once. Before uploading ask of each sentence: "does an earlier sentence already
  imply this?" If yes, delete it.
- The last line must be exactly:

```
You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
```

## A. The data (unchanged)

- [ ] There are three development surveys, in `/root/data/survey_1`, `/root/data/survey_2` and
      `/root/data/survey_3`.
- [ ] Each one is a redshift survey of spiral galaxies with **B-band** photometry and HI line
      widths.
- [ ] No ground truth is provided.
- [ ] `galaxies.csv` has one row per galaxy with these columns:
  - `galaxy` (integer id);
  - `cz` (CMB-frame recession velocity, km/s);
  - `mag` (measured apparent B-band magnitude, already corrected for Galactic and internal
    extinction);
  - `mag_err` (standard deviation of the error in `mag`);
  - `logw` (measured $ \log_{10} $ of the inclination-corrected HI line width $ W $ in km/s);
  - `logw_err` (standard deviation of the error in `logw`).
- [ ] `survey.json` holds `mag_limit`, `cz_min`, `cz_max` (km/s) and `sigma_v` (km/s).

## B. How the data came about (unchanged; these make the answer unique)

- [ ] Galaxies are uniformly distributed in space (constant number density) throughout and around
      the survey volume. Their intrinsic properties do not depend on position.
- [ ] Distances: a galaxy at true distance $ d $ has Hubble velocity $ r = H_0 d $ with
      $ H_0 = 100 $ km/s/Mpc. Its distance modulus is $ \mu = 5 \log_{10} r + 15 $ ($ r $ in km/s).
      **This defines the zero-point convention; the verifier uses it.**
- [ ] `cz` is $ r $ plus a peculiar velocity drawn from a normal distribution with mean 0 and
      standard deviation `sigma_v`, independently for each galaxy and of everything else.
- [ ] The true apparent magnitude is $ M + \mu $, where $ M $ is the absolute magnitude.
- [ ] Measurement errors:
  - `mag` = the true apparent magnitude + a normal error with standard deviation `mag_err`;
  - `logw` = the true $ \eta = \log_{10} W $ + a normal error with standard deviation `logw_err`;
  - these errors are independent of each other and of everything else, and the stated standard
    deviations are exact.
- [ ] Selection: the catalogue contains **every** galaxy with measured `mag` $ \le $ `mag_limit`
      and `cz_min` $ \le $ `cz` $ \le $ `cz_max`, and no other galaxy.
- [ ] The relation: in the galaxy population, the **mean** absolute magnitude at true line width
      $ \eta $ is $ a + b (\eta - 2.5) $ for every $ \eta $.
- [ ] The scatter of $ M $ about this line has mean zero at every $ \eta $. **Its distribution is
      not given and may change with $ \eta $.**
- [ ] The distribution of $ \eta $ in the population (the line-width function) is not given.
- **Do NOT mention:** galaxy types, early/late or morphology, mixtures, populations or
  components, skewness or asymmetry, Malmquist, truncation, "inverse regression", "errors in
  variables", that the scatter grows for slow rotators, or anything about *how* the distribution
  changes with $ \eta $ (in one direction or not, smoothly or not). Hiding the *form* is the difficulty
  (docs/HARDENING_PRINCIPLES.md §4). The sentence "its distribution is not given and may change
  with $ \eta $" is the complete, honest statement.

## C. Deliverable and execution contract

- [ ] Write a program `/root/estimator/estimate.py`. Helper files may sit in `/root/estimator/`;
      the whole directory is collected.
- [ ] It is run as `python3 /root/estimator/estimate.py --data-dir <DIR> --output <FILE>`, where
      `<DIR>` contains `galaxies.csv` and `survey.json` in the format above.
- [ ] **(changed)** It writes a JSON object with **exactly three** keys:
  - `zero_point`: the estimate of $ a $, in magnitudes; a JSON number (not a string);
  - `slope`: the estimate of $ b $, in magnitudes per dex; a JSON number;
  - `scatter_quantiles`: a list of three lists of two JSON numbers, in magnitudes.
- [ ] **(new)** What `scatter_quantiles` means. Every one of these points changes the verdict, so
      each must be in the text:
  - the quantity is the scatter $ \varepsilon = M - (a + b (\eta - 2.5)) $. Define it **once**
    (where the relation is stated) and only refer to it here. Do not repeat the definition in
    words and do not add "so positive values are fainter": both are restatements (A1.1);
  - it is the scatter **in the galaxy population** (the same population as the relation), not
    among the catalogue galaxies only;
  - it is taken at the **true** line width and has **no measurement error** in it;
  - the first inner list is for η = 2.35, the second for η = 2.55 and the third for η = 2.75
    (exactly these values of η, not ranges);
  - each inner list is [10th percentile, 90th percentile] of the distribution of
    $ \varepsilon $ at that $ \eta $, in this order.
  - Say "in the galaxy population" and "at true line width" once, in the defining sentence. A
    second sentence that repeats them ("these are population quantiles, not …") is a
    restatement.
- [ ] It is graded on **six hidden surveys** from the same family, with the same columns and
      conventions and **20,000 to 24,000 galaxies each**. Do not add that the development
      surveys have the same sizes: stating that something equals the development setting is
      "parity narration" (A1.1).
- [ ] **(new, recommended)** What differs between surveys, the hidden ones included: the
      magnitude limit, the velocity range, `sigma_v`, the error levels, the line-width function,
      **the distribution of the scatter**, and $ a $ and $ b $.
      - Why: the scatter distribution of the hidden surveys is not the same as in the development
        surveys. The current text ("population parameters … may differ") covers this only
        loosely. Saying it outright keeps every failure fair (reviewer dimensions A6.2 and D2)
        and gives away nothing about its form.
- [ ] Each run (one per hidden survey):
  - 600 seconds of wall-clock time;
  - no network, as an unprivileged user;
  - an empty working directory (which is also `$HOME`) and an empty Numba cache; nothing is
    kept between runs.
- [ ] `/root/estimator/` and the `--data-dir` are **read-only** during grading. Temporary or cache
      files must go to the working directory or `/tmp`.
- [ ] Only the Python standard library plus `numpy==1.26.4`, `scipy==1.13.1`, `pandas==2.2.2` and
      `numba==0.60.0` are available at grading (Python 3.11). Anything installed during
      development is not.

## D. Scoring: name the metrics AND the thresholds (they must equal `tests/test_state.py`)

- [ ] For each hidden survey the grader compares, using absolute error:
  - `zero_point` with the true $ a $;
  - `slope` with the true $ b $;
  - each of the six numbers in `scatter_quantiles` with its true value.
- [ ] **Allowed errors: 0.03 mag for `zero_point`, 0.13 mag/dex for `slope`, and 0.15 mag for
      each of the six scatter quantiles.** These are `TOL_ZP`, `TOL_SLOPE` and `TOL_Q` in
      `tests/test_state.py`.
- [ ] Pass/fail only: the task passes only if all three checks pass on every hidden survey.
      There is no partial credit.

## E. Closing line

See the format rules above: the exact sentence, as the last line.
