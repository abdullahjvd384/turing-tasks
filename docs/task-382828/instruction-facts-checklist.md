# instruction.md — facts checklist (#382828, tully-fisher-malmquist-calibration, v2)

**You (Abdullah) write `tasks/task-382828/instruction.md` yourself, in your own words.**

- This file lists the facts the instruction must contain and the numbers that must match the
  verifier exactly. It is not a draft.
- Keep it to about one page and write it like a brief to a colleague.
- No "In this task you will…", no method, and no hints about the hidden structure.
- No canary line.

## Format rules the reviewers check (docs/REVIEW_CHECKS.md A1)

- Every data file appears at least once with its **absolute path**, e.g.
  `/root/data/survey_1/galaxies.csv` and `/root/data/survey_1/survey.json`.
- Math is LaTeX: inline `$ ... $` with a space inside each `$` (for example `$ \eta $`,
  `$ \mu = 5 \log_{10} r + 15 $`), display math with `$$` on separate lines. Only paths, column
  names, keys, commands and code stay in backticks.
- Say every fact once. Review #437439 failed a sentence that restated an earlier one, so before
  uploading ask of each sentence: "does an earlier sentence already imply this?"
- The last line must be exactly:

```
You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
```

## A. The data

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
  - `logw` (measured $ \log_{10} $ of the inclination-corrected HI line width W in km/s);
  - `logw_err` (standard deviation of the error in `logw`).
- [ ] `survey.json` holds `mag_limit`, `cz_min`, `cz_max` (km/s) and `sigma_v` (km/s).

## B. How the data came about (these make the answer unique)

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
- **Do NOT mention:** galaxy types, early/late or morphology, mixtures, skewness, Malmquist,
  truncation, "inverse regression", "errors in variables", or that the scatter grows for slow
  rotators. Hiding the *form* is the difficulty (docs/HARDENING_PRINCIPLES.md §4). The sentence
  "its distribution is not given and may change with $ \eta $" is the complete, honest
  statement.

## C. Deliverable and execution contract

- [ ] Write a program `/root/estimator/estimate.py`. Helper files may sit in `/root/estimator/`;
      the whole directory is collected.
- [ ] It is run as `python3 /root/estimator/estimate.py --data-dir <DIR> --output <FILE>`, where
      `<DIR>` contains `galaxies.csv` and `survey.json` in the format above.
- [ ] It writes a JSON object with **exactly** two keys, both JSON numbers (not strings):
  - `zero_point`: the estimate of $ a $, in magnitudes;
  - `slope`: the estimate of $ b $, in magnitudes per dex.
- [ ] It is graded on **six hidden surveys** from the same family, with the same columns and
      conventions and **8,000 to 10,000 galaxies each** (the development surveys have
      8,000–10,000 too). They differ in magnitude limit, velocity range, `sigma_v`, error levels,
      and the population and relation parameters.
- [ ] Each run (one per hidden survey):
  - 600 seconds of wall-clock time, 2 CPUs, 4 GB of memory;
  - no network, as an unprivileged user;
  - an empty working directory (which is also `$HOME`) and an empty Numba cache; nothing is
    kept between runs.
- [ ] `/root/estimator/` and the `--data-dir` are **read-only** during grading. Temporary or cache
      files must go to the working directory or `/tmp`.
- [ ] Only the Python standard library plus `numpy==1.26.4`, `scipy==1.13.1`, `pandas==2.2.2` and
      `numba==0.60.0` are available at grading (Python 3.11). Anything installed during
      development is not.

## D. Scoring: name the metrics AND the thresholds (they must equal `tests/test_state.py`)

- [ ] For each hidden survey the grader compares `zero_point` with the true $ a $ and `slope`
      with the true $ b $, using absolute error.
- [ ] **Allowed errors: 0.03 mag for `zero_point` and 0.20 mag/dex for `slope`.** These are
      `TOL_ZP` and `TOL_SLOPE` in `tests/test_state.py`.
- [ ] Pass/fail only: the task passes only if both checks pass on every hidden survey. There is
      no partial credit.

## E. Closing line

See the format rules above: the exact sentence, as the last line.
