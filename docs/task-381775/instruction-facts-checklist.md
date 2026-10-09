# instruction.md — facts checklist (#381775 joint-model-association)

**You write instruction.md yourself, in your own words.** This file lists the facts it must
contain. It is not a draft. Keep it to about one page of prose, written as you would brief a
colleague.

Do not:

- name any method;
- explain the theory;
- mention any of the traps: informative drop-out, measurement error, selection at entry acting on
  the random effects, two-stage or plug-in bias.

File: `tasks/task-381775/instruction.md`, with no canary line.

**Form rules** (`docs/REVIEW_CHECKS.md` A1):

- **Math** goes in LaTeX, inline as `$ ... $` with a space just inside each `$`, e.g.
  `$ \alpha $`. Display math uses `$$` on its own line above and below the expression.
- **Code spans** are only for paths, file and column names, commands and JSON keys.
- **Paths:** every file named must appear at least once with its absolute path.
- **No restating:** no sentence repeats an earlier point.

## A. The data (inputs)

- [ ] There are three development cohorts, `/root/data/cohort_1`, `/root/data/cohort_2` and
      `/root/data/cohort_3`, with no ground truth.
- [ ] Each cohort is patients followed after diagnosis. Each folder has two CSV files; give both
      absolute paths once, e.g. `/root/data/cohort_1/patients.csv` and
      `/root/data/cohort_1/measurements.csv`.
  - [ ] **`patients.csv`** has one row per patient, with these columns:
    - `id`: integer;
    - `treatment`: 0 or 1;
    - `entry`: years from diagnosis to study entry;
    - `time`: years from diagnosis to the event or end of follow-up;
    - `event`: 1 = event at `time`, 0 = censored at `time`.
  - [ ] **`measurements.csv`** has one row per biomarker measurement, with columns `id`, `time`
        (years since diagnosis) and `value`.
- [ ] Time is in **years since diagnosis** in both files.

## B. The model (needed so the targets are uniquely defined)

- [ ] **True biomarker:** $ m_i(t) = \beta_0 + \beta_1 t + \beta_2 Z_i + u_{0i} + u_{1i} t $,
      where $ Z_i $ is the treatment. $ (u_{0i}, u_{1i}) $ is bivariate normal with mean 0 and an
      unknown covariance matrix, independent across patients.
- [ ] **Measurements:** each is $ y_{ij} = m_i(t_{ij}) + \varepsilon_{ij} $, with
      $ \varepsilon_{ij} $ independent $ N(0, \sigma^2) $ and $ \sigma $ unknown.
- [ ] **Hazard:** at time $ t $ it is
      $ \lambda k t^{k-1} \exp(\gamma Z_i + \alpha\, m_i(t)) $. It depends on the **current true**
      biomarker value, not the measured one. $ \lambda, k > 0 $ are unknown.
- [ ] **Entry:** each patient enters at `entry`, which lies **between 0 and 5 years** after
      diagnosis. A patient appears in the data only if the event had not occurred by `entry`.
      Entry times are independent of the patient's biomarker and event processes.
- [ ] **Visits** (quantified): the first measurement is at entry. Later visits are scheduled every
      **1 year** after entry, each taken within **±0.1 year** of its scheduled time. Each visit
      after the first is missed with probability **0.15**, independently. Visits continue until
      the event or the end of follow-up. Visit timing and missing do not depend on unobserved
      biomarker values.
- [ ] **Follow-up** ends at most **7 years after entry**. It is independent of the biomarker and
      event processes.
- [ ] **The targets:**
  - `alpha` $ = \alpha $;
  - `slope` $ = \beta_1 $, the population mean yearly change of the true biomarker;
  - [`treatment` $ = \gamma $, **pending the calibration decision**: keep or drop this key].

## C. The deliverable (execution contract, `REVIEW_CHECKS.md` A5/A6)

- [ ] The program goes at `/root/estimator/estimate.py`. Helper files may sit in
      `/root/estimator/`, and the whole directory is collected. It starts empty.
- [ ] Invocation: `python3 /root/estimator/estimate.py --data-dir <DIR> --output <FILE>`.
      `<DIR>` contains `patients.csv` and `measurements.csv` in the format above.
- [ ] Output: a JSON object with **exactly** the keys `alpha`, `slope` [and `treatment`], each a
      finite **JSON number**. Strings and booleans are rejected.
- [ ] Graded on **six hidden cohorts** of the same family and format, with different parameter
      values. **Size range:** each hidden cohort has exactly **1600 patients**, like the dev
      cohorts, and about **4900–6900 measurements** (dev: 5200–7200).
- [ ] **Per run:**
  - a **600 s** wall-clock limit, **2 CPUs**, **4 GB** memory;
  - no network, an unprivileged user;
  - a **fresh working directory** (`$HOME`), recreated for every cohort. Nothing persists between
    runs, including any Numba cache.
- [ ] `/root/estimator/` and the `--data-dir` folder are **read-only** during grading. Temporary
      or cache files go to the working directory or `/tmp`.
- [ ] Only the Python standard library plus `numpy==1.26.4`, `scipy==1.13.1`, `pandas==2.2.2`
      and `numba==0.60.0` are available at grading. Nothing installed during the session is.
- [ ] Nothing outside `/root/estimator/` and the `--data-dir` may be used.

## D. Scoring (`REVIEW_CHECKS.md` A2: tolerances must now be stated)

- [ ] For each hidden cohort, each key is compared with its true value by **absolute error**:
      `alpha` within **[TOL_ALPHA]**, `slope` within **[TOL_SLOPE]** [, `treatment` within
      **[TOL_TREAT]**]. These numbers must equal `TOL` in `tests/test_state.py`; I fill them in
      after calibration.
- [ ] The result is pass/fail: the task passes only if **every** check passes on **every**
      hidden cohort. There is no partial credit.

## E. Closing line (copy exactly, as the last paragraph)

```
You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
```

## Do NOT include

- methods: "joint likelihood", "two-stage", "integrate out", "Gauss–Hermite", "conditional
  likelihood", "left-truncation correction", "EM", "BLUP", "LOCF"…
- that measurement error attenuates estimates, that drop-out is informative, or that selection at
  entry acts on the random effects
- the hidden cohorts' parameter values
- test file names, `/tests/` paths, pytest details
- "In this task, you will…" scaffolding
