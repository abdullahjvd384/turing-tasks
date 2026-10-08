# instruction.md — facts checklist (#381775 joint-model-association)

**You write instruction.md yourself, in your own words.** This file lists the facts it must
contain. It is not a draft. Keep it to about one page of prose, written as you would brief a
colleague.

Do not:

- name any method;
- explain the theory;
- mention any of the traps: informative drop-out, measurement error, selection at entry acting on
  the random effects, two-stage or plug-in bias.

File: `tasks/task-381775/instruction.md` (no canary line). Write formulas in math markup
(`$...$`), as in #381774.

## A. The data (inputs)

- [ ] Three development cohorts: `/root/data/cohort_1`, `/root/data/cohort_2`,
      `/root/data/cohort_3`. No ground truth is provided for them.
- [ ] Each cohort is a set of patients followed after diagnosis. Each folder has two CSV files:
  - [ ] `patients.csv`, one row per patient, with these columns:
    - `id`: integer patient identifier;
    - `treatment`: 0 or 1;
    - `entry`: years from diagnosis to entering the study;
    - `time`: years from diagnosis to the event or to the end of follow-up;
    - `event`: 1 = event observed at `time`, 0 = censored at `time`.
  - [ ] `measurements.csv`, one row per biomarker measurement, with these columns:
    - `id`: patient;
    - `time`: years since diagnosis;
    - `value`: the measured biomarker.
- [ ] Time is measured in **years since diagnosis**, in both files.

## B. The model (needed so the three targets are uniquely defined)

- [ ] **True biomarker:** `m_i(t) = β0 + β1 t + β2 Z_i + u0_i + u1_i t`, where `Z_i` is the
      treatment. `(u0_i, u1_i)` is bivariate normal with mean 0 and an unknown covariance matrix,
      independent across patients.
- [ ] **Measurements:** each is `y_ij = m_i(t_ij) + ε_ij`, with `ε_ij` independent
      `N(0, σ²)`, unknown σ.
- [ ] **Hazard:** at time t it is `λ k t^(k−1) exp(γ Z_i + α m_i(t))`. It depends on the
      **current true** biomarker value, not on the measured one. λ, k > 0 are unknown.
- [ ] **Entry:** patients enter the study at `entry`, and a patient appears in the data only if
      the event had not occurred by `entry`. Entry times are independent of each patient's
      biomarker and event processes.
- [ ] **Measurement times:** taken at visits from entry onwards, roughly yearly, until the event
      or the end of follow-up. Some visits are missed. The timing and missing of visits do not
      depend on unobserved biomarker values.
- [ ] **Censoring:** the end of follow-up is independent of the biomarker and event processes.
- [ ] The three targets:
  - `alpha` = α;
  - `slope` = β1, the population mean rate of change of the true biomarker, per year;
  - `treatment` = γ, the treatment coefficient in the log hazard.

## C. The deliverable (execution contract)

- [ ] The program goes at `/root/estimator/estimate.py`. Helper files may sit in
      `/root/estimator/`, and the whole directory is collected.
- [ ] Invocation: `python3 /root/estimator/estimate.py --data-dir <DIR> --output <FILE>`.
      `<DIR>` contains `patients.csv` and `measurements.csv` in the format above.
- [ ] The output is a JSON object with **exactly three keys**, `alpha`, `slope` and
      `treatment`, each a finite JSON number.
- [ ] It is graded on **six hidden cohorts** from the same family: the same format and about
      1600 patients each, with different parameter values.
- [ ] Each run has a **600 s** wall-clock limit, no network, and runs as an unprivileged user in
      a fresh working directory.
- [ ] `/root/estimator/` and the `--data-dir` folder are read-only during grading. Temporary or
      cache files must go to the working directory (`$HOME`) or `/tmp`.
- [ ] Only the Python standard library plus `numpy==1.26.4`, `scipy==1.13.1`, `pandas==2.2.2`
      and `numba==0.60.0` are available at grading. Nothing installed during the session is.
- [ ] The program must not depend on anything outside `/root/estimator/` and its `--data-dir`.

## D. Scoring (name what is scored, withhold the numbers)

- [ ] For each hidden cohort, each of `alpha`, `slope` and `treatment` is compared with the true
      value by **absolute error** against a fixed tolerance.
- [ ] The result is pass/fail: the task passes only if **every** check passes on **every**
      hidden cohort. There is no partial credit. Tolerance values are not given.

## E. Closing line (copy exactly, as the last paragraph)

```
You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
```

## Do NOT include

- methods: "joint likelihood", "two-stage", "random effects integrated out", "Gauss–Hermite",
  "conditional likelihood", "left truncation correction", "EM", "BLUP", "LOCF"…
- that measurement error attenuates estimates, that drop-out is informative, or that selection at
  entry acts on the random effects
- the parameter values or ranges of the hidden cohorts (beyond "about 1600 patients")
- test file names, verifier paths, tolerance values
- "In this task, you will…" scaffolding
