# instruction.md — facts checklist (#381775 preferential-sampling-site-mean)

**You write `instruction.md` yourself, in your own words** (AI-text detector + AI-assistance statement).
This lists the facts it must contain; it is not a draft. About one page, written as you would brief a
colleague at an environmental agency.

File: `tasks/task-381775/instruction.md`. No canary line.

**Form rules** (`docs/REVIEW_CHECKS.md` A1): math in LaTeX (`$ ... $` with a space inside each `$`,
display math with `$$` on separate lines); code spans only for paths, file/column names, commands
and JSON keys; every file named appears once with its absolute path; no sentence restates another.

## A. The data

- [ ] Three development sites: `/root/data/site_1`, `/root/data/site_2`, `/root/data/site_3`.
      No ground truth is given.
- [ ] Each site is the square $ [0, 10] \times [0, 10] $ km (coordinates in km).
- [ ] Each folder has three files (give each basename once with one inline absolute example, e.g.
      "`samples.csv` (for example `/root/data/site_1/samples.csv`)"; do not list every path):
  - `samples.csv`: one row per soil sample, columns
    - `sample_id`;
    - `x_km`, `y_km`: the sample location;
    - `log_conc`: the natural log of the measured concentration (mg/kg).
  - `roads.csv`: the roads crossing the site as polylines, columns `road_id`, `vertex` (order along
    the road), `x_km`, `y_km`.
  - `site.json`: a JSON object with one key, `log_action_level`: the site's regulatory action level
    on the same natural-log scale as `log_conc` (call it $ t $).
- [ ] Row order in `samples.csv` carries no information.

## B. The model (stated so that the target is uniquely defined and identifiable)

- [ ] **Field:** the true log-concentration is $ F(x) = \mu + S(x) $. $ S $ is a zero-mean,
      stationary, isotropic Gaussian random field with Matérn covariance of smoothness 1:
      $ C(h) = \sigma^2 (h/\phi) K_1(h/\phi) $, where $ K_1 $ is the modified Bessel function of the
      second kind. $ \mu $, $ \sigma^2 $ and $ \phi $ are unknown.
- [ ] **Where samples were taken:** given the field, the sample locations form an inhomogeneous
      Poisson process on the site with intensity
      $ \lambda(x) = \exp(\alpha + \beta S(x) + \gamma d(x)) $ per km², where $ d(x) $ is the distance
      (km) from $ x $ to the nearest road. $ \alpha $, $ \beta $, $ \gamma $ are unknown constants. In
      plain words: crews sampled more where contamination was higher and where access was easier.
- [ ] **Measurements:** $ Y_i = F(x_i) + \varepsilon_i $, with $ \varepsilon_i $ independent
      $ N(0, \tau^2) $, $ \tau $ unknown, independent of everything else.
- [ ] **Targets** (both about the true field $ F $, not about the samples):
  - `site_mean` $ = \frac{1}{100} \int_{\text{site}} F(x)\, dx $: the average of the true
    log-concentration over the whole site;
  - `exceed_frac` $ = \frac{1}{100} \left| \{ x \in \text{site} : F(x) > t \} \right| $: the fraction
    of the site's area where the true log-concentration is above the action level $ t $.

## C. The deliverable (execution contract, A5/A6)

- [ ] Program at `/root/estimator/estimate.py`; helper files may sit in `/root/estimator/`; the whole
      directory is collected. It starts empty.
- [ ] Invocation: `python3 /root/estimator/estimate.py --data-dir <DIR> --output <FILE>`; `<DIR>`
      contains `samples.csv`, `roads.csv` and `site.json` in the format above.
- [ ] Output: a JSON object with **exactly two keys**, `site_mean` and `exceed_frac`, each a **finite
      JSON number** (strings and booleans are rejected); `exceed_frac` must lie in $ [0, 1] $.
- [ ] Graded on **six hidden sites** of the same family and format with different parameter values,
      their own roads and their own action level. **Size range:** 1,199–1,869 samples per hidden site
      (the development sites have 1,289–1,593).
- [ ] Per run: **600 s** wall clock; no network; unprivileged user; a **fresh working directory**
      (`$HOME`) for every site, nothing persists between runs, **including any Numba cache**.
      Do **not** state CPUs or memory: they equal the agent environment (2 CPUs, 4 GB in both
      `task.toml` sections), and the auto review fails such a sentence as "parity narration"
      (#382828).
- [ ] `/root/estimator/` and the `--data-dir` folder are **read-only** during grading; temporary or
      cache files go to the working directory or `/tmp`.
- [ ] Only the Python standard library plus `numpy==1.26.4`, `scipy==1.13.1`, `pandas==2.2.2`,
      `numba==0.60.0`; nothing installed during the session is available at grading.
- [ ] Nothing outside `/root/estimator/` and the `--data-dir` may be used.

## D. Scoring (A2)

- [ ] For each hidden site, each output is compared with the true value by **absolute error**:
      `site_mean` within **[TOL_MEAN]**, `exceed_frac` within **[TOL_EXCEED]**.
- [ ] **State both numbers.** CLAUDE.md project rule: tolerances are stated in the instruction and
      must equal `TOL` in `tests/test_state.py` exactly. I fill them in from the calibration before
      you write this part.
- [ ] Pass/fail: the task passes only if **both** checks pass on **every hidden site**. No partial
      credit.

## E. Closing line (copy exactly, last paragraph)

```
You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
```

## Do NOT include

- any method: "joint likelihood", "shared latent process", "Diggle", "Laplace", "INLA", "MCMC",
  "posterior mean", "kriging", "declustering", "Voronoi", "Horvitz–Thompson", "inverse intensity" …
- why the obvious methods fail (oversampled hotspots, empty areas being informative, road
  clustering, discretisation, thresholding a smoothed map)
- hidden parameter values, which effect each hidden site stresses
- test file names, `/tests/` paths, pytest details; no "In this task, you will…" scaffolding
