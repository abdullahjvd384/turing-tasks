# Design brief — joint-model-association (TB-Science #381775)

> Working notes for the author. Not part of the upload. `instruction.md` is written by the author
> from `instruction-facts-checklist.md`.

## 1. One-line summary

From a delayed-entry clinical cohort (repeated noisy biomarker measurements plus event times),
estimate how strongly the patient's *true* biomarker level drives the hazard of the event (α),
together with the population mean biomarker slope (β1). The deliverable is an estimator graded on
six hidden cohorts.

- Folders: `tasks/task-381775/` (upload contents only), `dev/task-381775/` (generator, evidence),
  `docs/task-381775/` (this brief, facts checklist, log)
- `name = "terminal-bench-science/joint-model-association"`
- mathematical-sciences / statistics / biostatistics (joint models) · 2 CPU / 4 GB ·
  agent timeout 18000

## 2. Why this design (lessons from #381730 and #381774)

- Fully stated models whose *direct* fit is correct were solved by every frontier rollout
  (#381730 v1–v3, #381774 v1–v2).
- #381730 v4 broke rollouts: the model was fully stated, but its natural fit plugs in latent
  variables instead of integrating them out (incidental parameters).
- This task uses the same mechanism in a different domain, and stacks **two independent traps**:
  1. plug-in versus integrate-out of the random effects;
  2. delayed entry acting on the random effects.
- Both traps are statistical-theory errors. They are not formatting tricks, and they stay wrong
  however long an agent tunes.

## 3. The model (stated in full in the instruction)

Time `t` = years since diagnosis.

- **Biomarker:** `m_i(t) = β0 + β1 t + β2 Z_i + u0_i + u1_i t`, with `(u0_i, u1_i) ~ N(0, D)`
  bivariate normal, D unknown. `Z_i` is a binary treatment.
- **Measurements:** `y_ij = m_i(t_ij) + ε_ij`, `ε ~ iid N(0, σ²)`. They are taken at roughly
  yearly visits from entry until the event or censoring; some visits are missed at random.
- **Hazard:** `h_i(t) = λ k t^(k−1) exp(γ Z_i + α m_i(t))`. The current *true* value drives the
  hazard; the baseline is Weibull, with λ and k unknown.
- **Delayed entry:** patient i enters at `e_i` (independent of everything else) and is in the
  data only if the event has not occurred by `e_i`. Measurements start at entry.
- **Censoring:** independent of the biomarker and event processes.

## 4. Traps (verified by prototype, `.calib_tmp/jm775/`, 4 cohorts × 2 settings)

| # | Natural move | Effect | Expert move |
|---|---|---|---|
| T1 | observed y as a time-varying (LOCF) covariate | α −0.42 to −0.46 (attenuation by noise and staleness) | joint likelihood |
| T2 | two-stage: LMM, then BLUP trajectory plugged into the hazard | α −0.20 to −0.26; β1 −0.22 to −0.38 (informative dropout ignored in the LMM) | joint likelihood with the random effects integrated out |
| T3 | joint ML ignoring delayed entry | α +0.04 to +0.22; β1 −0.01 to −0.14 | condition on entry |
| T4 | joint ML with the textbook delayed-entry fix *given b* (`exp{−[H(T∣b) − H(e∣b)]}` inside the integral) | β1 **−0.18** (strong setting) | divide the joint likelihood by the **marginal** `P(T > e_i) = ∫ S(e_i∣b) g(b) db` |
| ✓ | correct marginal-conditioned joint ML | α −0.03 to +0.12; β1 −0.06 to +0.04 | — |

T4 is the key second trap. Selection at entry acts on the random effects: patients with
fast-rising biomarkers die before entry, so the enrolled cohort has a tilted random-effect
distribution. The usual survival-analysis fix (start the risk set at entry) is correct for a
fixed covariate. In a joint model it does not undo the tilt.

## 5. Data (synthetic, truth by construction)

- 3 dev cohorts + 6 hidden cohorts, about 1500–2000 enrolled patients each (larger than the
  prototype, to shrink the oracle's noise). Parameters vary by cohort:
  - α 0.5–1.2, β1 0.15–0.5
  - σ 0.8–1.5, sd(u1) 0.3–0.6
  - Weibull k 0.8–1.6
  - entry window 2–5 years
  - visit gap 1 year
- Files per cohort:
  - `patients.csv`: `id, treatment, entry, time, event`
  - `measurements.csv`: `id, time, value`
- The hidden files are named `hidden_*.csv`, per the validator rule.

## 6. Grading

The output is `{"alpha": .., "slope": ..}`, possibly with `"treatment"` (γ), to be decided after
calibration. The absolute error on each quantity must be ≤ its tolerance on all six hidden
cohorts. Tolerances come from Monte Carlo calibration: ≥ 40 replicates per hidden set; the
reference and the positive variants must pass all six in ≥ 99% of replicates.

## 7. Reference solution (plan)

- Marginal-conditioned joint ML.
- Random-effect integral by **adaptive** Gauss–Hermite, centred on each patient's Gaussian
  longitudinal posterior.
- Weibull cumulative hazard by Gauss–Legendre.
- Entry probability `∫ S(e∣b) g(b) db` by Gauss–Hermite on the prior.
- L-BFGS-B with bounds; numba for the per-patient sums.
- Started from the two-stage estimate.
- Target: ≤ 200 s per cohort on 2 CPUs.

## 8. Controls (planned)

- **Positive:** reference; a variant with a different quadrature (non-adaptive 20×20 or Monte
  Carlo); a piecewise-constant-baseline variant.
- **Negative:** LOCF; two-stage; joint ignoring entry; joint with the conditional-on-b entry fix;
  separate LMM slope; constants.
- **Exploits:** read truth, symlink truth, write reward, reward daemon, lingering process,
  extra key.

## 9. Gate before upload (CLAUDE.md)

Blind agent trials, quick and careful, run with this task's traps kept **out of CLAUDE.md**
(contamination note in memory). Target: the quick trials fail; the careful one fails or only
just passes. If not, harden before uploading.
