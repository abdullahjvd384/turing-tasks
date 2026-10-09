# Research brief v2: find a task with the anatomy of #381774 (approved), but harder

Slot #381775 is empty: its task folder was deleted at the author's request on 2026-10-09. The
lessons stay in `docs/task-381775/PROJECT_LOG.md` and `dev/task-381775/evidence/`.

## The only proven success: #381774 `rough-volatility-inference` (approved on the platform)

Anatomy, from `docs/task-381774/PROJECT_LOG.md` and `dev/task-381774/evidence/blind_trials.md`:

1. **Target:** one precision-limited parameter of a *latent* stochastic process. For #381774 it is
   the Hurst exponent H of log-volatility. Truth is by construction.
2. **The measurement process has built-in biases pointing in opposite directions:**
   - *integration* (daily realized variance averages spot variance) pushes H **up**;
   - *measurement error* (realized variance is a noisy proxy) pushes H **down**.
3. **Artefacts of unknown form**, stated as possibilities but never by form or size:
   - a smooth multi-week component (which "may be negligible");
   - a microstructure-noise level that changes from day to day.

   These bias careful-but-natural methods by about 1× the tolerance. A careful agent's
   self-simulation uses its *own guess* of the artefact's form, so it cannot see its own residual
   bias.
4. **Robust expert remedies exist:** small-scale variogram fits; sparse sampling with pooled noise.
   They are fair, at a precision cost.
5. **Each of the six hidden sets carries one artefact; all six must pass.**
6. **The tolerance comes from calibration and is tight:** the reference's worst error is 0.072,
   TOL 0.09, so the reference's worst sits at 0.80 × TOL.

**Observed difficulty profile.** Errors are given as a fraction of the tolerance.

| Who | Result |
|---|---|
| Quick Opus proxy | passed; worst error 0.68 × TOL |
| Careful Opus proxy | failed at 1.04 × TOL (a systematic upward bias from an elaborate noise model) |
| Platform (GPT-6-sol max, Claude Opus 5.5 low) | **both failed → approved** |

So our proxies are at least as strong as the platform models. **Target for the new task:** proxy
errors at about 0.8–1.3 × TOL on their worst hidden set, from honest residual biases, while our
reference stays at or below about 0.8 × TOL across Monte Carlo replicates.

## What came close, and what did not (all in `docs/task-381775/PROJECT_LOG.md`)

- **Concept v3, single-particle-tracking anomalous exponent** (same anatomy: blur vs localisation
  noise; artefacts drift / confinement / bleaching / blinking). The quick proxy passed, worst
  0.51 × TOL. It found noise-cancelling non-overlapping displacement products, common-mode drift
  removal and an exact blurred confined-fBm fit. It was close, but easier than #381774, because the
  remedy for each artefact is clean and well known.
- **Too easy:**
  - fully stated parametric models (Hawkes v1–v3, joint model with delayed entry);
  - precision-only tasks (exact Roy p-values: the stdlib `Decimal` defeats them);
  - forecasting relative to the Bayes ceiling: a general structured model reaches the ceiling.

## What the research must deliver

Find estimation problems with the full #381774 anatomy where **the expert remedy for at least one
artefact is not clean**. That means a remedy with a real bias/variance or identification trade-off,
or one that is easy to over- or under-correct, so that even careful agents land near the tolerance.
Prefer problems where:

1. the measurement or observation process has ≥ 2 built-in opposing biases (aggregation,
   discretisation, censoring, detection thresholds, smoothing, rounding, resolution, finite
   window, noise);
2. the artefacts are realistic acquisition or instrument effects, and their **form cannot be
   anticipated** from the text;
3. a robust, published-or-derivable remedy exists, so the task is fair, but it costs precision and
   has tuning choices;
4. the truth is known by construction (simulation) and the reference can be calibrated by Monte
   Carlo;
5. the problem is real research in Statistics & Probability, with no overlap with the approved
   TB-Science tasks or with #381774/#381730;
6. it fits 2 CPU / 4 GB, 600 s per run, numpy/scipy/pandas/numba, and data well under 100 MB.

Candidate areas to examine (not exhaustive):

- **statistical seismology:** Gutenberg–Richter b-value under magnitude rounding, catalog
  incompleteness that varies in time (short-term aftershock incompleteness), magnitude errors,
  merged magnitude scales; b-positive estimators;
- **hydrology:** long memory / Hurst phenomenon under temporal aggregation, detection limits,
  rating-curve shifts, trends;
- **surface metrology:** roughness exponent from AFM images with tip dilation (a nonlinear blur),
  noise, tilt and bow;
- **physiology:** DFA scaling exponents with nonstationarities and missing beats;
- **ecology / epidemiology:** dispersion of counts under imperfect detection and reporting delays;
- **spatial statistics:** Matérn smoothness under nugget, measurement error and preferential
  sampling;
- **extreme-value / tail-index estimation** under rounding, censoring and serial dependence.
