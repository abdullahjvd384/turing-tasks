# Design brief — Hawkes branching-ratio task (TB-Science #381730)

> Working notes for the author. NOT part of the task folder, NOT the instruction.
> instruction.md must be written by you, in your own words, from the facts in §4.

## 1. One-line summary

Estimate the excitation (branching) structure of a 3-type self-exciting point process
from event data whose background rate varies over the day and which has recording gaps.
Graded against the true simulation parameters.

- Path: `tasks/mathematical-sciences/statistics/hawkes-branching-inference/` (name is a suggestion, max 3 words)
- `[task].name = "terminal-bench-science/hawkes-branching-inference"`
- subfield: `point processes` · tags: `hawkes-process`, `point-process`, `branching-ratio`, `nonstationarity`, `maximum-likelihood`
- Expert estimate: ~6–8 h · agent timeout 18000 · 2 CPU / 4 GB / gpus 0

## 2. The science (why it is hard)

Model: linear multivariate Hawkes process, D = 3 event types,

    λ_i(t) = μ_i(t) + Σ_j Σ_{t_k^j < t} α_ij · β_j · exp(-β_j (t - t_k^j))

- `α_ij` = expected number of type-i events directly triggered by one type-j event (branching matrix; row = child/target, column = parent/source).
- `β_j` = decay rate of kernels emitted by type j (∫ kernel = α_ij, so α is directly the branching ratio).
- `μ_i(t)` = deterministic background rate: an intraday U-shape (high at open/close, low midday), varying ~3–5× within a session.

Traps (each must be verified to actually bite, in the prototype — §6):

| # | Naive move | Effect | Expert move |
|---|---|---|---|
| T1 | Constant baseline μ_i | Intraday clustering is attributed to excitation → α and ρ(A) inflated, endogenous fraction overstated (Filimonov–Sornette "reflexivity" bias) | Time-varying baseline (spline / piecewise / periodic profile), checked by time-rescaling residuals |
| T2 | Over-flexible baseline (very fine bins / spline per few minutes) | Baseline absorbs genuine clustering → α deflated | Choose baseline resolution using scale separation (baseline varies on ≥ hours, kernels on minutes); model selection / held-out likelihood |
| T3 | Treat recording gaps as "zero events" | Baseline pulled down near gaps, compensator wrong → biased μ and α | Likelihood/compensator over observed windows only |

T1 + T2 together are the key: **the error is two-sided**, so an agent can't pass by
just "adding a flexible baseline" — it needs the right flexibility. This is a
judgement call an expert makes and is not a formatting trick.

Real-world workflow: market microstructure researchers estimating the "endogeneity"
of order flow (also used for earthquake aftershock models (ETAS) and for neural spike trains). Who does it: quantitative-finance
statisticians and point-process researchers.

## 3. Data (synthetic, truth known by construction)

- 4 independent datasets, each with its own true (A, β, μ-profile). Use different shapes so a method tuned to one does not transfer:
  1. moderate mutual excitation, ρ(A) ≈ 0.5
  2. strong self-excitation, ρ(A) ≈ 0.75
  3. **no excitation in one or more types** (some α_ij = 0), strong intraday shape (constant-baseline fit will invent excitation)
  4. near-diagonal A, with recording gaps covering ~10% of the time
- Each dataset: ~20 trading sessions × 6.5 h; overnight = not observed (natural gaps) + a few intra-session outages.
- Target 15k–40k events per dataset (enough that estimator noise is well under the trap biases).
- Simulation: branching (cluster) representation — immigrants from inhomogeneous Poisson μ_i(t) via thinning, then offspring generations with Poisson(α_ij) counts and Exp(β_j) delays. Record each event's parent label → **realized endogenous fraction known exactly**. Then delete events falling in unobserved windows (they still existed and triggered children).
- Fixed seeds. Generator script lives only on the grader side (tests/) — never in the agent image.

Files shipped to the agent (per dataset k = 1..4):

- `/root/data/dataset_k/events.csv` — columns `time` (seconds since start of record, float), `type` (integer 0, 1, 2); sorted by time
- `/root/data/dataset_k/observation_windows.csv` — columns `start`, `end` (seconds); events can only appear inside these windows; outside them the process still ran but was not recorded

## 4. Facts the instruction must contain (you write the prose)

Checklist taken from guidelines + Data Quality doc. Each item must appear in instruction.md:

- [ ] Input paths (absolute), file formats, column meanings, time unit (seconds), type labels 0/1/2, meaning of observation windows (process continues during unobserved periods)
- [ ] Model definition: linear Hawkes, the exact kernel parameterisation above, so `α_ij` is unambiguous — **state the index convention (row = triggered type i, column = triggering type j)**
- [ ] Identifiability assumption stated: background is deterministic, does not depend on event history, and is smooth on timescales of ~1 hour or longer; excitation kernels decay on timescales of minutes or less. (Needed, otherwise baseline vs excitation is not identifiable. It does NOT tell the agent the baseline is U-shaped.)
- [ ] Whether the background profile may differ between sessions (decide: same profile every session — recommended)
- [ ] Output path and full schema (see §5), types, precision, key names (closed vocabulary)
- [ ] What is scored: α matrix, spectral radius, endogenous fraction per type, for **all 4 datasets**; binary outcome — pass only if every dataset passes every check
- [ ] Definition of "endogenous fraction" (expected share of type-i events in the observed windows that were triggered by an earlier event, as opposed to background)
- [ ] Whether thresholds are published (recommended: withhold numbers, but name the metrics, e.g. "absolute error on each α_ij")
- [ ] Resource limits (2 CPU, 4 GB)
- [ ] Closing line, exactly: `You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.`

Do NOT include: the method (no "use a spline baseline", no "use EM"), the fact that the baseline is U-shaped, test internals, thresholds that differ from the tests.

## 5. Output contract (draft)

`/root/results/hawkes_estimates.json`:

```json
{
  "dataset_1": {
    "branching_matrix": [[a00, a01, a02], [a10, a11, a12], [a20, a21, a22]],
    "decay_rates": [b0, b1, b2],
    "spectral_radius": r,
    "endogenous_fraction": [f0, f1, f2]
  },
  "dataset_2": { ... }, "dataset_3": { ... }, "dataset_4": { ... }
}
```

All values finite floats; α_ij ≥ 0; decay rates in 1/seconds; endogenous fractions in [0, 1].
Single declared artifact: `artifacts = ["/root/results/hawkes_estimates.json"]`.

## 6. Grading and tolerance calibration

Contract tests first (file exists, valid JSON, exactly 4 dataset keys, shapes 3×3 / 3 / scalar / 3, finite, ranges, ρ < 1).

Correctness per dataset (all must pass):
- every |α̂_ij − α_ij| ≤ τ_α
- |ρ̂ − ρ| ≤ τ_ρ
- every |f̂_i − f_i| ≤ τ_f (f_i = realized endogenous fraction from simulation labels)
- decay rates: either not graded, or graded loosely (relative error ≤ ~30%) — decide after prototype

Ground truth: true simulation parameters and recorded parent labels. These are independent of the oracle because they are known by construction.

Calibration (put numbers in README → Verification):
1. Simulate ~200 replicate datasets per parameter set; run oracle → error distribution. Correct method should pass ≥ 99%.
2. Run naive constant-baseline fit, over-flexible-baseline fit, gaps-as-zero fit, plain Poisson (no excitation) → must fail on at least one dataset each, ideally by a wide margin.
3. Set τ between those: above the 99.5th percentile of oracle error, below the naive bias. If no such gap exists, increase data size or strengthen the intraday shape.
4. Positive variants (DQ requirement): at least 2 alternative correct methods pass, e.g. (a) MLE with periodic B-spline baseline, (b) EM / stochastic-declustering with histogram baseline chosen by held-out likelihood.
5. Cheat attempts that must score 0: all-zeros matrix, identity-ish matrix, outputs copied across datasets, Poisson-only answer.

## 7. Reference solution (solution/)

`solve.sh` → `python3 /solution/solve.py`:
1. Load events and windows.
2. Baseline: μ_i(t) = exp(periodic cubic B-spline in time-of-session), with number of knots chosen by held-out log-likelihood on held-out sessions (cross-validation over sessions).
3. Exponential-kernel log-likelihood with the O(N·D) recursive form, compensator integrated only over observed windows.
4. Maximise with L-BFGS-B (bounds α ≥ 0, β > 0), multiple starts.
5. Compute ρ(A) and endogenous fraction f_i = 1 − ∫_obs μ_i / N_i(obs).
6. Write JSON.

## 8. Task folder layout

```
hawkes-branching-inference/
├── instruction.md            ← you write
├── task.toml
├── README.md                 (Difficulty / Reference solution / Verification)
├── environment/
│   ├── Dockerfile            (python:3.11-slim pinned, COPY data /root/data, mkdir /root/results)
│   ├── requirements.txt      (numpy, scipy, pandas pinned; decide whether to include `tick`)
│   └── data/dataset_{1..4}/{events.csv, observation_windows.csv}
├── solution/
│   ├── solve.sh
│   └── solve.py
└── tests/
    ├── Dockerfile            (pytest==8.4.1, pytest-json-ctrf==0.3.5, numpy pinned; mkdir /root/results /logs/verifier; COPY . /tests/)
    ├── test.sh
    ├── test_state.py
    ├── ground_truth.json
    └── generate_data.py      (generator + seeds, provenance; grader-side only)
```

## 9. Open decisions

1. Framing: order flow of 3 related instruments (natural trading-session gaps) — or seismic / neural spikes?
2. Same baseline profile every session? (recommended yes)
3. Grade decay rates or not?
4. Publish thresholds or withhold? (recommended withhold)
5. authoring/ folder: guidelines say no, Data Quality doc expects it — ask lead.
