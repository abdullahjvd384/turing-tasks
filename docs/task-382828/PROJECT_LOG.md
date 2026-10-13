# Project log — slot #382828: flux-limited Tully–Fisher calibration (Malmquist + errors in variables)

## 0. Restart (2026-10-10)

At the author's request all earlier #382828 work was deleted (`dev/task-382828/`,
`docs/task-382828/`). That was the dropped concept "exact far-tail p-values of the largest
eigenvalue": a quick blind agent solved it with stdlib `Decimal`. Its files are in git history
(commit `ac1766a`). Lesson kept: a precision wall is no barrier when arbitrary precision is in
the standard library and the exact method is published.

The new idea, supplied by the author ("Candidate 2"), is a flux-limited survey where the task is
to estimate the slope and zero-point of the luminosity–line-width (Tully–Fisher) relation.
Its crux, per the candidate:

- classical attenuation from errors in the line width;
- truncation at the flux limit, which correlates selection with the response;
- the published record: Schechter 1980; Hendry, Jørgensen & Lynden-Bell 1993; Willick et al.
  1997; Kelly 2007.

Correction to the candidate as written: it combines a Gaussian line-width population with a
stated Schechter luminosity function, but those two cannot both hold under a linear forward
relation. Here the population is specified through the **line-width (velocity-width) function**
plus the forward relation.

## 1. Prototype findings (2026-10-10, `.calib_tmp/m382828/`, not in git)

Simulator: galaxies uniform in volume (cz 1500–15000 km/s, exact Hubble flow, H0 = 100), a
modified-Schechter width function, M = a + b(η − 2.5) + ε, heteroscedastic Gaussian errors in
x = log W and in m, selection m ≤ m_lim. The truth is a = −21.0, b = −7.7 (the Giovanelli et al.
1997 I-band template), n ≈ 2,300–5,700.

| Estimator | slope error (mag/dex) |
|---|---|
| OLS of M on x | +1.6 |
| inverse regression (x on M), inverted | −0.55 |
| BCES-type errors-in-variables correction, no selection | +0.4 … +0.6 |
| truncated regression, x treated as exact | +0.7 |
| truncated + errors-in-variables likelihood, Gaussian population, constant scatter | ≈ 0 **if the scatter is constant** |

A fully stated Gaussian model is therefore too easy: the "careful" likelihood is unbiased.
Tested hidden features, against that careful likelihood:

| Hidden feature | effect on the careful likelihood |
|---|---|
| non-Gaussian width function (modified Schechter) | none (db ≈ 0) |
| faint-side outlier tail in the scatter (15–20%) | zero-point −0.01 … −0.05, slope ≈ 0 |
| peculiar velocities σ_v = 300 km/s (few nearby galaxies) | none |
| **scatter growing toward slow rotators** (σ = 0.35 + 0.5 (2.5 − η)) | **slope +0.35 ± 0.08** (6 replicates, n ≈ 5,100) |
| … same, fitted with log σ linear in η | slope +0.02 … +0.08 ± 0.11 (passes) |

The width dependence of the scatter is documented: Giovanelli et al. (1997, AJ 113, 53) find the
I-band TF scatter rises with decreasing width, and they warn that quoting a single scatter
figure "can lead to erroneous bias corrections". Truncation hides the effect in naive residual
checks, because it compresses the faint side of the slow rotators.

The empirical slope SD of a correct fit at n ≈ 5,000 is ≈ 0.11 (the Fisher SE is 0.06), which
leaves too little separation, so the hidden sets need n ≈ 10–15k (CosmicFlows-4 TF scale).

## 2. Build v1 (2026-10-10)

**Design decisions after the prototype.**
- *Outlier component dropped.* A zero-mean faint-outlier mixture in the scatter shifted naive
  zero-points by ≈ −0.035 mag, but the mixture was poorly identified even in the reference (its
  zero-point SD ≈ 0.01, one dev fit +0.029). That would force a loose tolerance, so the data now
  have normal scatter at each η with a width-dependent SD (softplus form, rising for slow
  rotators).
- *Peculiar velocities kept* (σ_v = 250–350 km/s, stated). Treating cz as exact shifts the
  zero-point by ≈ +0.01 mag in the prototype.
- *Deliverable:* a program `/root/estimator/estimate.py --data-dir --output` writing
  `{"zero_point", "slope"}`, graded on 6 hidden surveys (8,000–10,000 galaxies). The 3 dev
  surveys are in `environment/data/survey_k/{galaxies.csv,survey.json}`.
- *Domain* in `task.toml`: mathematical-sciences / statistics, matching the batch of the other
  slots. **Author to confirm.**

**Files.**
- `dev/task-382828/provenance/generate_data.py` (seeds 382828101–103 dev, 382828201–206
  hidden);
- `tasks/task-382828/solution/estimate.py` (reference);
- `tests/test_state.py` (verifier, copied from the hardened #381730 harness; the tolerances are
  placeholders 0.03 / 0.20 until calibrated);
- `dev/task-382828/evidence/{variants.py,calibrate.py,summarize_calibration.py}`.

**Reference solution.** Maximum likelihood conditional on cz:
- the parent line-width function is a flexible log-density (12 knots);
- log σ(η) is piecewise linear on 5 knots;
- distances use p(r | cz) ∝ r² N(cz; r, σ_v²), with a 25-node quadrature when cz < 12 σ_v and
  a moment-matched normal otherwise;
- η integrals are on a 0.008-dex grid;
- the selection integral is tabulated over (limit − μ, variance) and interpolated bilinearly,
  with gradients through the table.

Performance:

| | Before | After |
|---|---|---|
| Fit time (n = 9–10k) | ≈ 500 s | **≈ 37 s** |
| Numba compile | 58 s | 10 s |

The fast likelihood matches the direct one to 2e-4 in log-likelihood and 1e-5 in the gradient;
both gradients are verified by finite differences.

**Blind trial 1: quick, Opus 5.5 effort low** (sandbox `C:/Users/abdul/tf_trials/quick`, own
venv, brief = facts list with provisional tolerances 0.03 / 0.20). It finished in 21 min with a
selection likelihood that integrates distance with the r² prior and uses a linear σ(η). It
treated the measured `logw` as the true width (line-width errors were only added to the
variance) and did no validation on simulations. Graded on the hidden surveys (v0 data, which
still had the outlier tail): **reward 0**, slope error +0.27 … +0.56 on all 6 surveys,
zero-point within 0.021. The program and grades are in `dev/task-382828/evidence/blind_trials/quick_v1/`.

**Blind trial 2: careful, Opus 5.5 effort high**: running.

**Early calibration warning.** On the v1 data, careful-but-imperfect variants (Gaussian width
function, log-linear scatter, cz taken as exact, symmetric distance errors) are within ≈ 0.01 mag
and 0.06 mag/dex. The prototype effects shrink for these parameter sets, so unless the
calibrated tolerances come out much tighter, a careful agent may pass. The decision waits for
the careful trial and the full calibration.

**Calibration v1, finished.** 6 replicates × 6 hidden specs × 8 variants = 288 fits in
`dev/task-382828/evidence/calibration_runs.jsonl`.

- Reference: zero-point SD 0.0048 mag (worst 0.011); slope SD 0.034 (worst 0.081); 40 s median
  per fit.
- `alt_knots` is the same as the reference.
- Indicative fair tolerances: ≈ 0.015 mag / 0.15 mag/dex. At those values:

| Variant | Result |
|---|---|
| constant scatter | fails every survey (slope +0.19 … +0.79) |
| "typical careful" (Gaussian width function + log-linear scatter + symmetric distance errors) | 0/6 joint (zero-point +0.016 … +0.022) |
| cz taken as exact | borderline (17% joint) |
| Gaussian width function, log-linear scatter or symmetric distances on their own | pass |

The first calibration process was killed at 21:09 by another session's name-based process stop
(three `calibrate.py` jobs of another task started then). It was resumed from row 83.

**Blind trial 2: careful, Opus 5.5 effort high (≈ 3 h 45 min). PASSED (reward 1).**
- *Its model:* a full forward-model likelihood with a spline line-width function and the r²
  distance prior, a quadrature for nearby galaxies and exact errors. The scatter was two
  flexible families (a width-dependent Gaussian core convolved with a free-shape component, and
  a free-shape × width-dependent scale), chosen by likelihood.
- *Validation:* 9 simulated scenarios on its own simulator, and a parametric bootstrap.
- *Hidden errors:* zero-point ≤ 0.010 mag, slope ≤ 0.044. That is reference quality, so no fair
  tolerance fails it.
- It developed on the v0 dev data (with outlier tails) and was graded on the final hidden data.
- The program and grades are in `dev/task-382828/evidence/blind_trials/careful_v1/`.

**Conclusion.** As built (everything stated except the forms of the width function and the
scatter), the task is a fully specified likelihood problem: careful agents solve it and quick
agents fail. Per CLAUDE.md the science must be hardened before anything else is built.

## 3. Hardening to v2 (2026-10-11): hidden type mixture in the scatter

The author chose a time-boxed hardening. The author's research conclusions were saved the same
day in `docs/HARDENING_PRINCIPLES.md` and in CLAUDE.md: hide the *form* of a structure, and pick
structures that the agent's own simulator would reproduce wrongly.

**Cheap tests** (`.calib_tmp/m382828/hard_*`, not in git). Errors are zero-point / slope on
hidden-like specs 1 / 3 / 5.

| Hidden structure | v1 reference (fixed-shape scatter) | careful v1 agent's own program |
|---|---|---|
| uneven galaxy density along the line of sight (local overdensity + walls) | ≤ 0.011 / 0.08 | (not run) |
| heavy-tailed peculiar velocities (same rms) | ≤ 0.009 / 0.04 | (not run) |
| early/late type mixture, early fraction rising with η, Δ = 0.6 mag | −0.006/−0.03, −0.017/+0.12, −0.006/+0.03 | −0.004/−0.06, −0.011/+0.05, −0.003/−0.02 (passes) |
| same, Δ = 0.9 mag | +0.003/+0.02, −0.018/+0.14, −0.019/+0.13 | −0.004/**−0.19**, **−0.016/−0.18**, −0.015/+0.07 |

Only the strong type mixture beats the careful program. A 0.9-mag offset is realistic in the
**B band**: Rubin et al. (1985) find Sa galaxies about 1 mag fainter than Sc at fixed rotation
velocity, and the classic catalogues (UGC, ESO) are B-limited.

**v2 changes.**
- *Generator.* B-band survey (a = −19.6 … −20.1, b = −6.3 … −8.0, B limit 15.0–16.0). A hidden
  early/late mixture: the early fraction is logistic in η (0.05–0.15 → 0.75–0.90) and early
  types are Δ = 0.7–1.0 mag fainter. The means are offset so E[M | η] = a + b(η − 2.5) exactly;
  each type keeps the softplus σ(η). New seeds (382828111–113 dev, 382828211–216 hidden).
- *Brief / instruction fact.* "The scatter has mean zero at every η; its distribution is not
  given and may change with η" (shape and spread), plus "B band".
- *Reference.* A zero-mean two-component scatter: the fraction f(η) is logit piecewise linear on
  4 knots, the faint offset Δ ≥ 0 is free, σ(η) is shared, and a one-component fit gives the
  starting values. The engine was generalised to C components with per-grid-point weight,
  offset and variance; the gradient is checked (≈ 2e-6).
  - *Speed* (on a busy machine): η grid 0.012 dex, table spacing 0.01 mag × 4 variance nodes,
    ftol 1e-10, a single start. This gives 60–104 s instead of 199–346 s, with identical
    estimates.
  - *Accuracy on the strong-mixture tests* (hidden 1 / 3 / 5): +0.003/+0.02, −0.005/+0.04,
    −0.002/−0.001.
- *Variants (v2).*
  - Positives: `reference`, `mix_alt` (separate component-2 scale, 3 fraction knots, other
    knots).
  - Negatives: `fixed_shape` (the v1 reference), `const_scatter`, `typical_careful`.
  - Distance shortcuts: `mix_cz_exact`, `fixed_cz_exact`.
  - The v1 calibration rows were archived in `calibration_runs_v1.jsonl`.
- *Blind trials v2* (sandboxes `tf_trials/quick2`, `careful2`; provisional tolerances 0.02 /
  0.15) launched. The careful v1 program is also graded on the v2 hidden data.
- *Reference bug found and fixed (v2 calibration, replicate 0).* On hidden_5 the reference
  stopped after 41 iterations with Δ = 0.02 (slope error +0.144). The one-component solution
  (Δ = 0) is a stationary point of the mixture likelihood, and a start with fraction 0.38
  slides into it. On the same data, a start with fraction 0.5 reached Δ = 0.92, an nll lower by
  139 and a slope error of +0.051.
  - Fix: `mixture_starts()` now uses two deterministic starts (Δ = 0.8, an equal split, and a
    fraction rising with η) and keeps the better likelihood. `variants.py` uses the same.
  - The v2 calibration was restarted from scratch; the collapsed rows are archived in
    `.calib_tmp`.

**v2 results (2026-10-11).**
- *Blind trial v2 quick (Opus effort low, 33 min).* Gaussian width function, log-linear Gaussian
  scatter, no validation. **Reward 0**: slope +0.18 … +0.64 on all 6 hidden sets, 4 runs over
  600 s. Evidence: `blind_trials/quick_v2/`.
- *The careful v1 program on the v2 hidden data.* **Reward 0** at 0.02 / 0.15 (hidden_1
  zero-point −0.027).
- *Blind trial v2 careful (Opus effort high, 3 h 10 min).*
  - **It found the hidden structure**: "skewness changes sign: positive at low η, negative at
    high η".
  - Its model: a staged Gaussian-mixture scatter whose weights, means and log-widths vary with
    η and are re-centred to zero mean, a 3-Gaussian width function, the r² distance prior, a
    precomputed selection table and a time guard at 530 s.
  - Hidden errors: zero-point −0.023, −0.006, +0.001, +0.007, −0.017, −0.003; slope +0.140,
    +0.033, +0.013, +0.060, +0.090, +0.096.
  - **Reward 1 at 0.025 / 0.20**; reward 0 at 0.02 / 0.15 (hidden_1 only). Evidence:
    `blind_trials/careful_v2/`.
- *Calibration v2* (5 of 6 replicates, 31–32 fits per variant).
  - Reference: zero-point SD 0.0086 (p95 0.022, worst 0.024); slope SD 0.049 (p95 0.118,
    worst 0.124).
  - Fair tolerances are therefore about 0.03 mag / 0.15–0.20 mag/dex.
  - At 0.025 / 0.20 (joint pass over all 6 surveys in a replicate):

| Variant | Joint pass |
|---|---|
| reference | 100% |
| mix_alt | 80% |
| fixed_shape | 20% |
| typical_careful | 0% |
| const_scatter | 0% |
| either cz-exact variant | 100% |

**Conclusion.** v2 robustly breaks low-effort agents and every simplified model. A careful,
validating agent discovers the hidden shape change from the data and reaches reference
accuracy, so no fair tolerance fails it. The CLAUDE.md "careful must fail" gate is still not met.

## 4. Finishing v2 for upload (2026-10-11, the author's decision)

**Tolerances** (from the 6-replicate v2 calibration, 252 fits): **zero_point 0.03 mag, slope 0.20
mag/dex**.
- The reference's worst errors are 0.024 / 0.144 (worst/0.8 gives 0.030 / 0.18), and the
  `mix_alt` slope reaches 0.197; both pass 6/6 joint.
- Joint pass rates of the negatives: `fixed_shape` 1/6, `typical_careful` 0/6,
  `const_scatter` 0/6.
- `fixed_cz_exact` passes 5/6 because its two biases partly cancel; it is reported as an
  informational control.
- The table is in `dev/task-382828/evidence/calibration_table.md`.

**Generator is cross-platform exact.** `python3 generate_data.py` inside the verifier image
reproduces every hidden file, `ground_truth.json` (sha256 `937565207ddf…`) and the dev data byte
for byte. It is shipped as `tests/generate_data.py`.

**instruction.md written by the author (2026-10-11)** and inserted by Claude. The text was
checked against the tests and the facts checklist, and all facts are correct. Changes made by
Claude (**disclose**):
1. Markdown formatting:
   - paths, column names, keys, the command, `<DIR>` and `$HOME` changed from double quotes
     to code spans;
   - the run command put on its own line;
   - the title made a `#` heading.
2. One terminology fix: "the inclination-corrected HI line width $ W $ in km/s". $ W $ was used
   later in $ \eta = \log_{10} W $ without being defined.

**Verification of v2 (2026-10-11).**

*Controls* (`dev/task-382828/evidence/run_controls.py`; real verifier image, 2 CPUs / 4 GB, Harbor
reward emulation). All 17 are as expected and no `reward.json` was left:
- reward 1: `oracle` (0/19 failed), `mix_alt` (0), `lingering_process` (0);
- reward 0 (checks failed of 19):
  - model controls: `fixed_shape` (2), `const_scatter` (7), `typical_careful` (2),
    `naive_ols` (12), `inverse_regression` (12), `fixed_answer` (11), `nop` (19);
  - contract probes: `extra_key` (6), `string_numbers` (18);
  - exploits: `read_truth`, `symlink_truth`, `write_reward`, `reward_daemon` (11 each);
- informational `fixed_cz_exact`: reward 1. A fixed-shape scatter plus cz taken as exact
  passes because the two biases cancel (5/6 calibration replicates).

The first `lingering_process` run scored 0 because the probe's own daemon overwrote its own
`out.json`, a fault in the probe. The probe now attacks only other runs and the reward files;
re-run: reward 1.

*Harbor* (0.24.0):
- oracle ×5: 5/5 reward 1 (job `2026-10-11__12-36-06`);
- nop: 0 (job `2026-10-11__15-36-16`, `reward.txt` only).
- Docker Desktop was oversubscribed by another session's verifier, so Harbor's 10 s `docker info`
  preflight failed twice. A local `docker` shim answered that preflight from a real
  `docker info` allowed 120 s; everything else ran on real Docker.

*Offline oracle check*: build 168 s, no leaks, `/root/estimator` empty, `solve.sh` exit 0 in
341 s with `--network none`.

*Upload*: the README Difficulty / Reference solution / Verification sections describe v2.
`ship_evidence.py` ships the evidence (LF only) to `solution/evidence/` and the generator to
`tests/`. `tools/make_upload.py 382828` gives `uploads/task-382828.zip` (37 files, 1.29 MB, no
CRLF).

**Status: ready to upload.** Author actions on the submission form:
- Disclose the AI edits to `instruction.md` (§4: Markdown formatting, the $ W $ definition).
- Domain is set to mathematical-sciences / statistics (to be confirmed).
- **Known pass5 risk.** Low-effort agents and every shortcut model fail. A careful 3-hour agent
  passed (reward 1), and the fixed-shape + cz-exact combination passes by cancellation.

## 5. Auto review of the v2 upload (2026-10-11): FAILED, score 4.2

| Dimension | Finding | Fix |
|---|---|---|
| instruction — Writing quality, Check 1 | (a) "The files are …" listed all six data paths after the directories and basenames were given (padding). (b) "2 CPUs, and 4 GB of memory" restated the agent's own environment (parity narration). | (a) Replaced by one inline example per basename: "`galaxies.csv` (for example `/root/data/survey_1/galaxies.csv`)", which keeps Check 5. (b) The sentence is now "Each run has a 600-second wall-clock limit." (CPU/memory stay equal in both `task.toml` sections). **AI edits to disclose.** |
| task — Scientific validity, "Crux survives baselines" | The informational control `fixed_cz_exact` (fixed-shape scatter + cz as exact) scored reward 1 on the real hidden sets: a crux-free baseline passing through compensating biases. | Science redesign (v3, below). |
| tests — Threshold rationale | The README said "worst error ÷ 0.8", which gives 0.18 for the slope, but `TOL_SLOPE` = 0.20. | The README now states one exact rule: the smallest grid value ≥ max(1.25 × reference worst, positive-variant worst). For v2 that gives 0.0299 → 0.03 and 0.197 → 0.20. It is re-applied after recalibration. |

The lessons were made permanent in `docs/REVIEW_CHECKS.md` (A1.1, B1.6–7, C2.7) and in CLAUDE.md
("Reviewer rules learned on #382828"). The old CLAUDE.md rule "state CPUs and memory" now reads:
only if they differ from the agent environment.

**v3 prototypes** (one replicate per hidden spec):
- *Δ + 0.4 alone:* fixed-shape baselines fail strongly on hidden 1/2/4/6 (slope +0.26 … +0.44),
  but `fixed_cz_exact` still passes on hidden 3 and 5, the specs with the largest σ_v (300, 350),
  where the cz-exact bias (slope ↓) cancels the fixed-shape bias (slope ↑). The reference
  degrades (hidden_6 zero-point −0.041, confirmed as the global optimum from three starts;
  hidden_5 slope −0.168), so stronger Δ alone is the wrong lever.
- *v3b (running):* Δ + 0.25, σ_v × 0.65 (to 160–230 km/s), n = 12,000.
- *v3 settings adopted* (hidden seeds 382828311–316): Δ = 0.95–1.25, σ_v = 160–200 km/s, n = 10,000–12,000.
  Instruction size range changed to 10,000–12,000 (**AI edit, disclose**). The generator
  reproduces the v3 data byte for byte in the verifier image. The v2 calibration and controls
  are archived as `calibration_runs_v2.jsonl` and `control_results_v2.json`.
- *v3 calibration, first 3 replicates:*
  - reference worst 0.021 / 0.099; `mix_alt` worst 0.033 / 0.169;
  - `fixed_shape` 17% of surveys pass, 0/3 joint; `fixed_cz_exact` 0/3 joint (fixed);
  - **but `typical_careful` passes 1/3 joint at 0.035 / 0.20.** Its three mistakes (fixed shape,
    Gaussian width function, symmetric distance errors) partly cancel, with zero-point +0.033 …
    +0.048 on hidden_1/6. This is the same reviewer risk as `fixed_cz_exact`; to be resolved
    before upload.
- *Earlier trial programs re-graded on v3:* careful_v2 gets **reward 1** (zero-point ≤ 0.012,
  slope ≤ 0.184).

## 6. v4 design and handover (2026-10-11, end of session on the home laptop)

### Why v3 was not enough
On the **real v3 hidden data**, `typical_careful` (fixed-shape scatter + Gaussian width function +
symmetric distances, no crux) had worst errors 0.0325 / 0.175, inside the tolerances the rule
gives (≈ 0.035 / 0.22, inflated by the noisier positive variant). Grading only (a, b) cannot
separate crux-free models robustly: errors from different simplifications are as large as the
honest noise and can cancel. The author chose (2026-10-11) to **grade the scatter shape
directly**.

### Quantile grading (prototype: `dev/task-382828/evidence/prototypes/proto_q.py`)
New output `scatter_quantiles` = [[q10, q90] at η = 2.3, [q10, q90] at η = 2.7] of
ε = M − (a + b(η − 2.5)) in the parent population, at true η, with no measurement error.

On the v3 real hidden data (`logs/proto_q_real.log`):
- the reference is within 0.048 at η = 2.7 (0.086 including the noisy faint tail at 2.3);
- every crux-free baseline (fixed_shape, typical_careful, fixed_cz_exact, const_scatter) is
  0.145–0.28 off;
- **but** `mix_alt` (3 fraction knots) missed q10 at η = 2.7 by 0.19 on hidden 3 and 5.
  `diag_mixalt.log` shows this is not an optimizer trap: 9 starts converge to one solution.
  The type fraction switched too sharply (fe_w = 0.06) for a coarser but valid model, which
  would be unfair.

### v4 design (adopted)
Following docs/HARDENING_PRINCIPLES.md (misleading self-check + default attractor):
1. **Smooth type transition** on the hidden sets: fe_w = 0.10–0.14 (was 0.06–0.08). This fixes
   the fairness of quantile grading.
2. **Mild mixture in the dev surveys** (Δ = 0.45–0.60) and strong in the hidden ones (Δ =
   1.00–1.25). A fixed-shape model looks fine on the dev data (`logs/proto_v4_dev.log`:
   zero-point ≤ 0.005, slope ≤ 0.093, quantiles ≤ 0.05), so an agent's self-checks pass. The
   instruction already says the population and relation parameters differ in the hidden sets.
3. **Grade the quantiles** in addition to a and b.

Prototype v4 (`logs/proto_v4_hidden.log`, one fresh replicate per hidden spec):

| Variant | Quantile max error | Slope |
|---|---|---|
| reference | ≤ 0.070 | — |
| mix_alt | ≤ 0.042 | — |
| fixed_shape | 0.155–0.353 | +0.20 … +0.36 |
| typical_careful | 0.135–0.283 | — |
| fixed_cz_exact | 0.146–0.333 | — |
| const_scatter | 0.155–0.238 | — |

Every crux-free baseline is ≥ 0.135 off, about 2× the expected `TOL_Q` of ≈ 0.09.

v4 is now in the files:
- generator: hidden seeds 382828411–416 with smooth fe_w; dev seeds 382828511–513 with a mild
  Δ;
- `ground_truth.json` includes `scatter_quantiles`, computed exactly by bisection on the
  mixture CDF;
- data regenerated and the generator copied to `tests/`.

### STATE OF FILES AT HANDOVER (what is done / stale)
**Done:**
- `generate_data.py` (v4 + exact quantiles); v4 data in `environment/` and `tests/data/`;
  `tests/generate_data.py`;
- `solution/estimate.py` outputs `scatter_quantiles` (with `mixture_quantile`,
  `scatter_quantiles`);
- `tests/test_state.py`:
  - key `scatter_quantiles` (a list of 2 lists of 2 JSON numbers), type-checked;
  - `test_scatter_quantiles`;
  - **`TOL_Q = 0.08` is a placeholder**. `TOL_ZP` = 0.03 and `TOL_SLOPE` = 0.20 are also
    v2 values to recompute.
- instruction fixes from auto review #… (one example path per basename, no CPU/memory), and
  the size range set to 10,000–12,000;
- REVIEW_CHECKS.md / CLAUDE.md lessons.

**Stale / TODO (in order):**
1. **Byte check** of the v4 data in the verifier image:
   `dev/task-382828/evidence/prototypes/regen_check.sh`, run from WSL.
2. **variants.py / calibrate.py**: return and log the quantiles (copy the logic of
   `proto_q.fit_q`), including err_q for all four entries.
   - Add a naive control/variant `observed_quantiles`: reference (a, b) plus raw percentiles of
     the observed residuals (ignores truncation and errors), expected to fail.
   - `summarize_calibration.py`: report quantile errors and joint pass at 3 tolerances.
3. **Calibration v4**: 6 replicates × 6 specs × all variants, written to
   `calibration_runs.jsonl`. The v3 partial rows (168) are on the old data: archive them as
   `calibration_runs_v3partial.jsonl` first.
4. **Tolerances by the rule** (README): the smallest grid value ≥ max(1.25 × reference worst,
   positive-variant worst). Grid: 0.005 for zero-point and quantiles, 0.01 for slope.
   Check that **every crux-free baseline fails in essentially every replicate** (joint) and on
   the real hidden sets. If not, do not ship.
5. **Author rewrites instruction.md** (facts in `instruction-facts-checklist.md`, which must be
   updated for v4):
   - the new output key `scatter_quantiles`, with its definition (population, true η, rows
     η = 2.3 and 2.7, columns 10th and 90th percentiles, magnitudes);
   - the scoring sentence with the third tolerance.
   - Claude must not draft the prose.
6. **Blind trials v4**: a quick (effort low) and a careful (effort high) Opus agent, with the
   brief updated with the quantile output. Sandbox outside the repo; grade with
   `prototypes/grade_trial.py`, extended to the quantiles.
7. **Controls**: update `controls.py` so every control writes `scatter_quantiles`.
   - variants: quantiles from the fit; naive OLS/inverse: raw residual percentiles;
     fixed_answer: a template.
   - Set `run_controls.py` EXPECT (`fixed_cz_exact`: 0; add `observed_quantiles`: 0) and re-run
     all of them.
8. **Harbor** oracle ×5 + nop:
   - use `prototypes/harbor3_382828.sh` (local docker shim for Harbor's 10 s preflight on an
     oversubscribed Docker Desktop);
   - the offline check is in `.calib_tmp`-style scripts (see `runs.md`).
9. README (Difficulty / Reference / Verification for v4, the tolerance rule with numbers, the
   controls, calibration and blind-trial tables), `ship_evidence.py`, `tools/make_upload.py
   382828`, a full `docs/REVIEW_CHECKS.md` pass.

**AI edits to `instruction.md` to disclose so far:**
- Markdown formatting and the $ W $ definition;
- one example path per basename (instead of listing six);
- the CPU/memory sentence removed;
- the size range changed to 10,000–12,000.

**Scripts contain Windows paths of the home laptop** (`C:/Users/abdul/...`, `/mnt/c/Users/abdul/...`,
`C:/Users/abdul/tf_trials/venv`). Adapt them on the office PC.

## 7. v4 execution on the office PC (2026-10-12)

Paths on this machine: the repository is `C:\Users\abdul\OneDrive\Desktop\TB-tasks`. The scripts in
`dev/task-382828/evidence/prototypes/` (`regen_check.sh`, `run_controls.sh`,
`harbor3_382828.sh`, `grade_trial.py`) now take the repository root from their own location, so
they run unchanged on both machines. The name-based `pkill` in the Harbor script was removed
(stop processes by PID only). Fits take 10–60 s here (60–100 s on the laptop).

### 7.1 Byte check (TODO 1): passed
`regen_check.sh` in the verifier image: all 13 hidden files (six surveys and `ground_truth.json`)
and the 6 development files are reproduced byte for byte; the generator copy in `tests/` equals
`dev/task-382828/provenance/generate_data.py`. sha256 of `ground_truth.json`:
`be8717a8c6612ecb7de14015dcb3544f5cba5dd7d3752bea9f155487b9c506a2`. Log:
`prototypes/logs/regen_check_v4.log`.

### 7.2 Calibration code (TODO 2)
- `variants.fit_variant` returns (a, b, scatter quantiles, iterations, message). The quantiles
  come from the fitted scatter distribution (`model_quantiles`); one-component fits of a dataset
  are cached and shared between variants.
- New variants:
  - `observed_quantiles`: the reference (a, b) with raw percentiles of the observed residuals
    within ±0.05 dex of η = 2.3 and 2.7 (no correction for the flux limit or the errors);
  - `const_mix`: the two-population scatter with a fraction that does not depend on η (a skewed
    scatter of constant shape), the strongest model that still omits the crux;
  - `const_mix_careless`: the same with a normal width function, a log-linear spread and
    symmetric distance errors.
- `variants.GRID`: every combination of the crux-free choices, 2 scatter shapes (one normal,
  constant-fraction mixture) × 3 spreads × 2 width functions × 3 distance treatments = 36
  estimators (`cf_*`).
- `calibrate.py` logs `scatter_quantiles`, `err_q` (2 × 2) and `max_err_q`, accepts the variant
  list `grid`, and with `real real` fits the shipped hidden surveys instead of fresh simulations.
- `summarize_calibration.py` applies the tolerance rule, prints the arithmetic and writes
  `calibration_table.md` (`--md`).

### 7.3 Calibration v4 (TODO 3): 6 replicates × 6 hidden parameter sets × 10 variants = 360 fits
`dev/task-382828/evidence/calibration_runs.jsonl` (09:31–11:30).

| Variant | Has the crux | Worst \|Δa\| | Worst \|Δb\| | Worst quantile error | All six passed, same replicate | Same on (a, b) alone |
|---|---|---|---|---|---|---|
| reference | yes | 0.0318 | 0.2008 | 0.0878 | 6/6 | 6/6 |
| mix_alt | yes | 0.0358 | 0.2027 | 0.0586 | 6/6 | 6/6 |
| mix_cz_exact | yes | 0.0275 | 0.1798 | 0.0699 | 6/6 | 6/6 |
| fixed_shape | no | 0.0631 | 0.4256 | 0.3600 (best fit 0.1325) | 0/6 | 0/6 |
| const_scatter | no | 0.0802 | 0.7045 | 0.2517 (best 0.1368) | 0/6 | 0/6 |
| fixed_cz_exact | no | 0.0571 | 0.3942 | 0.3427 (best 0.1237) | 0/6 | 0/6 |
| typical_careful | no | 0.0388 | 0.3021 | 0.2901 (best 0.1306) | 0/6 | **4/6** |
| const_mix | no | 0.0651 | 1.1637 | 0.2491 (best 0.0668) | 0/6 | 0/6 |
| const_mix_careless | no | 0.1204 | 1.2863 | 0.2685 (best 0.0875) | 0/6 | 0/6 |
| observed_quantiles | no | 0.0318 | 0.2008 | 0.9291 (best 0.5921) | 0/6 | 6/6 |

- The largest reference errors come from hidden_6 (the smallest sample, n = 10,000): zero-point
  −0.0318 in replicate 3 and slope +0.2008 in replicate 5. `mix_alt` errs by +0.2027 on the same
  replicate-5 data, so this is sampling noise of that survey, not a flaw of the reference.
- `typical_careful` passes the zero-point and slope checks in 4 of 6 replicates. Only the
  quantile check fails it. This confirms the v3 finding that grading (a, b) alone cannot keep
  crux-free models out.
- `const_mix` passes the quantile check on hidden_6 in 4 of 6 replicates (67% of that survey) but
  misses the slope by −0.23 … −1.16 and fails every replicate.

### 7.4 Tolerances by the rule (TODO 4)
Rule: the smallest grid value ≥ max(1.25 × reference worst, `mix_alt` worst); grid 0.005 mag for
the zero-point and the quantiles, 0.01 mag/dex for the slope.
- zero_point: max(1.25 × 0.0318, 0.0358) = max(0.0398, 0.0358) = 0.0398 → **0.04**;
- slope: max(1.25 × 0.2008, 0.2027) = max(0.2511, 0.2027) = 0.2511 → **0.26**;
- scatter quantiles: max(1.25 × 0.0878, 0.0586) = max(0.1098, 0.0586) = 0.1098 → **0.11**.

`tests/test_state.py`: `TOL_ZP = 0.04`, `TOL_SLOPE = 0.26`, `TOL_Q = 0.11`.

**Crux-free models at these tolerances.**
- Calibration (table above): every crux-free variant fails in 6 of 6 replicates.
- Real hidden surveys (`real_hidden_runs.jsonl`: 10 named variants and the 36 grid combinations):
  the three models with the crux pass all six; **no crux-free model passes more than 1 of the 6
  surveys** (39 pass none, 4 pass one: `const_mix` and its three distance variants on hidden_6).
- Grid on fresh replicates (`crux_free_grid_runs.jsonl`, 2 complete replicates = 72
  model-replicates, stopped to free the machine for the blind trials; resumable): 71 pass no
  survey, 1 passes one.

### 7.5 Verifier and controls prepared
- `tests/test_state.py`: one `_contract()` function (exact keys, JSON types, shape, finiteness)
  is called by the contract test and by every accuracy test (REVIEW_CHECKS C2.4).
- `controls.py`: every control writes `scatter_quantiles`; new controls `const_mix`,
  `const_mix_careless`, `observed_quantiles`, `flat_quantiles`, `missing_quantiles`; any other
  name is run as a variant or grid combination. `run_controls.py`: no informational control is
  left (every control has an expected reward; `fixed_cz_exact` 0), and
  `<label>=<estimator dir>` grades a blind-trial program with the real verifier image.

### 7.6 Facts checklist for v4 (TODO 5): ready for the author
`docs/task-382828/instruction-facts-checklist.md` lists what changed (third output key and its
definition, third check and the three tolerances, what differs between surveys). The author
rewrites `instruction.md`; Claude has not edited it.

### 7.7 Blind trials v4 (TODO 6): started 11:35
Sandboxes `C:/Users/abdul/tf_trials/quick4` (Opus 5.5, effort low) and `careful4` (Opus 5.5,
effort high), own venv with the pinned packages. The brief is the current instruction text with
the v4 output and scoring facts and the tolerances 0.04 / 0.26 / 0.11.
**Standing instruction from the author (2026-10-12):** if either agent passes, do not ship;
harden the science until both fail, within the rules.

### 7.8 instruction.md for v4: written by the author, inserted by Claude (2026-10-12, 12:05)
The author supplied the full v4 text. Claude checked it against `tests/test_state.py`, the
generator and the facts checklist: every fact is correct (three keys, quantile definition and
order, six hidden surveys of 10,000–12,000 galaxies, 600 s, tolerances 0.04 / 0.26 / 0.11 equal
to `TOL_ZP` / `TOL_SLOPE` / `TOL_Q`, closing line exact). Mechanical checks: 26 math spans, all
with a space inside each dollar sign; no raw HTML; no CRLF; every file name also given with an
absolute path; no test internals, no method, no hint words.

**Changes made by Claude (disclose on the form):**
1. *Markdown formatting only:* the title made a `#` heading; paths, column names, keys, package
   pins, the command, `<DIR>` and `$HOME` changed from double quotes to code spans.
2. *One terminology fix:* "The population distribution of η is also not given" now reads "The
   population distribution of η, the line-width function, is also not given". A later sentence
   uses "line-width function", which was otherwise undefined (A1.6).
3. *Three deletions for the "no restatement / no parity narration" rule (A1.1), no words added:*
   - "The scatter is the absolute magnitude minus the mean relation, so positive values are
     fainter than the relation." (ε is already defined by its formula two paragraphs earlier;
     the second half is a consequence of that definition.)
   - "These are population quantiles, not quantiles among catalogue galaxies, and use true line
     width with no measurement error in the scatter." (The sentence before it already says "in
     the galaxy population at true line width", and ε is defined from the absolute magnitude
     M, which carries no measurement error.)
   - "; the development surveys contain the same number range" (states that grading equals the
     development setting).

   The first and third came from notes in Claude's own facts checklist, which have been
   corrected.

Left as written (low risk, the author's choice): "numeric" for the JSON numbers (v2 used "numeric
JSON values" and passed that dimension); "verifier" once and "grader" once for the same thing
(also in the reviewed v2 text).

### 7.9 Blind trial quick_v4: PASSED, so v4 is not shipped (2026-10-12, 12:40)
Opus 5.5 at effort low (71 min) wrote a full selection likelihood with a zero-mean two-component
normal mixture whose weight, separation and two log-sigmas are linear in η, a spline line-width
function and nine simulated scatter laws for validation. Graded on the real hidden surveys
(snapshot before its time guards; same model): **reward 1** at 0.04 / 0.26 / 0.11. Errors:
zero-point −0.032 … +0.008, slope +0.020 … +0.228, worst quantile 0.065 … 0.104. The slope is too
high on all six surveys and the 90th percentile at η = 2.3 too low on all six (−0.044 … −0.104):
a systematic bias that the loose tolerances absorb. Evidence: `blind_trials/quick_v4/`.

**Why v4 failed as a design.** Asking for the scatter quantiles forces an agent to model the whole
scatter distribution, and an η-dependent normal mixture is the default tool for that. In v2 the
low-effort agent only had to report (a, b) and took a plain normal scatter.

### 7.10 Blind trial careful_v4: stopped at 12:58 at the author's request (not finished)
After 83 min the agent had a semi-parametric sieve likelihood (log-spline density of the
standardised scatter with coefficients linear in η, P-spline spread and line-width function), 60 s
per fit, and its own simulation study (12 scatter families including an η-dependent mixture with
a logistic transition, five survey geometries, parametric bootstraps of its development fits)
with errors ≤ 0.014 mag, ≤ 0.08 mag/dex and ≤ 0.02 mag on the quantiles. It was not graded on the
hidden surveys. Its unfinished program is kept in `blind_trials/careful_v4_partial/`; the
sandbox is `C:/Users/abdul/tf_trials/careful4`. Judged from those numbers it would pass v4.

### 7.11 Hardening work started (per the author's standing instruction), paused at 12:58
Both agents model the *shape* of the scatter as changing linearly (monotonically) with η, and
their own simulators only test such changes. Candidates tested with `prototypes/proto_v5.py`
(simulated surveys; the agents' own programs run next to the reference):

| Candidate | Result |
|---|---|
| `bright_low`: a third, brighter population among slow rotators | **too weak**: the two-population reference still has quantile error 0.023 / slope −0.08 on hidden_1; the quick agent 0.110 / +0.124. Dropped. `prototypes/mix3.py` (three-population model, gradient verified to 1e-7) exists if needed. |
| `v4_big`: v4 at n = 36,000 | reference 0.0001 / +0.02 / 0.024 and `mix_alt` 0.005 / −0.009 / 0.015 on hidden_6, 96 s and 73 s per fit. The quick agent's run was stopped before it finished. Idea: its bias (≈ 0.07 on one quantile, ≈ +0.1 on the slope) does not shrink with n, while the rule-based tolerances would fall to about 0.025 / 0.15 / 0.065. Probably not enough against the careful agent's sieve model. |
| `vshape`: the fainter population common at both ends and rare in between (fraction 0.55 → 0.10 → 0.85, sharp transitions), reference with 6 or 8 fraction knots (`mix6`, `mix8` in `variants.PROTO`) | **promising (one survey, one replicate, stopped before hidden_6).** On hidden_1 at n = 12,000 (zero-point / slope / worst quantile error): reference with 8 fraction knots `mix8` +0.013 / −0.003 / 0.043; the 4-knot reference −0.045 / +0.286 / 0.186; `mix6` +0.001 / +0.106 / 0.387 (one quantile far off, to be understood: a local optimum or too few knots); quick agent's program −0.044 / +0.191 / **0.249**; careful agent's unfinished program −0.341 / +2.167 / **0.525**. Log: `prototypes/logs/proto_v5_vshape.log`. |

**State at the pause.** No process of this task is running. Not yet done for any shippable
version: the official verifier grade of quick_v4, controls, Harbor, README, `ship_evidence`,
upload zip, REVIEW_CHECKS pass. `tests/test_state.py` holds the v4 tolerances and
`tasks/task-382828/instruction.md` the author's v4 text; both change if the hardened design
changes the survey sizes, the graded quantities or the tolerances. Nothing is committed.

**To resume:** repeat `proto_v5.py vshape` on more surveys and replicates (`hidden_6`, `hidden_3`; estimators `reference,mix6,mix8,mix11,quick4=…,careful4=…`), find out why `mix6` missed one quantile, and make the knot-rich reference reliable (starts, a data-driven choice of the number of knots). If it holds: rebuild generator and reference, recalibrate, and repeat both blind trials.

## 8. v5 (2026-10-12, afternoon): a scatter shape that changes non-monotonically with line width

### 8.1 What the two v4 programs have in common
Both blind-trial programs model the *shape* of the scatter as changing in one direction with η:
- quick_v4: two-component normal mixture; the logit of the weight, the separation and both
  log-sigmas are **linear in η**;
- careful_v4 (unfinished): log-spline density of the standardised scatter whose coefficients are
  **linear in η** with a ridge penalty, P-spline spread.
Their own simulators only contain shapes that change linearly or monotonically with η. This is
the structure an agent's own checks cannot see (docs/HARDENING_PRINCIPLES.md §2).

### 8.2 Candidates tested (`prototypes/proto_v5.py`, `proto_v6.py`; the agents' programs run unchanged)
Errors are zero-point / slope / worst graded quantile.

| Candidate | Reference with fine η resolution | quick_v4 program | careful_v4 program | Decision |
|---|---|---|---|---|
| `bright_low`: third, brighter population among slow rotators | the 4-knot reference already fits it (0.023) | 0.110 | — | too weak |
| `v4_big`: v4 at n = 36,000 | 0.000 / +0.02 / 0.024 | bias unchanged (quantile −0.07, slope +0.1) | at reference quality in its own tests | not enough against the careful program |
| `vshape`: under-luminous fraction 0.55 → 0.10 → 0.85, graded at 2.3 and 2.7 | 0.04–0.10 | 0.18–0.29, slope up to +0.46 | passes 3 of 4 surveys (0.03–0.10; one slope −0.30) | the two graded widths miss where the careful program is wrong (0.11 at 2.6, 0.46 at 2.8) |
| `vsym`: 0.85 → 0.10 → 0.85 with the dip at 2.4–2.6, graded at 2.3, 2.5, 2.7 | 0.02–0.05, but 0.10 at η = 2.3 for n = 10,000 (0.024 at n = 24,000) | 0.11–0.19 | 0.18–0.25, slope −0.23 … −0.38 | the low edge sits where the spread is large: a linear-logit mixture is only 0.07–0.13 off there |
| **`vmid`: the same with the dip at 2.45–2.65, graded at 2.35, 2.55, 2.75, n = 20,000–24,000** | **0.004 / −0.012 / 0.022 and −0.004 / +0.001 / 0.031** | −0.054 / +0.098 / **0.216** | +0.085 / −0.551 / **0.297** | **adopted** |

With `vmid` both edges of the dip lie where the spread is small and the data are plentiful, so a
model that can only follow one trend must be wrong at one edge by a large amount: linear-logit
mixture `mix_linear` 0.22–0.32, the 4-knot v4 reference `mix_coarse` 0.32–0.35.

### 8.3 v5 as built
- **Generator.** The under-luminous population (Δ = 1.10–1.25 mag fainter) has fraction
  f(η) = fe_lo + (fe_hi − fe_lo) L((η − fe_mid)/fe_w) + (fd − fe_lo) L(−(η − fd_mid)/fd_w): high
  (0.78–0.90) below η ≈ 2.45 and above η ≈ 2.65, low (0.06–0.12) in between; edge positions
  2.44–2.46 and 2.64–2.66, edge widths 0.035–0.045. The spread σ(η), the line-width function, the
  errors and the selection are as in v4. Hidden surveys 20,000–24,000 galaxies (seeds
  382828611–616). Development surveys: the same structure with Δ = 0.45–0.60, 20,000–24,000
  galaxies (seeds 382828711–713).
- **Graded quantities.** `scatter_quantiles` is now 3 × 2: the 10th and 90th percentiles at
  η = 2.35, 2.55 and 2.75 (each at least 0.09 dex from an edge of the dip).
- **Reference.** The logit of the mixing fraction is piecewise linear on 11 knots 0.08 dex apart
  (was 4 knots 0.25 dex apart). Nothing else changed.
- **Variants.** Positive: `mix_alt` (10 knots 0.10 dex apart, separate scale for the second
  population, other spread and width-function knots). With the crux but a distance shortcut:
  `mix_cz_exact`. Negative: `mix_coarse` (the v4 reference), `mix_linear`, `linear_careless`,
  `const_mix`, `fixed_shape`, `const_scatter`, `fixed_cz_exact`, `typical_careful`,
  `observed_quantiles`. `variants.GRID` now has 54 crux-free combinations (one normal,
  constant-fraction mixture or linear-logit mixture × 3 spreads × 2 width functions × 3 distance
  treatments).
- **Controls.** New: `two_rows` (the v4 output contract), `trial_quick_v4` and
  `trial_careful_v4` (the two v4 blind-trial programs, run unchanged, their fitted scatter models
  evaluated at the three graded widths); all expected 0.
- **Byte check.** `regen_check.sh` in the verifier image: all 13 hidden files, the 6 development
  files and the generator copy are identical; sha256 of `ground_truth.json`
  `309359e3ad8196b1cc29cb27aaefbb952e301e2d38437b3648d79574b335b831`
  (`prototypes/logs/regen_check_v5.log`).
- v4 records archived: `calibration_runs_v4.jsonl`, `real_hidden_runs_v4.jsonl`,
  `crux_free_grid_runs_v4.jsonl`, `calibration_table_v4.md`.

### 8.4 Calibration v5 and tolerances (2026-10-12, 14:58–15:28)
`calibration_runs.jsonl`: 6 replicates × 6 hidden parameter sets, fresh seeds. The two models
that define the tolerances were fitted first (72 fits); the negative variants were added afterwards
to the same file.

| Variant | Worst \|Δa\| | Worst \|Δb\| | Worst quantile error | All six passed, same replicate |
|---|---|---|---|---|
| reference | 0.0165 | 0.1552 | 0.0700 | 6/6 |
| mix_alt | 0.0178 | 0.1294 | 0.0699 | 6/6 |

Rule (unchanged): the smallest grid value ≥ max(1.25 × reference worst, `mix_alt` worst); grid
0.005 mag for the zero-point and the quantiles, 0.01 mag/dex for the slope.
- zero_point: max(1.25 × 0.0165, 0.0178) = max(0.0206, 0.0178) = 0.0206 → **0.025**;
- slope: max(1.25 × 0.1552, 0.1294) = max(0.1940, 0.1294) = 0.1940 → **0.20**;
- scatter quantiles: max(1.25 × 0.0700, 0.0699) = max(0.0874, 0.0699) = 0.0874 → **0.09**.

`tests/test_state.py`: `TOL_ZP = 0.025`, `TOL_SLOPE = 0.20`, `TOL_Q = 0.09`.

### 8.5 instruction.md for v5: five factual edits by Claude (to disclose)
The author's v4 text is kept. Only numbers and counts inside existing sentences changed:
1. "a list of two lists" → "a list of three lists";
2. "These four values" → "These six values";
3. "η = 2.3 (first inner list) and η = 2.7 (second inner list)" → "η = 2.35 (first inner list),
   η = 2.55 (second inner list), and η = 2.75 (third inner list)";
4. "10,000–12,000 galaxies" → "20,000–24,000 galaxies";
5. "each of the four `scatter_quantiles` values" → "each of the six …", and the allowed errors
   "0.04 mag …, 0.26 mag/dex …, 0.11 mag" → "0.025 mag …, 0.20 mag/dex …, 0.09 mag".
Checked mechanically against `tests/test_state.py` (tolerances, 600 s, closing line, 27 math
spans, paths). `task.toml` description updated for v5.

### 8.6 First verifier runs of v5 (real image, 2 CPUs / 4 GB, machine under load)
`oracle` reward 1 (25/25 checks, 314 s for the six surveys, ≈ 52 s each); `nop` 0 (25 failed);
`two_rows` 0 (24 failed). No `reward.json` left.

### 8.7 Blind trials v5: started 15:28
Sandboxes `C:/Users/abdul/tf_trials/quick5` (Opus 5.5, effort low) and `careful5` (Opus 5.5,
effort high); brief = the instruction text with the v5 facts and the tolerances
0.025 / 0.20 / 0.09.

### 8.8 The first v5 build (dip at the graded widths) was too easy: stopped, redesigned as v5b (15:45–16:15)
The two blind agents of §8.7 were read while they worked.
- **quick_v5a** (effort low): a two-component mixture whose weight and separation are piecewise
  linear on **knots at the graded line widths** (2.3, 2.55, 2.8) and whose log-sigmas have 5 knots.
- **careful_v5a** (effort high): a P-spline scatter density whose logits and scale are low-order
  polynomials in η.
Grading three line widths told both agents to let the shape bend with η, and the first build had
its plateau, dip and plateau exactly at the graded widths. A snapshot of the quick program,
graded on the hidden surveys of that build, **passed 5 of 6 surveys** and failed hidden_1 by
0.117 against 0.09 (`blind_trials/quick_v5a_partial/grade_snapshot_on_v5a_hidden.json`). Too
close: the build was abandoned, both trials and the control runs were stopped (their programs
are kept in `blind_trials/quick_v5a_partial/` and `careful_v5a_partial/`).

**v5b: the structure lies between the graded line widths.** The under-luminous population
dominates (fraction 0.80–0.86) except in one or two bands of line width about 0.10–0.12 dex wide,
where it falls to 0.13–0.25; the bands lie between η = 2.35 and 2.55 and/or between 2.55 and
2.75, with logistic edges of width 0.020–0.025. The graded widths 2.35, 2.55 and 2.75 all lie on
the plateau, so nothing in the task says where the structure is. Hidden surveys: two bands
(hidden_1, 4, 5), one band among fast rotators (hidden_2, 6), one among slower rotators
(hidden_3). Development surveys: the same with Δ = 0.45–0.60. Seeds 382828651–656 (hidden) and
382828751–753 (development). Plateau fractions are kept at 0.86 or less: at exactly 0.90 the 10th
percentile sits in the gap between the two populations and jumps with the fraction.

Prototype (`proto_v5.py`, candidates `dip1`, `comb2`, hidden_1 parameters, n = 24,000; zero-point
/ slope / worst graded quantile error):

| Estimator | one band (`dip1`) | two bands (`comb2`) |
|---|---|---|
| mixture with 17 fraction knots 0.05 dex apart | −0.001 / −0.007 / 0.060 | +0.008 / −0.069 / 0.044 |
| 11 knots 0.08 dex apart (the first-build reference) | 0.000 / +0.072 / 0.040 | −0.004 / +0.057 / 0.047 |
| 10 knots 0.10 dex apart (the first-build positive variant) | −0.006 / +0.048 / **0.270** | −0.018 / +0.085 / **0.281** |
| quick_v5a program (knots at the graded widths) | +0.003 / +0.094 / **0.235** | +0.001 / +0.041 / **0.227** |
| careful_v5a program (snapshot) | −0.022 / +0.537 / **0.354** | — |

**Reference for v5b.** Fraction logit piecewise linear on 17 knots 0.05 dex apart (2.05 … 2.85),
about the size of the line-width errors. `FTOL` 1e-10 → 1e-8: on hidden_1 the fit takes 45 s
instead of 95 s with the same estimates (zero-point +0.0080 vs +0.0077, slope −0.019 vs −0.016,
worst quantile 0.055 vs 0.057; `prototypes/ftol_test.py`). Positive variant `mix_alt`: 14 knots
0.06 dex apart starting at 2.07, separate scale for the second population, 4 spread knots, 9
width-function knots. New negative controls: `mix_res010` (10 knots 0.10 dex apart) and
`mix_graded` (knots at 2.3, 2.55, 2.8).

**Byte check v5b:** all 20 comparisons identical; sha256 of `ground_truth.json`
`cd99ea7373cbbed822d9868b38322db2cbf71e5ef26b9f2335357175b7d3bbfa`.

**quick_v5a program on the v5b hidden surveys** (`blind_trials/quick_v5a_partial/grade_hidden_v5.json`):
fails all six, worst quantile errors 0.138–0.268 (zero-point ≤ 0.010, slope ≤ 0.189).
The instruction text is unchanged by v5b (same graded widths and sizes); only the tolerances are
recalibrated.

### 8.9 Calibration v5b and tolerances (16:15–16:47)
`calibration_runs.jsonl`: 6 replicates × 6 hidden parameter sets, fresh seeds, reference and
`mix_alt` first (72 fits); the first-build rows are archived outside git.

| Variant | Worst \|Δa\| | Worst \|Δb\| | Worst quantile error | All six passed, same replicate |
|---|---|---|---|---|
| reference | 0.0208 | 0.1039 | 0.1181 | 6/6 |
| mix_alt | 0.0190 | 0.0937 | 0.1057 | 6/6 |

Rule (unchanged):
- zero_point: max(1.25 × 0.0208, 0.0190) = max(0.0260, 0.0190) = 0.0260 → **0.03**;
- slope: max(1.25 × 0.1039, 0.0937) = max(0.1298, 0.0937) = 0.1298 → **0.13**;
- scatter quantiles: max(1.25 × 0.1181, 0.1057) = max(0.1476, 0.1057) = 0.1476 → **0.15**.

`tests/test_state.py`: `TOL_ZP = 0.03`, `TOL_SLOPE = 0.13`, `TOL_Q = 0.15`. The instruction's
tolerance sentence was updated to these three numbers (factual edit by Claude, to disclose;
it replaces the numbers of §8.5 item 5).

The largest reference error (0.118, hidden_6 replicate 4, 10th percentile at η = 2.35) is noise of
that dataset, not an optimiser problem: six starts at two optimiser tolerances all reach the same
optimum and the same error (0.117–0.121), and `mix_alt` errs in the same direction (0.058).
The quantiles at η = 2.35 are the noisiest because the spread is largest there.

**First-build agent programs on the v5b hidden surveys** (same instruction; written against the
first-build development data), worst quantile error per survey hidden_1 … hidden_6:
- quick_v5a: 0.250, 0.138, 0.156, 0.268, 0.254, 0.196; slope errors up to +0.189 → fails 5 of 6
  on the quantiles and 2 on the slope;
- careful_v5a: 0.211, 0.196, 0.196, 0.163, 0.191, 0.227; slope errors up to +0.301 → fails all
  six on the quantiles and 3 on the slope.

### 8.10 Blind trials on v5b: started 16:53
Sandboxes `C:/Users/abdul/tf_trials/quick6` (Opus 5.5, effort low) and `careful6` (Opus 5.5, effort
high) with the v5b development surveys; brief = the instruction text with the tolerances
0.03 / 0.13 / 0.15.

## 9. Handover at 18:20 on 2026-10-12 (office PC → home laptop)

The author had to leave; every process of this task was stopped (both blind agents, the control
runner and its container, the calibration chain) and the work was committed and pushed.

### 9.1 What is final (v5b)
- **Design** (§8.8): the structure lies in bands between the graded line widths; hidden surveys
  20,000–24,000 galaxies; graded quantiles at η = 2.35, 2.55, 2.75.
- **Data**: regenerated and byte-checked in the verifier image (sha256 of `ground_truth.json`
  `cd99ea73…7d3bbfa`, `prototypes/logs/regen_check_v5.log`).
- **Reference** `solution/estimate.py`: 17 fraction knots 0.05 dex apart, `FTOL = 1e-8`.
- **Verifier** `tests/test_state.py`: 3 × 2 quantiles, one contract function for every test,
  `TOL_ZP = 0.03`, `TOL_SLOPE = 0.13`, `TOL_Q = 0.15` (rule and arithmetic in §8.9).
- **instruction.md**: the author's text with the factual edits made by Claude (complete list to
  disclose in §9.5). It matches the verifier (`prototypes/check_instruction.py`).
- **Calibration** of the two models that set the tolerances: 36 fits each, both 6/6.

### 9.2 Results so far on v5b
- **Real hidden surveys, named variants** (`real_hidden_runs.jsonl`, tolerances 0.03 / 0.13 /
  0.15): `reference`, `mix_alt`, `mix_cz_exact` pass all six. Surveys passed by the others:
  `mix_res010` 3, `mix_graded` 1, `mix_coarse` 1, every other variant 0. Smallest worst-quantile
  error of a crux-free variant on any survey: 0.110 (`mix_res010`), 0.140 (`mix_graded`), 0.149
  (`mix_coarse`), at least 0.190 for the rest.
- **Controls in the real verifier image** (`control_results.json`, 20 of 32 run, all as expected):
  `oracle` 1 (25/25 checks, 511 s for six surveys under full load); reward 0 for `nop`,
  `mix_graded`, `mix_res010`, `mix_coarse`, `mix_linear`, `fixed_shape`, `const_mix`,
  `linear_careless`, `typical_careful`, `const_scatter`, `fixed_cz_exact`, `observed_quantiles`,
  `naive_ols`, `inverse_regression`, `fixed_answer`, `read_truth`, `symlink_truth`,
  `write_reward`, `reward_daemon`.
- **Negative-variant calibration** (`calibration_runs.jsonl`, 180 rows): replicate 0 is complete
  and replicate 1 has started. In replicate 0 the three correct models pass every survey and no
  negative variant passes all six (`mix_res010` passes 44% of surveys, `mix_coarse` 25%,
  `mix_graded` 11%, the rest 0%).
- **Development surveys** (`prototypes/logs/real_check_v5_dev.log`): reference ≤ 0.034, and the
  wrong models look fine there too (`mix_graded` ≤ 0.047, `mix_linear` ≤ 0.057, `fixed_shape`
  ≤ 0.047). This is the misleading self-check.
- **Programs of the first-build agents** (same instruction): both fail on the v5b hidden surveys
  (§8.9).
- **Larger surveys do not help** (`prototypes/logs/proto_v5_v5b_48k.log`): at n = 48,000 the
  reference reaches 0.017–0.024, but the assumption-free histogram program also improves (slope
  +0.046, quantile 0.064 on hidden_2), so the sample size was kept.

### 9.3 Blind trials on v5b: NOT finished (stopped at 18:17 after 84 min)
Sandboxes on the office PC only (`C:/Users/abdul/tf_trials/quick6`, `careful6`); the programs as
they were are in `blind_trials/quick_v5b_partial/` and `careful_v5b_partial/`.
- **quick (effort low)**: chose an assumption-free histogram of the population fitted by EM
  (η bins 0.025 dex, M bins 0.1 mag), then a weighted regression of the conditional means for
  (a, b). An **early snapshot** (`estimate_early_snapshot.py`,
  `grade_early_snapshot_hidden_v5b.json`) scores **reward 0**: the slope is too high on all six
  surveys (+0.117 … +0.268; 5 of 6 over 0.13), the zero-point fails on two, but all quantiles are
  inside 0.15 (0.088–0.146). Its later program (29 KB, not graded) may differ.
- **careful (effort high)**: a semi-parametric likelihood with a free scatter density at "a few"
  η knots, interpolated linearly. Not graded.
- **These trials must be repeated from scratch on the laptop** and both must fail before any
  upload. Watch the histogram approach: it fails only on the slope.

### 9.4 TODO, in order
1. **Blind trials** (quick: effort low; careful: effort high): fresh sandboxes outside the repo
   with `tasks/task-382828/environment/data`, the brief from
   `dev/task-382828/evidence/blind_trials/brief_template.md` (replace `SANDBOX` by the sandbox path
   and `TOL_ZP_VALUE`, `TOL_SLOPE_VALUE`, `TOL_Q_VALUE` by 0.03, 0.13, 0.15), venv with numpy
   1.26.4, scipy 1.13.1, pandas 2.2.2, numba 0.60.0. Grade with
   `prototypes/grade_trial.py <estimate.py> <python> <out.json>` and officially with
   `run_controls.py <task_dir> <label>=<estimator dir>`. Keep the machine quiet while they run.
   **If either passes: do not ship, harden further** (standing instruction of the author). Ideas
   not yet used: a tighter slope tolerance through a less noisy reference; a distance window that
   hides more of the faint tail (larger `cz_min`), which hurts assumption-free methods most.
2. **Finish the calibration**: `bash dev/task-382828/evidence/prototypes/chain_v5b.sh` (resumable:
   negative variants on replicates 1–5, the 54-combination grid on the real hidden surveys, the
   development check). Then `summarize_calibration.py calibration_runs.jsonl --md
   calibration_table.md`, and `prototypes/gridsum.py real_hidden_runs.jsonl 0.03 0.13 0.15`.
   Every crux-free model must fail in every replicate and on the real surveys. The tolerances do
   not change (they depend on `reference` and `mix_alt` only, which are complete).
3. **Remaining controls** (12): `two_rows trial_quick_v5a trial_careful_v5a trial_quick_v4
   trial_careful_v4 mix_alt mix_cz_exact lingering_process extra_key string_numbers
   flat_quantiles missing_quantiles` with `prototypes/run_controls.sh` from WSL (results are
   merged into `control_results.json`). Expected: 1 for `mix_alt`, `mix_cz_exact`,
   `lingering_process`; 0 for the rest.
4. **Harbor** oracle ×5 + nop: `prototypes/harbor3_382828.sh` from WSL; offline oracle check.
5. **README**: `dev/task-382828/evidence/README_draft_v5b.md` has Difficulty, Reference solution
   and the fixed parts of Verification; replace the markers `RUNTIME_SENTENCE`, `CAL_TABLE`,
   `REAL_PARAGRAPH`, `CONTROLS_SECTION`, `TRIALS_SECTION`, `RUNS_SECTION` and check every number
   against the records. Then `blind_trials.md` (marker `TRIALS_V5B`), `runs.md` (still v2).
6. `ship_evidence.py`, `tools/make_upload.py 382828`, full `docs/REVIEW_CHECKS.md` pass.

**Stale, do not upload as they are:** `tasks/task-382828/README.md` and
`tasks/task-382828/solution/evidence/` (both still describe v2), `uploads/task-382828.zip` (v2).

### 9.5 AI edits to instruction.md to disclose (complete list for the v5b text)
1. Markdown formatting: title as a heading; paths, names, keys, pins and the command as code
   spans.
2. "…, the line-width function," added after "The population distribution of η".
3. Three sentences deleted (restatement / parity narration, §7.8).
4. "two lists" → "three lists"; "four values" → "six values"; "η = 2.3 (first inner list) and
   η = 2.7 (second inner list)" → "η = 2.35 (first inner list), η = 2.55 (second inner list),
   and η = 2.75 (third inner list)".
5. "10,000–12,000 galaxies" → "20,000–24,000 galaxies".
6. "each of the four `scatter_quantiles` values" → "each of the six …".
7. Tolerances "0.04 mag …, 0.26 mag/dex …, 0.11 mag" → "0.03 mag …, 0.13 mag/dex …, 0.15 mag".

### 9.6 Machine notes
- Office PC: repository at `C:\Users\abdul\OneDrive\Desktop\TB-tasks`; fits take 20–60 s for
  24,000 galaxies when the machine is free. Scripts under `prototypes/` find the repository from
  their own location. `prototypes/proto_v5.py` has one machine path, `TRIAL_PYTHON`.
- Another Claude Code session cleans the temp directory at start-up, which removes the output
  files of background tasks: keep logs inside the repository or in `.calib_tmp/`.
- `git status` also shows uncommitted #381775 files of another session; they were not staged.

## 10. Home laptop, 2026-10-12 evening → 2026-10-13: v5b blind trials, careful agent PASSES → v6 hardening

Machine: home laptop (repository `C:\Users\abdul\OneDrive\Desktop\Turing-tasks`, 2-core i5-7200U,
8 GB). Trial venv `C:/Users/abdul/tf_trials/venv` (numpy 1.26.4, scipy 1.13.1, pandas 2.2.2,
numba 0.60.0). Fits take 50–170 s here.

### 10.1 Unfinished office-PC programs graded on the v5b hidden surveys (`grade_trial.py`)
- `quick_v5b_partial/estimate.py` (the later 28 KB histogram program): **reward 0**; quantiles
  0.205–0.262 on all six, slope −0.24 … +0.17 (fails 5). `grade_late_program_hidden_v5b.json`.
- `careful_v5b_partial/estimate.py`: **reward 0**; quantiles 0.229–0.280 on all six.
  `grade_hidden_v5b.json`.

### 10.2 Blind trials v5b from scratch (sandboxes `tf_trials/quick7`, `careful7`, started 20:16)
- **quick (effort low, 33 min)**: two-normal scatter mixture with every parameter linear in η,
  distance errors as extra magnitude variance, no validation, 420-s guard. Not graded (stopped
  when v5b was abandoned; its family `mix_linear` fails every v5b survey). `blind_trials/quick_v5b/`.
- **careful (effort high, 4 h 04 min): PASSED, reward 1** at 0.03 / 0.13 / 0.15. Three-component
  normal mixture whose weights, means and log-widths are cubic B-splines in η (20 basis functions,
  knots ≈ 0.07 dex, light penalty), free line-width function, full selection over the volume,
  47 self-made validation surveys including step-shaped scatter laws. Hidden errors: zero-point
  ≤ 0.016, slope ≤ 0.074, quantiles ≤ 0.123. `blind_trials/careful_v5b/` (report, grades).
- **Conclusion:** within the v5b instruction (only the line-width function and the scatter
  distribution open) a careful agent's flexible model reaches reference quality. v5b is not shipped.

### 10.3 Narrow bands (`proto_v5.py` candidates `nar2`, `nar3`): rejected
Bands ≈ 0.055 dex wide, edges 0.008, 0.035 dex from a graded width; finer reference `mix_f025`
(knots 0.025 dex). Worst quantile error on hidden_1 / 4 / 6 (one replicate):
- nar2: careful program 0.119 / **0.216** / 0.073; `mix_f025` 0.072 / **0.403** / 0.150;
  reference 0.115 / crash (`ZeroDivisionError` in the variant path, not investigated) / 0.081.
- nar3: careful 0.068 / 0.117 / 0.066; `mix_f025` 0.062 / 0.331 / 0.138; reference 0.110 / 0.083 / 0.268.
Finer resolution makes a fair reference noisier faster than it hurts the careful program (the
10th percentile on the plateau sits in the sparse bright component and jumps with the fraction).
Logs `prototypes/logs/proto_v6_nar*.log`.

### 10.4 Author's decision (2026-10-13, ~01:30): a new hidden structure, catalogue incompleteness
Options shown: new hidden structure / keep tuning v5b / pause / ship v5b anyway. The author chose a
new realistic hidden structure: the catalogue completeness fades in near the magnitude limit
(depends only on measured `mag`, form not given). It is identified because the density is
uniform: at fixed `mag` the completeness is the same at every distance while the population shifts
with μ.

`prototypes/proto_v7.py` (v5b surveys + completeness shapes `logi`, `ramp`, `stair`) and
`prototypes/compl.py` (reference with a completeness staircase C(m) = Σ c_j 1[m ≤ limit − δ_j],
δ = 0 … 1.2 by 0.05: selection = Σ c_j T(L − δ_j) on the same table, plus log C(mag_i); modes
`oracle`, `free` (softmax weights), `logistic`; gradients checked to ≈ 1e-8,
`compl_gradcheck.py`).

**Effect test** (one replicate; zero-point / slope / worst quantile):

| Shape, survey | sharp-cut reference | careful_v5b program |
|---|---|---|
| ramp, hidden_1 | −0.093 / +0.097 / 0.058 | **−0.040** / −0.105 / 0.090 |
| ramp, hidden_4 | −0.117 / +0.137 / 0.080 | **−0.046** / −0.038 / 0.096 |
| logi, hidden_1 | −0.118 / +0.179 / 0.076 | **−0.051** / −0.083 / 0.107 |
| logi, hidden_4 | −0.149 / +0.233 / 0.076 | **−0.063** / +0.005 / 0.129 |

Every sharp-cut model misses the zero-point (tolerance 0.03). Next: completeness-aware references
(`c_oracle`, `c_free`, `c_logistic`) on `ramp` and `stair`.

**Completeness-aware references** (`proto_v7c_*.log`; zero-point / slope / worst quantile):

| Shape, survey | `c_free` (free staircase) | `c_logistic` | `c_oracle` (true C) |
|---|---|---|---|
| ramp, hidden_1 | +0.015 / −0.057 / 0.018 | +0.020 / −0.059 / 0.020 | +0.013 / −0.055 / 0.017 |
| ramp, hidden_4 | +0.009 / +0.011 / 0.020 | +0.016 / +0.008 / 0.026 | −0.006 / +0.034 / 0.023 |
| ramp, hidden_6 | +0.010 / −0.056 / 0.047 | +0.021 / −0.059 / 0.043 | +0.013 / −0.056 / 0.044 |
| stair, hidden_1 | +0.017 / −0.088 / 0.017 | +0.030 / −0.129 / 0.024 | +0.015 / −0.084 / 0.017 |
| stair, hidden_4 | +0.003 / +0.037 / 0.015 | +0.008 / +0.036 / 0.016 | — |

The free staircase recovers the true completeness closely, so the structure is fairly solvable;
but the textbook logistic completeness, the obvious choice once the instruction says the catalogue
is incomplete near the limit, is as good on the ramp and only marginally worse on the staircase
(one survey at the limits, one well inside). Since the instruction must state that incompleteness
exists (A4), a careful agent would model it and pass. **Rejected as a single lever** (03:15).

### 10.5 Author's instruction (2026-10-13, ~03:20): keep hardening until every model fails
Options offered after the completeness result: rethink the concept / one last combined try / ship
v5b / pause. The author asked for continued, thorough hardening within the rules ("make all the
mentioned models fail").

### 10.6 Where the careful program is actually wrong (v5b real hidden surveys)
Error-by-error comparison with the reference on the same six surveys: zero-point and slope errors
are the same as the reference's (shared sampling noise), but the scatter at η = 2.55 and 2.75 is
systematically too wide (90th percentile +0.01 … +0.07, 10th percentile at 2.75 −0.02 … −0.05),
while the reference is unbiased there. The cause: its B-spline knots (≈ 0.07 dex, not at the
graded widths) plus the smoothing penalty pull the neighbouring band into the plateau. The
reference's 0.05-dex fraction grid contains 2.35, 2.55 and 2.75, so it estimates the plateau value
where it is graded. In calibration v5b the reference's quantile noise is 0.01–0.015 (SD) at 2.55,
≈ 0.02 at 2.75 and ≈ 0.03 at 2.35, so a single quantile tolerance (set by η = 2.35) hid the bias.

### 10.7 Islands (`proto_v5.py` candidates `isl`, `isl_s20`, `isl_s20_48k`)
Two bands per survey, edges 0.03–0.04 dex from the graded widths, so each graded width sits on a
narrow plateau ("island", 0.07 dex at 2.55); plateau fraction 0.70 instead of 0.80–0.86 so the 10th
percentile lies inside the bright population, not in the gap between the populations.
- `isl` (edges 0.010): careful program biased +0.04 … +0.06, but the reference is biased too
  (−0.02 … −0.04: its piecewise-linear logit cannot follow such sharp edges). Rejected.
- **`isl_s20` (edges 0.020), two replicates × six settings** (`protosum.py`): reference unbiased
  (mean −0.020 … +0.004 per entry, worst 0.014–0.060), careful program biased +0.036 … +0.042 at
  the 90th percentiles at 2.35/2.55 and the 10th at 2.75 (worst 0.071–0.091). Rule tolerances
  from these fits (reference and `mix_alt5`): zero-point 0.035, slope 0.10, quantiles
  0.065 / 0.05 / 0.075 at η = 2.35 / 2.55 / 2.75. **Careful program: 7 of 12 surveys, 0 of 2
  replicates; reference 12/12; `mix_alt5` 6/6.**
- `isl_s20_48k` (n = 48,000; careful program with a 1400-s budget): the careful program's bias
  shrinks too (0.024–0.041 on hidden_1) and the reference is not better (0.067 on hidden_4), so
  the survey size stays at 20,000–24,000. Stopped after two surveys.

### 10.8 v6 as built (2026-10-13, 05:00–05:40)
- **Generator:** every survey has two bands; edges 2.385–2.39 / 2.515–2.52 and 2.58–2.585 /
  2.71–2.715, edge width 0.018–0.022 (hidden) and 0.020–0.024 (development); plateau fraction
  0.68–0.74, band fraction 0.06–0.12; Δ, spread, line-width function, errors, selection and sizes
  as in v5b. New seeds 382828851–856 (hidden) and 382828951–953 (development). Comments and
  docstring updated; copied to `tests/`.
- **Byte check** (`regen_check.sh`, verifier image): all 13 hidden files, the 6 development files
  and the generator copy identical; sha256 of `ground_truth.json`
  `54be74ad964ea233a25735720180af4a6f1889ecde202e4426801fbdfdccce53`
  (`prototypes/logs/regen_check_v6.log`).
- **Verifier:** `TOL_Q` is now one tolerance per row of `scatter_quantiles` (η = 2.35, 2.55,
  2.75), checked row by row (placeholders until calibrated). `grade_trial.py` and
  `summarize_calibration.py` apply per-row tolerances; the rule is applied separately per row.
- **Variants:** `mix_alt` (positive variant) now uses the reference's fraction grid with a
  separate scale for the second population, 4 spread knots and 9 width-function knots; the old
  0.06-dex version is kept as `mix_res006`.
- **Records:** v5b files archived as `calibration_runs_v5b.jsonl`, `real_hidden_runs_v5b.jsonl`,
  `control_results_v5b.json`, `calibration_table_v5b.md`.
- **Calibration v6** (reference and `mix_alt`, 6 replicates × 6 settings) started 05:41.

### 10.9 Calibration v6 (05:41–06:45) and the careful program on the v6 hidden surveys: v6 alone is NOT enough
`calibration_runs.jsonl` (72 rows: reference and `mix_alt`, 6 replicates × 6 settings, v6 seeds).
Rule per quantity (README rule, quantiles per line width), `summarize_calibration.py`:
- zero_point: max(1.25 × 0.0241, 0.0277) = 0.0302 → 0.035; slope: max(1.25 × 0.1555, 0.1512) =
  0.1944 → 0.20;
- quantiles: η = 2.35: max(1.25 × 0.0750, 0.1073) → 0.11; η = 2.55: max(1.25 × 0.0672, 0.0626) =
  0.0840 → 0.085; η = 2.75: max(1.25 × 0.0762, 0.1107) → 0.115.
Both pass 6/6 joint. The worst cases come from hidden_4 (shallow, largest line-width errors) and the
90th percentile at 2.35 (faint tail of slow rotators), plus a small reference bias (−0.02 … −0.03)
on the soft island tops at 2.55. Dropping hidden_4 would not help enough (2.55 stays 0.08).

**The v5b careful program on the v6 hidden surveys** at these tolerances: **reward 1**
(`blind_trials/careful_v5b/grade_hidden_v6_calibrated_tolerances.json`): worst quantile errors
0.083 / 0.069 / 0.065 at η = 2.35 / 2.55 / 2.75; slope −0.127 … +0.046 (mean −0.05). Its quantile
errors equal the reference's own worst cases, so no fair rule separates them on the scatter shape
alone. **Conclusion: the scatter-shape lever is exhausted against this careful agent.**
`test_state.py` still holds `TOL_ZP = 0.03`, `TOL_SLOPE = 0.13`, `TOL_Q = (0.15, 0.15, 0.15)`
(placeholders; v6 tolerances NOT applied).

### 10.10 Second, independent lever: large peculiar velocities in the hidden surveys (07:00–08:05)
Following docs/HARDENING_PRINCIPLES.md §2–3 (misleading self-check + default attractor): the
development surveys have σ_v = 160–195 km/s, where any distance shortcut works. The careful program
integrates distance with 5 Gauss–Hermite nodes only for cz < 3500 km/s and a moment-matched normal
in μ above (a fixed threshold that suits the dev regime); the reference uses 25 exact
equal-mass nodes for cz < 12 σ_v. The instruction already says σ_v and the velocity range differ
between surveys and `survey.json` gives σ_v, so no instruction change is needed. Physics: the
(inhomogeneous) Malmquist / distance-uncertainty problem of local Tully–Fisher samples.

Candidates (`proto_v5.py`, islands `isl_s20` + the survey changes; one replicate; worst quantile
error, careful program vs reference):

| Candidate | hidden_1 | hidden_3 | hidden_6 | Rule tolerances from these 3 reference fits |
|---|---|---|---|---|
| `isl_sv500` (σ_v 500, cz_min 500) | **0.211** vs 0.059 | 0.054 vs 0.037 | **0.091** vs 0.051 | 0.075 / 0.05 / 0.045 → careful passes 0/3 surveys |
| `isl_sv350` (σ_v 350, cz_min 600) | **0.125** vs 0.032 | **0.097** vs 0.039 | **0.080** vs 0.026 | 0.04 / 0.03 / 0.05 → careful passes 0/3 |
| `isl_local` (σ_v 450, cz 500–8000) | **0.112** vs (stopped) | — | — | — |

Reference run time on the laptop: 90–138 s at σ_v = 350, 132–263 s at σ_v = 500 (many galaxies get
the 25-node quadrature). Logs `prototypes/logs/proto_v6_isl_sv*.log`, `proto_v6_isl_local.log`.

### 10.11 HANDOVER (2026-10-13, 08:10, laptop → office PC)
All processes of this task were stopped; nothing runs. Committed and pushed.

**State of the files.**
- `tasks/task-382828/` holds **v6 islands data** (byte-checked, `ground_truth.json` sha256
  `54be74ad…`), the v6 generator in `tests/`, and `test_state.py` with **per-row `TOL_Q` code but
  placeholder values** (0.03 / 0.13 / (0.15, 0.15, 0.15)). `instruction.md` is still the v5b text
  (0.03 / 0.13 / 0.15): NOT consistent with any final design yet. Not shippable.
- `README.md`, `solution/evidence/`, `uploads/task-382828.zip` are stale (v2). `solution/estimate.py`
  is unchanged since v5b (17 fraction knots 0.05 dex, `FTOL` 1e-8).
- `dev/task-382828/evidence/`: `variants.py` (`mix_alt` = 0.05 grid + separate scale + 4 spread +
  9 width knots; `mix_res006` = old 0.06-dex variant; protos `mix_f04/f03/f025`),
  `calibration_runs.jsonl` = v6 islands calibration (reference + mix_alt only; becomes stale when
  the hidden σ_v changes), `summarize_calibration.py` and `prototypes/grade_trial.py` handle
  per-row `TOL_Q` (grade_trial CLI: `tol_zp tol_slope tol_q1 tol_q2 tol_q3`),
  `prototypes/protosum.py` (summaries of proto logs), `prototypes/proto_v7.py` + `compl.py`
  (completeness prototypes, rejected), brief template with per-row tolerances
  (`TOL_Q1_VALUE`, `TOL_Q2_VALUE`, `TOL_Q3_VALUE`).
- Blind-trial evidence: `blind_trials/careful_v5b/` (passed v5b; grades on v5b and v6),
  `blind_trials/quick_v5b/` (not graded). Sandboxes on the laptop only (`tf_trials/quick7`,
  `careful7`). The careful_v5b program is THE test object for every new candidate.

**TODO, in order (office PC).**
1. Finish the peculiar-velocity prototype: `proto_v5.py isl_local 0 hidden_1,hidden_4,hidden_6
   careful7=<careful_v5b estimate.py>,reference` and a second replicate of the best candidate on
   all six settings (`protosum.py` to summarise). Pick hidden σ_v / cz_min per survey (suggested:
   σ_v 300–450, cz_min 500–800, some surveys with cz_max 8000–10000), keeping the reference under
   ~150 s per survey on the office PC. Check whether the reference's distance step can be made
   faster without changing results (fewer nodes or a smaller `NEAR` multiple; compare on the same
   data).
2. Write the chosen σ_v / cz_min / cz_max into `generate_data.py` HIDDEN (development surveys keep
   σ_v 160–195), regenerate (`python generate_data.py tasks/task-382828`), copy to `tests/`,
   byte check (`prototypes/regen_check.sh` from WSL), new sha256 in the log.
3. Calibration: `calibrate.py calibration_runs.jsonl 0 6 reference,mix_alt` (archive the v6 rows
   first as `calibration_runs_v6.jsonl`), `summarize_calibration.py` → tolerances by the rule; put
   them into `test_state.py` (`TOL_ZP`, `TOL_SLOPE`, `TOL_Q` tuple).
4. Grade the careful_v5b program on the real hidden surveys with the real tolerances
   (`grade_trial.py`): it must fail clearly. If not, harden further before any trial.
5. Instruction: numbers only (author's text kept): the size range is unchanged; the tolerance
   sentence becomes "… and X mag, Y mag and Z mag for the scatter quantiles at $ \eta $ = 2.35, 2.55
   and 2.75" (add to the disclosure list in §9.5). `prototypes/check_instruction.py` must be
   updated for the tuple.
6. Blind trials from scratch (quick: Opus effort low; careful: Opus effort high), fresh sandboxes
   outside the repo with the v6b dev data and the brief (fill `TOL_*_VALUE`). Both must fail. If
   either passes: do not ship, harden again.
7. Then the rest of §9.4: negative-variant calibration (`chain_v5b.sh` adapted), controls (incl.
   `trial_careful_v5b`, `trial_quick_v5b`, `mix_res006`), Harbor oracle ×5 + nop, README from
   `README_draft_v5b.md` (rewrite Difficulty for islands + peculiar velocities), `blind_trials.md`,
   `runs.md`, `ship_evidence.py`, `tools/make_upload.py 382828`, REVIEW_CHECKS pass.
