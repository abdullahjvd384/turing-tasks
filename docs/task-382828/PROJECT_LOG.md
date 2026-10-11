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
