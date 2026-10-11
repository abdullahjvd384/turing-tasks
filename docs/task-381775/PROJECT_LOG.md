# Project log — TB-Science task #381775 (`preferential-sampling-site-mean`)

Turing eval platform, project "Terminal Bench Science" (projectId 198). Slot restarted from scratch on
2026-10-10 at the author's request. Earlier designs for this slot (joint longitudinal–survival model,
idea research, concept trials, b-value, fractal-rate spike trains) were deleted; the committed ones are
in git history (`ac1766a`), the uncommitted b-value / spike-train prototypes are summarised in the
session notes only.

---

## 1. Idea (2026-10-10)

Chosen by the author from an external idea search ("Candidate 1"): **preferentially sampled
geostatistics** (Diggle, Menezes & Su 2010, JRSS-C 59:191–232). Survey samples of a contaminant field
were taken preferentially where contamination is high; estimate the site-average log-concentration.

Why it can break careful agents (the escape-route audit that failed every previous design):
- **(a) self-simulation:** the model must be stated (identifiability needs the log-linear sampling
  link), so agents can simulate it. Difficulty instead comes from the inference: a latent Gaussian field
  coupled to a point process, solved in numpy within 600 s, with subtle numerical-statistical traps
  (§2) that even a correct implementation of the joint model falls into.
- **(b) clean subsample:** none. Selection acts at every location; the empty areas are informative
  (few samples = low contamination), and every location-based reweighting is biased.
- **(c) cancellation:** none.

## 2. Kill test and reference development (`.calib_tmp/ps/`, not in git)

Simulator: exact Matérn(ν = 1) field by circulant embedding on 200×200 cells over 10×10 km; Poisson
sampling with log-intensity α + βS (+ γ·road distance); values = μ + S + N(0, τ²); truth = average of
μ + S over the cells.

**Kill test, 12 sites, β = 1.5, σ² = 1, φ = 1 km, ~400 samples (error in the site average):**

| method | mean | sd | worst |
|---|---|---|---|
| sample mean | +1.26 | 0.33 | 1.93 |
| Voronoi (polygonal) declustering | +0.35 | 0.11 | 0.55 |
| cell declustering (Deutsch) | +0.55 | 0.16 | 0.96 |
| inverse-intensity weighting (KDE) | +0.61 | 0.14 | 0.95 |
| GP MLE + kriged block average, sampling ignored | +0.34 | 0.12 | 0.56 |
| joint Laplace, 24² grid, mode | +0.09 | 0.06 | 0.20 |
| joint Laplace, 32² grid, mode, **size-bias correction** | **+0.011** | 0.061 | 0.141 |

Findings during development:
- **Thread oversubscription:** multithreaded BLAS under contention made a 578² Cholesky take ~1 s
  instead of 10 ms. All scripts force single-threaded BLAS.
- **Within-cell size bias:** inside a grid cell a sample sits where S is high (intensity ∝ e^{βS}),
  so its expected field exceeds the cell average by β·v_w (v_w = within-cell variance of S). Without
  the correction the joint fit is biased upward (+0.03 to +0.06 on a 24² grid).
- **Mode vs mean under censoring:** with a detection limit, cells whose samples are all censored have
  a truncated posterior whose mode sits at the cap. With the true hyperparameters, mode − posterior
  mean was +0.13 to +0.22. The reference therefore reports the posterior mean (HMC preconditioned by the
  Laplace Hessian).

**Traps test, 9 sites, roads (3, γ = −0.6) + detection limit at the 20% quantile:** Voronoi / kriging
with LOD/2 substitution +0.40 / +0.41; joint ignoring roads −0.10 (sd 0.17, worst 0.45); joint with
LOD/2 substitution +0.05; joint full model, mode +0.11 → posterior mean being verified (§3).

**Posterior-mean test with 25% censoring** (`kill4`, stopped after 2 sites): full model posterior mean
+0.18, mode +0.26; hyperparameters fitted with censored data drift (σ² 0.66 vs 1.0 on one site).
**Road discretisation** (12 road-only sites, no censoring): exact within-cell integration of e^{γd}
+0.023 (sd 0.053, worst 0.108) vs cell-centre distance +0.021 (sd 0.050, worst 0.096) — no effect; with
roads and no censoring the reference is unbiased.

**Decision (2026-10-10): drop the detection-limit trap.** With many censored samples in the sparse
low areas the Laplace-approximated marginal likelihood biases the hyperparameters, so a correct
reference would need full MCMC over the hyperparameters (slow, risky within 600 s). A biased
reference would force a loose tolerance. Kept: strong preferential sampling + road accessibility
(ignoring roads: −0.10 mean, worst 0.45). Reference: Laplace mode on a 32² grid with the within-cell
size-bias correction (no HMC: without censoring the mode was closer, +0.011 vs −0.024 for the mean).

## 3. First build, blind trials v1 (2026-10-10)

Built: generator (`dev/task-381775/provenance/generate_data.py`, 3 dev + 6 hidden sites, ~400 samples),
reference, verifier (hardened harness from the earlier #381775 / #381774 builds), digest-pinned
Dockerfiles, `task.toml`. Brief for the trials = the facts checklist (sandbox `C:/Users/abdul/ps_trials/`,
outside the repo; CLAUDE.md contains nothing about this design).

- **Quick blind agent** (~20 min, `evidence/blind_trials/quick_v1/`): implemented the full joint model
  (24×24 grid, Laplace mode, no within-cell size-bias correction). Hidden v1 (~400 samples): errors
  +0.01 to +0.28, **fails hidden_5** (+0.28) — systematically high on every site.
- **Careful blind agent** (~3 h, `evidence/blind_trials/careful_v1/`): SPDE Matérn on an extended fine
  grid, bilinear interpolation, Laplace + skewness correction validated against HMC, INLA-style
  averaging over the hyperparameters, its own empirical grid-bias correction. Hidden v1: errors −0.071
  to +0.076, **passes** comfortably at any sensible tolerance. A top-level careful agent solves the
  site-mean target.

## 4. Hardening (2026-10-10)

- **Sample size ~1000 per site** (`ntest.py`, 6 replicates of the hidden_1 spec): reference sd 0.060 →
  0.024, quick agent's program +0.14 → +0.10 (sd 0.016), Voronoi +0.35 → +0.25. The reference's cost
  depends on the grid, not on n.
- **Reference accuracy** (`reftest*.py`, n = 1000): 32² mode +0.029 (worst 0.062); 32² HMC mean +0.011
  (0.042); 40² mode +0.014 (0.044); **40² HMC mean −0.004 (0.032)**. Final reference: hyperparameters
  on 32² (Laplace marginal likelihood, L-BFGS-B, ftol 1e-7 — same estimate, half the evaluations),
  then 40² mode + HMC posterior mean. CPU 110 s single-threaded on the slowest site; BLAS pinned to 2
  threads at grading (an unpinned BLAS sizes its pool from the host core count).
- On the regenerated hidden sites (~1000 samples) the reference is unbiased (−0.081…+0.050, mean ≈ 0),
  **but the quick agent's program now passes** (+0.05…+0.10): its systematic bias is only ~2× the
  reference's noise, so site_mean alone does not discriminate.
- **Second target: `exceed_frac`**, the fraction of the site area above a per-site action level
  (`site.json`). Regulators ask exactly this; it is a nonlinear functional of the latent field, so
  thresholding any single map (kriged or posterior-mode) is biased, and the correct answer is a
  posterior expectation with the within-cell variance. Prototype (`exceed_test.py`, 4 replicates):
  reference errors −0.004…+0.006 (sd ≈ 0.005); correct joint model with plug-in thresholding −0.017 to
  −0.024. Naive sample fraction is 0.26–0.45 too high (true area 13–41%, samples above the level
  41–83%).
- Detection-limit censoring stays out (§2).

## 5. Calibration (running)

`evidence/calibrate.py`, fresh seeds 60000 + rep, 25 replicates × 6 hidden specs: reference + naive,
voronoi, cell_declus, ht_kde, kriging on all 25; joint_plugin and joint_coarse (the quick agent's
approach) on replicates 0–5. Interim (2–3 replicates per spec): every shortcut fails both targets by a
wide margin; joint_plugin's exceedance bias is smaller than in the prototype (−0.023 worst so far) —
to be judged on the full run.

## 6. Smooth version too easy; hardening attempts (2026-10-11)

- Calibration of the smooth version (φ 0.8–1.4 km, ~1000 samples, `calibration_runs_smooth_v2.jsonl`):
  reference worst 0.10 / 0.027 (hidden_5 refit with 1100 samples and β 1.5 after its first spec gave
  0.23 / 0.069). The map-thresholding plug-in with the correct model is only −0.005…−0.01 off on
  exceed_frac, so that target does not separate careful from correct.
- **Blind trials v2 (final two-target brief, TOL 0.125 / 0.035):** quick agent (30×30 dense grid, mode,
  Φ-with-posterior-sd exceedance) **passes all 12 checks** (worst 0.76 × TOL); careful agent (fine grid,
  sub-cell correction, HMC) passes (worst 0.83 × TOL). Programs in `blind_trials/quick_v2/`,
  `careful_v2/`.
- Hidden structures tried and rejected (author's research points 2–4: hide the form, state the
  category, must be detectable):
  - **closed land parcels** (`access_kill.py`, `zi_kill.py`): the stated model is biased −0.06…−0.29,
    but a zero-inflated access model cannot tell closed parcels from clean areas (fitted closed
    fraction ≈ 0) — not identifiable in practice, so unfair;
  - **unrecorded hotspot not targeted by the crews** (`hs_kill.py`): the stated model is unbiased
    (−0.04…+0.03) — with ~1000 samples the background sampling covers the hotspot.

## 7. Rough field: the computational-statistics crux (2026-10-11)

Mechanism (performance-bar type, as in approved tasks): the correlation range is 0.35–0.6 km on the
10 km site. Accuracy then needs a latent grid of ~0.1 km (≈15,000 nodes); dense covariance algebra is
far too slow for 600 s, and coarse grids are biased. The expert route is the sparse SPDE/GMRF
representation of the Matérn(1) field (exact SPDE case; Lindgren, Rue & Lindström 2011).

**Kill test (`rough_kill.py`, φ = 0.45, ~1500 samples, 4 sites; agents' actual programs, 600 s):**
quick_v1 +0.27…+0.34; **quick_v2 +0.22…+0.28** (exceed +0.03…+0.05); careful_v1 (adaptive SPDE)
−0.02…+0.03; the dense reference timed out.

**SPDE reference** (`solution/estimate.py`, prototyped in `evidence/spde_ref.py`): 0.1 km grid + 1.25 km
buffer, sparse LU + Schur complement, exact log det from the Neumann eigenvalues, bilinear
interpolation, analytic sub-grid size-bias offset β·Var(S(x) | 4×4 nodes), third-order (skewness)
corrected posterior means δ = −½ H⁻¹ Σ λ_j Var(η_j) l_j with Var from 120 perturbation draws.
Findings: HMC needs tiny steps (LGCP stiffness), and agrees with the correction (16 sites at true θ:
+0.036 vs +0.038); an S-only third-order correction is wrong (the intercept trades off with S); a
divergent evaluation used to corrupt the warm start (hidden_1 +5837, hidden_3 +321, 1003 s) — fixed by
rejecting degenerate modes, tighter bounds and a 360 s fit budget. On the 9 shipped rough sites:
site_mean −0.033…+0.045, exceed_frac +0.001…+0.018, 136–429 s on the loaded machine.

## 8. Blind trials v3 (rough version) and session hand-off (2026-10-11, evening)

- **Quick v3** (`blind_trials/quick_v3/`, ~15 min): found the sparse GMRF route itself (0.2 km grid, INLA-
  style Laplace, posterior MODE, no sub-grid offset, Gaussian-approx exceedance). Hidden rough sites
  with TOL 0.125 / 0.035: site_mean +0.107, +0.093, −0.002, +0.020, +0.116, +0.023; exceed_frac
  +0.024, **+0.052 (1.50 × TOL)**, +0.014, +0.017, **+0.036 (1.02 × TOL)**, +0.018 → **reward 0**;
  systematically high on every site.
- **Careful v3**: was building an advanced solution (sparse Cholesky, variational/Laplace variants) when
  the session had to stop; **stopped unfinished — must be re-run** on the final brief.
- **Calibration (rough specs)**: `calibration_runs.jsonl`, 55 of 150 reference fits done (resumable;
  `calibrate.py` skips finished (spec, rep, est) rows). Interim: reference site_mean mean +0.011…+0.034,
  worst 0.137 (hidden_5: sd 0.085, the most uncertain spec), exceed_frac worst 0.032 (positive lean
  +0.003…+0.016); Voronoi +0.20…+0.75 (fails every replicate); spde_nosb (no sub-grid offset) biased
  +0.03…+0.11; spde_mode rows partly NaN (estimators.py `_spde_fit` must also catch FloatingPointError).
- Provisional `TOL = {"site_mean": 0.125, "exceed_frac": 0.035}` in `tests/test_state.py` (used in the v3
  brief). If hidden_5 keeps forcing a loose site_mean tolerance, give it more samples (as done for the
  smooth version) and recalibrate that spec only.

## 9. Status / next steps (resume here)

1. Fix `estimators._spde_fit` (catch FloatingPointError like the reference), then resume calibration:
   `python calibrate.py 0 3 reference,naive,voronoi,cell_declus,ht_kde,kriging,spde_mode,spde_nosb` and
   `python calibrate.py 3 25 reference,naive,voronoi,cell_declus,ht_kde` (split over workers; single-thread
   BLAS; never run more workers than cores; ~3–5 min per reference fit).
2. Summarise (`summarize_calibration.py TOL_MEAN TOL_EXCEED`); set `TOL` so the reference's worst error over
   all replicates ≈ 0.8 × TOL; decide on hidden_5 (more samples) if it dominates.
3. Re-run blind trials on the final brief (sandbox outside the repo with the dev data, isolated venv with
   numpy 1.26.4 / scipy 1.13.1 / pandas 2.2.2 / numba 0.60.0): quick + careful; grade with
   `grade_trial.py <dir> <python>`. CLAUDE.md must not describe this design while trials run.
4. Controls: `run_controls.py` in WSL + Docker (`EXPECT` lists the shortcuts, type/exploit controls and the
   archived trial programs); Harbor oracle ×5 + nop + offline build; reference runtime on 2 CPUs.
5. README (Difficulty / Reference solution / Verification) with evidence copied to `solution/evidence/`;
   `docs/REVIEW_CHECKS.md` item by item; upload zip via `tools/make_upload.py 381775`.
6. Author writes `instruction.md` from `instruction-facts-checklist.md` with the final stated tolerances
   and the final sample-size ranges (hidden 1,199–1,869; dev 1,289–1,593).
