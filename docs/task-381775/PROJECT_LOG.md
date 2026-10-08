# Project log — TB-Science task #381775 (`joint-model-association`)

Turing eval platform, project "Terminal Bench Science" (projectId 198). Work done with Claude Code,
starting 2026-10-08. This file records every step, decision, error and fix.

---

## 1. Idea selection (2026-10-08)

**Evidence that drove the choice.**

- Fully stated models whose natural fit is correct were solved by every frontier rollout. That
  covers #381730 v1–v3 and #381774 v1–v2.
- #381730 v4 broke rollouts with an incidental-parameter trap: latent variables are plugged in
  instead of integrated out. Its quick blind trial failed 7 of 25 checks.
- #381775 reuses that *mechanism* in a different domain (biostatistics) and stacks a second,
  independent trap.

**Idea.** A joint longitudinal–survival model (Wulfsohn & Tsiatis 1997; Rizopoulos 2012) on
delayed-entry clinical cohorts. The targets are:

- α, the association of the *true* biomarker with the hazard;
- β1, the population mean biomarker slope;
- γ, the treatment effect on the log hazard.

The author approved the idea and asked for the two-trap design ("must break a model").

**Prototype** (`.calib_tmp/jm775/`, not in git), 2 settings × 2 cohorts, errors against the truth:

| Method | α | β1 |
|---|---|---|
| observed values (LOCF) | −0.42 to −0.46 | — |
| two-stage (LMM → plugged-in trajectories) | −0.20 to −0.26 | −0.22 to −0.38 |
| joint ML, delayed entry ignored | +0.04 to +0.22 | −0.01 to −0.14 |
| joint ML, entry handled *given the random effects* (textbook survival fix) | −0.05 to 0.00 | −0.05 to −0.18 |
| joint ML, divided by the **marginal** P(T > e) (correct) | −0.03 to +0.12 | −0.06 to +0.04 |

Prototype bug, found and fixed: the first "marginal" version also started the hazard at entry
inside the integral, which is double conditioning. The likelihood then diverged.

## 2. Build (2026-10-08)

The layout follows the CLAUDE.md repo convention:

- `tasks/task-381775/`: upload contents only.
- `dev/task-381775/`: generator and evidence.
- `docs/task-381775/`: brief, checklist and this log.

**Generator** (`dev/task-381775/provenance/generate_data.py`).

- Event times are exact. With the substitution u = t^k, the Weibull cumulative hazard has a
  smooth integrand, which is tabulated and inverted.
- Checked against the analytic survival function at 12 points for k ∈ {0.8, 1.0, 1.6}: all within
  Monte Carlo error.
- Delayed entry works like a real prevalent cohort. Diagnosed patients are drawn, and only those
  who are event-free at their entry time are kept; 9–43% are screened out.
- 9 cohorts of 1600 patients: 38–68% events, about 3–4.5 measurements per patient.

**Reference** (`tasks/task-381775/solution/estimate.py`).

- Marginal-conditioned joint ML.
- The longitudinal part is in closed form (2 × 2 algebra).
- The survival term uses adaptive Gauss–Hermite (9 × 9) on each patient's Gaussian posterior.
- The entry probability uses Gauss–Hermite (12 × 12) on the prior.
- The Weibull cumulative hazard uses Gauss–Legendre after s = t·x^(2/k).
- numba for the inner loops; L-BFGS-B from a two-stage start.

**Independent checks** (`dev/task-381775/evidence/check_reference.py`).

- Longitudinal likelihood against scipy's MVN: 4e-14.
- Hazard integral against scipy quad: 1e-7.
- Per-patient likelihood against a brute-force 300 × 300 grid with an independent 64-point hazard
  rule: 2e-5.

**Bugs found and fixed while building.**

1. The hazard substitution v = t^k gave a relative error of 1.7e-3 at k = 1.6, because the
   integrand has an infinite derivative at 0. Changed to s = t·x^(2/k), whose integrand
   `2 t^k x e^{βt x^{2/k}}` is smooth for every k. Error now 1e-7.
2. L-BFGS-B "converged" without moving on hidden 4 and 5. Its first trial step equals the raw
   gradient (about 900), which jumped to where the likelihood is non-finite. Fixed by minimising
   the *mean* per-patient negative log-likelihood (same optimum), plus a retry from a perturbed
   start if the fit does not move. All 9 cohorts are now accurate, at 60–100 s each.
3. `solve.sh` (copied from #381774) looped over `dataset_*`; this task uses `cohort_*`.
4. `run_controls.py` generation turned an escaped `\n` into a literal newline. Fixed and checked
   with `ast.parse`.

**Verifier.** The hardened harness from #381730/#381774 is reused:

- runner user, estimator run in place, no symlinks, private workdirs;
- every runner process killed;
- reward dir locked, planted `reward.json`/`reward.txt` removed before and after pytest.

Contract: exactly `{"alpha", "slope", "treatment"}`, finite JSON numbers. Checks: absolute error
per key, 6 hidden cohorts, 25 checks in total.

**Smoke test, real Docker image** (`run_controls.py`, Harbor emulation): oracle reward 1 (25/25);
nop reward 0, with no `reward.json` left.

**Evidence module** (`variants.py`). The generalised likelihood core in mode "correct" reproduces
the reference negative log-likelihood exactly (difference 0.0). The non-adaptive 20 × 20 prior
quadrature agrees to 1.7e-6 per patient.

## 3. Status / next steps

- [ ] Method comparison on the six hidden cohorts (`hidden_variants.jsonl`), running.
- [ ] Reference calibration, 40 replicates × 6 hidden sets (`calibration_runs.jsonl`), running.
      Then flawed methods and positive variants, 10 replicates each.
- [ ] Set `TOL` in `tests/test_state.py` from calibration.
- [ ] Blind trials (quick + careful) with an internal brief built from the facts checklist
      (`C:\Users\abdul\jm_trials\`, outside the repo), running. Re-run with the author's
      `instruction.md` once written.
- [ ] Author writes `instruction.md` from `instruction-facts-checklist.md`.
- [ ] All controls via `run_controls.py`; Harbor oracle ×5, nop, offline run; README (Difficulty,
      Reference solution, Verification with the evidence inline); `tools/make_upload.py 381775`.
