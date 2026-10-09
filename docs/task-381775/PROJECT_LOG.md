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

## 3. Method comparison on the six hidden cohorts (2026-10-09)

Source: `dev/task-381775/evidence/hidden_variants.jsonl`. The largest |error| over the six hidden
cohorts:

| Method | slope | alpha | treatment |
|---|---|---|---|
| reference | 0.022 | 0.056 | 0.060 |
| joint_prior_gh (positive variant) | 0.036 | 0.098 | 0.060 |
| joint_pwc (positive variant) | 0.030 | 0.045 | 0.060 |
| locf | 0.49 | 0.73 | 0.18 |
| two_stage | 0.49 | 0.46 | 0.11 |
| joint_origin (entry ignored) | 0.12 | 0.18 | 0.08 |
| joint_condb (textbook entry fix) | 0.16 (h2, h4, h5, h6 above 0.06) | 0.13 | 0.06 |

The treatment effect discriminates poorly: the correct methods miss it by up to 0.06, and the
flawed ones are often no worse. Decide after calibration whether to drop it from the output.

## 4. Project rules updated (2026-10-09; CLAUDE.md + `docs/REVIEW_CHECKS.md`)

**pass5 now requires BOTH models to fail** (`gpt-6-sol` max and `claude-opus-5-5` low), so the
quick *and* the careful blind trial must fail.

Applied to this task:

- `tests/test.sh`: reward 1 only for pytest exit 0 and 0 only for exit 1; any other exit is a
  verifier fault (no reward written, non-zero exit). Copied from the #381730 working copy.
- Both Dockerfiles pinned to `python:3.11-slim@sha256:9534e5a8…604534`, the digest #381730 uses on
  this machine. Confirmed 2026-10-09: `docker pull python:3.11-slim@sha256:9534e5a8…` resolves to
  the official image (linux/amd64, created 2026-09-01). The local image store had been reset when
  Docker Desktop restarted.
- `task.toml [verifier.environment]`: explicit `cpus = 2`, `memory_mb = 4096`,
  `storage_mb = 10240`, `build_timeout_sec = 900`.
- New control `string_numbers`: correct values written as strings, expected reward 0. The
  verifier already checks JSON types before use.
- The facts checklist now requires: the tolerances, CPUs/memory, the per-run reset, the hidden
  size range (1600 patients, 4900–6900 measurements), quantified visits (1 y ± 0.1, missed with
  probability 0.15), entry in 0–5 y, follow-up at most 7 y after entry, absolute paths, and
  `$ ... $` math.
- Still to do: ship the README evidence in `solution/evidence/`.

## 5. Blind trials v1: BOTH PASSED, so the v1 design is too easy (2026-10-09)

Protocol:

- Isolated sandboxes outside the repo (`C:/Users/abdul/jm_trials/`), each holding the dev data
  and an internal brief built only from the facts checklist (the author's `instruction.md` was not
  yet written).
- Claude Opus subagents, given the #381730 framings ("limited effort" and "take the time you
  need").
- Programs saved unmodified in `dev/task-381775/evidence/blind_trials/{quick_v1,careful_v1}/`.

**Quick trial (limited effort, 86 min).**

- Built the correct method: full joint ML with the random effects integrated out (adaptive
  Gauss–Hermite) and delayed entry by division with the *marginal* `∫S(e|u)p(u)du`.
- Hidden-cohort errors were graded locally (Docker Desktop down): alpha ≤ 0.080, slope ≤ 0.025,
  treatment ≤ 0.060. These are essentially identical to the reference. **It would pass.**

**Careful trial (88 min).**

- Built the same method and explained the entry trap unprompted.
- Validated it on 52 simulations. Replicate SDs: alpha 0.03–0.05, slope 0.02–0.04, treatment
  0.09–0.11. **It would pass.**

**Conclusion.** A fully stated parametric joint model is solved by strong models even at low
effort: the delayed-entry joint-model literature is known (Crowther et al. 2016), and every
stated piece can be self-simulated. Under the new both-must-fail rule, v1 cannot be submitted.
The reference calibration was stopped at 172 rows; it is obsolete if the design changes.

**Hardening under test** (`.calib_tmp/jm775/mix_proto.py`). The random effects are drawn from a
skewed two-group mixture (fast progressors). The instruction would say the distribution is
unspecified (mean zero). Both trial agents and the reference assume a Gaussian; with about 3.5
measurements per patient the robustness argument for joint models (Rizopoulos et al. 2008) is
weak, and the marginal entry correction depends entirely on that distribution. The candidate
expert fix is a two-component mixture.

**Result: it does not bite.** One completed replicate, with the fast group at 34% (slope shift
0.8, intercept shift 0.3):

| Fit | alpha error | slope error | treatment error |
|---|---|---|---|
| Gaussian random effects (reference / trials) | −0.030 | −0.001 | −0.113 |
| Two-component mixture | −0.039 | +0.009 | −0.104 |

The Gaussian joint MLE stays unbiased under this misspecification. The mixture fit is no better
and took 40 minutes against 1. The other two runs were stopped by the prototype's time limit.
Hardening by random-effect misspecification is rejected.

## 6. Status / next steps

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

## 7. Concept v2: hidden-structure count forecasting — QUICK blind agent passed → DROPPED (2026-10-09)

Chosen by the author from the idea research (`idea-research/SYNTHESIS.md`, rank 1). Prototype and trial
files: `dev/task-381775/evidence/concept_v2_forecasting/` (generator `proto.py`, `make_trial.py`,
`grade_trial.py`, the quick agent's program).

- Generator: 40 units, weekly NB counts, mean = exposure × unit level × shared season × exp(common AR(1)
  shock); per-unit 2-state Markov regime changing only the NB dispersion (k 50 vs 6, p_cc 0.98, p_tt 0.94,
  tau 0.06). Grading: one-step-ahead log score on 104 sealed weeks of 3 hidden panels, relative to the
  Bayes ceiling (Rao-Blackwellised particle filter of the true model); pass ≥ −0.03 nats/count on all.
- The natural per-unit NB model scored −0.060 to −0.108 on the hidden panels (would fail).
- **Quick blind agent (limited effort, 26 min): gaps −0.0031 / −0.0015 / −0.0023 → passes by 10×.** It
  found both hidden structures from residual diagnostics (kurtosis ≈ 5 with bursts clustered in time and
  unit; lag correlation of the common factor) and fitted a common AR(1) factor (33-point grid filter) plus a
  per-unit 2-state dispersion regime by ML (k ≈ 55 / 6.3, p11 ≈ 0.945 — essentially the generator).
- The careful trial and the estimated-parameter fairness check were stopped (moot after the quick pass).
- **Lesson:** a hidden structure strong enough to fail the natural model by a clear margin is also strong
  enough to show up in standard residual diagnostics, which strong agents run even at "limited effort".
  Caveat on the proxy: subagents are Opus-class at this session's effort level even with a "limited effort"
  framing, so they are likely stronger than the platform's `claude-opus-5-5 [low]`.

## 8. Concept v2b: forecasting with a stated MENU of structures (381774 recipe) — careful agent passed → DROPPED (2026-10-09)

Files: `dev/task-381775/evidence/concept_v2b_menu/` (generator + exact ceiling filter `model.py`, `make_trial.py`,
reference `oracle2.py`, grader, both trial programs). Menu stated in the brief: (1) variance spells, (2) common
persistent shocks, (3) hidden groups with shared shocks, (4) abrupt lasting level changes; six hidden panels
each with a different combination; pass ≥ −0.01 nats/count vs the Bayes ceiling on all six.

- Ceiling filter verified exact (no-feature case vs closed-form NB: 1.7e-13); linear-time level kernel
  identical to the quadratic one (2.7e-15).
- Natural per-unit NB: −0.022 to −0.074 (fails all).
- Reference with every structure estimated (spectral clustering of de-trended residuals for groups — 100% /
  97.5% membership recovery; Kalman factor model for shocks; pooled HMM for regimes; binary segmentation for
  levels; exact RBPF forecast): −0.0026 / −0.0034 / −0.0073 / −0.0038 / −0.0026 / −0.0059 → passes all.
- **Quick blind agent: FAILED** (panel 3 groups −0.0176; panels 4 and 5 at −0.0099 / −0.0100).
- **Careful blind agent (interim program, ~3 h): passed all six with margin (−0.0014 to −0.0036)**, better than
  the reference; stopped afterwards to save quota.
- Conclusion: a careful strong agent builds a general model covering every stated structure and filters it
  well; tightening the bar to fail it would need a tolerance below what an estimated-parameter reference can
  guarantee (the "only your code passes" red flag). Dropped per the author's rule.

## 9. Concept v3: anomalous-exponent inference from single-particle tracking (381774 mechanism) — in trial (2026-10-09)

Author's instruction: "Use #381774 as the model … make it harder so that even the careful agent fails." The
381774 mechanism (not its topic) is reproduced: a precision-limited parameter (alpha = 2H of the fBm driving
each molecule), two opposing built-in biases (camera motion blur ≈ integration; localisation noise ≈
measurement error), unknown-form artefacts that bias careful-but-natural methods (stage drift, harmonic
confinement, photobleaching-driven noise growth, blinking), one artefact per hidden set, tight tolerance.
Prototype: `.calib_tmp/spt775/` (gen.py, est.py, est2.py, probe*.py, make_trial.py, grade_trial.py).

- Reference (est2.py): common-mode stage-drift removal (cross-particle mean displacement per frame), MSD
  pooled by lag (1–20) and by time-since-appearance bin, exact camera-blurred confined-fBm MSD computed
  spectrally (λ = 0 matches the closed form to ≤ 6.5e-5 after extending the frequency grid), per-bin noise,
  weighted LS on log scale; ~10 s per dataset.
- Replicated table (6 reps × 3 alphas × 5 settings, N = 300): careful exact-model fit fails confinement
  (−0.15 to −0.32) and drift (+0.15), unstable under bleaching at high alpha; the tempting per-trajectory
  drift removal biases clean/blink sets by −0.07 to −0.14 at alpha ≥ 1 (persistent motion looks like drift);
  reference biases ≲ 0.03.
- N = 600 trajectories: reference sd 0.011–0.023, worst 0.054 on the hardest cells → provisional TOL 0.07.
- Trial package: 3 dev movies (none / drift / confine), 6 hidden (confine α1.3, drift α0.5, bleach α0.9,
  blink α1.4, none α0.4, confine α0.8); reference on the hidden files: |err| ≤ 0.030.
- Blind trials (quick + careful) launched in `C:/Users/abdul/spt_trials/` (outside the repo).
- **Result: the QUICK blind agent passed all six hidden sets** (errors −0.017 / +0.009 / −0.036 / +0.017 /
  −0.005 / +0.012 vs TOL 0.07, comparable to the reference). In ~17 min it built: noise-cancelling products of
  non-overlapping displacements (exact under time-varying localisation error), common-mode drift removal,
  the exact blurred confined-fBm structure function (spectral), model selection between λ = 0 and λ > 0.
  Careful trial stopped (moot). Concept v3 dropped. Evidence: `dev/task-381775/evidence/concept_v3_spt/`.

## 10. Task folder removed; new research round modelled on #381774 (2026-10-09)

At the author's request `tasks/task-381775/` was deleted (its content remains in git history, commit cca3d6a;
evidence and logs kept in `dev/task-381775/` and `docs/task-381775/`). Concept v3's careful trial had been
stopped after the quick pass; note that in #381774 the careful proxy did *worse* than the quick one, so a quick
pass alone is not proof that a careful run passes. New research brief: `idea-research/RESEARCH_BRIEF_v2.md`
(target: proxies' worst error ≈ 0.8–1.3 × TOL, reference ≤ 0.8 × TOL — the #381774 profile).
- **Reverted the same day at the author's request:** `tasks/task-381775/` restored from git (cca3d6a) and the
  four compliance edits re-applied (Dockerfile digest pins, explicit `[verifier.environment]` resources,
  exit-code-safe `tests/test.sh`). The folder still holds the v1 joint-model design (too easy); the research
  round in `idea-research/RESEARCH_BRIEF_v2.md` continues.
