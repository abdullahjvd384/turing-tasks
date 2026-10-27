# Task 394683 — intermittent-transport-arrival-time-extrapolation (applied mathematics)

Built 2026-10-27 by Claude Code (Fable 5.1) from the author's brief ("toughest applied-mathematics task, ID 394683,
synthesise three or four public applied-mathematics tasks, no model trials"). Everything here is AI-drafted; the author
must review instruction.md and README.md and disclose the AI assistance on the submission form.

## 1. Sources studied (public TB-Science repo, `tasks/mathematical-sciences/applied-mathematics/`, 8 tasks)

| Source | Mechanism taken (principle only, no objective or gate reused) |
|---|---|
| traffic-flux-inversion | the graded object is the identification *procedure*, re-run on sealed systems of a disclosed family; the hidden structure (a controller) is stated at the existence level with parameter ranges |
| koopman-mfg-id | prediction of held-out behaviour from identified dynamics; a latent component shared by observables that must be separated before anything is predicted |
| rbc-temperature-inference | the equations, not the data, determine the unobserved quantity; the data fix only part of the state and a naive fit "converges in velocity and drifts in temperature, and nothing in the loss shows it" |
| ode-law-discovery | a compact law fitted to trajectories can match in-sample and fail on held-out rollouts; correlated surrogates of the true law |

The repo's own lessons (docs/HARDENING_PRINCIPLES.md): hidden structure whose correct treatment needs state
augmentation; a scored functional that crosses regimes under extrapolation so that every model calibrated on the
observed regime is wrong by construction; never a crux the agent's own simulation of the stated model can expose.

## 2. Design

Particles move along a channel with a velocity that switches among unrecorded internal states (CTMC, at most three
states) plus Brownian motion (Markov-modulated Brownian motion). Three detectors at $ L_1 < L_2 < L_3 $ record each
particle's first arrival time. Target: the 0.1/0.5/0.9 quantiles of the first arrival time at $ L_q $, 7-20 times
farther. Over the detectors the transit time is comparable to the dwell times (frozen-velocity, "quenched" spread:
multimodal / strongly skewed arrival histograms, variance growing like $ L^2 $); at $ L_q $ the transit is many dwell
times long (averaged, "annealed" regime: Gaussian-like spread, variance growing like $ L $ with an effective
dispersion $ D_{eff} = D + \sum $ velocity-autocovariance integral). The crux is to identify the switching law
(rates, velocities, D) from the joint law of the three arrival times (strong Markov property at the passages: the
joint density is a product of state-resolved first-passage density matrices) and to carry the far-field prediction
through the regime crossover. Natural treatments fail by construction: an advection-dispersion fit (inverse Gaussian)
extrapolates the quenched spread as if Fickian; a static mixture of velocity classes extrapolates it ballistically;
a scale-dependent dispersion power law overshoots; the empirical far-detector quantiles scaled by distance ignore the
averaging. Exact truth from the generating parameters: the Laplace transform of the first-passage law
$ \Psi_L(s) = W e^{-\Theta L} W^{-1} $ (quadratic eigenproblem $ (D \theta^2 I + \theta V + Q - sI) w = 0 $, roots
with $ \mathrm{Re}\,\theta > 0 $), inverted by the Euler algorithm (Abate-Whitt), quantiles by bisection; validated
against Monte Carlo (dev prototype: all three quantiles at L = 1, 4, 40 within the MC sampling error).

Rejected candidates (reasons): a colored-noise escape-rate task (a stated OU forcing is an exact augmented HMM that
Opus solved in a sibling task; a non-OU forcing makes the reference intractable in 1800 s); Taylor-Aris shear
dispersion with hidden profile (textbook mechanism, a parametrised 2D profile absorbs it); pulled/pushed front speed
(1D simulation of the fitted PDE answers it).

## 3. Build record (2026-10-27)

- Generator `tests/generate_data.py`: 3 development + 6 hidden datasets (16,000-25,000 particles each), seeds fixed,
  Euler-Maruyama dt = 2e-4 with exact dwell times and bridge crossing correction; truth exact (Laplace domain).
- Reference `solution/estimate.py`: joint maximum likelihood (Nelder-Mead; L-BFGS-B with finite differences stalled
  at the start on the interpolated likelihood), two-state fit then three-state fit from it, quantiles by bisection.
- Verifier: port of task 393492's `tests/test_state.py` (every isolation/sandbox/allowlist/reward rule of
  CLAUDE.md), new `_contract` (three positive, finite, increasing JSON numbers checked on the exact decimal literal),
  relative tolerance `TOL_REL`.
- Controls: `solution/evidence/` (controls.py, run_controls.py, science_controls.py, comparator.py, run_method.py,
  make_answers.py, isolation_check.py), science controls computed outside the verifier and replayed
  (docs/EVIDENCE_BUDGET.md rule 2). Comparator: lattice CTMC (Scharfetter-Gummel rates, eigendecomposition) likelihood +
  Monte Carlo prediction (structurally different numerics and estimator).
- Instruction: AI-drafted (author to review and disclose). Framing/binary sentence: variant 12 (passed every
  dimension on #393545).
- Not run (author's standing decision): blind / model trials. Not run (time): local Harbor runs, fresh-seed replicates,
  profile scans.

## 4. Results and status

See README.md (Verification, controls table) and `solution/evidence/control_results.json`. Status at hand-over:
see the final report of the build session (NEEDS REVISION until the live verifier records are complete).

## 5. Final records (2026-10-27, same session, after the runs finished)

- Live reference in the verifier image: reward 1, 0 of 27 checks failed, 7663 s for the six runs on a saturated 4-core
  laptop (about 1280 s per run; the platform's dedicated 2 CPUs should be about three times faster). Errors per quantile
  in `solution/evidence/calibration_table.txt` (largest 0.0160, hidden_6 t10).
- Comparator (lattice chain + Monte Carlo) on the six hidden datasets: largest error 0.0107; graded by replay: reward 1.
- Tolerance: TOL_REL = 0.02 by the rule 1.25 x max(0.0160, 0.0107) = 0.0199 -> 0.020 (0.005 grid). The live reference
  run was graded with the provisional 0.03 before calibration (its errors all lie below 0.02); every replayed control
  was graded with 0.02 (image rebuilt). README states both.
- Replay/exploit/isolation controls: 25 of 25 as expected (`solution/evidence/control_results.json`).
- Regeneration inside the image byte for byte (hidden, truth, development): identical (`image_checks.txt`).
- `python tools/make_upload.py --check 394683`: OK; zip built with `python tools/make_upload.py 394683`.
- Fix during the session: the comparator's eigendecomposition of the non-normal lattice generator gave nonsensical
  likelihoods; replaced by matrix-exponential time stepping (checked against the exact law).
- Still to do by the author: review and disclose the AI-drafted instruction.md and README.md; after uploading run
  `python tools/make_upload.py --mark-uploaded 394683`. Known weakness: hidden_3 is the most averaged dataset (ade_fit
  misses it on t10 by +4.4 % and t50 by +2.7 % against 0.02). Not run: trials (author's decision).

## 6. Task Data Validation AR (2026-10-27, score 4.7, FAIL on "Author-chosen items stated", check 2)

Finding: "The instruction specifies the marginal CTMC and Brownian motion but does not say whether the Brownian driver
is independent of the hidden state process ... dependence can change first-passage laws and the far-field quantiles.
The oracle ... uses the uncoupled generator D u'' + V u' + Q u ... 'is superimposed' does not explicitly resolve that
dependence." Every other dimension passed (Writing quality, Output contract, Execution contract, Scientific validity,
Security, Similarity, Genuine solution, Anti-Cheat, Correctness/Coverage/Determinism, Clean and Complete, Evaluation
framing).

Root cause: the model was stated driver by driver (chain, Brownian motion) and the joint law was left to the word
"superimposed"; the reviewer's hard gate traces every assumption the oracle and the expected-value code use, and the
uncoupled generator is such an assumption.

Fix (AI-assisted edit of the author's instruction, to be disclosed): after the displayed equation, "where $ W $ is a
standard Brownian motion independent of the state process $ S $." (the equation's final period became a comma). The
other joint-law facts were already stated: particles do not interact; the chain is started from its stationary law;
the detectors neither stop nor perturb the particles. Zip rebuilt after `make_upload.py --check 394683` passed; the
reviewed copy was registered first with `--mark-uploaded` so that `--check` audits it. The author must re-upload the
new zip (rework) and run `--mark-uploaded 394683` again.

General lesson (added to CLAUDE.md and docs/REVIEW_CHECKS.md A3.2): when a stated model has several random drivers
(a hidden chain, a noise, a measurement error, an initial state), state their joint law explicitly, that is, every
independence the generator and the oracle assume.

## 7. Platform oracle check FAILED (run #158277, 2026-10-27): hidden_3 t90 -2.4 % in all three trials

Finding: every trial 26 passed / 1 failed, always `test_quantile[t90-hidden_3]`: t90 = 75.381 against 77.222
(relative error -0.0238 > 0.02). Identical numbers in the three trials (deterministic), but different from the local
live run of the same code in the same image (hidden_3 errors -0.011 / -0.011 / -0.010). Platform runs were fast
(342-358 s per development dataset; 2100 s for the whole verifier).

Root cause: the reference's Nelder-Mead stages were capped (900 + 500 evaluations) and stopped before convergence; a
different machine (different LAPACK kernels) follows a different simplex path and stops at a different point, and on
hidden_3 (slow state rarely occupied, dwell 10 / 2.5) the likelihood is flat enough along one direction for the
stopping point to move the far-field t90 by 1-2 %. The crux of the failure is therefore non-convergence, not the
data: a converged optimum is machine-independent. The evidence-budget decision to skip per-file profile scans let
this through; the cheap replacement (a multi-start/convergence check per hidden file) is now part of the record.

Fix (solution/estimate.py, `converge`): each stage is restarted Nelder-Mead from its own best point until a restart
improves the log-likelihood by less than 0.02 (or the 1100 s budget is used), deterministic; grid 180 points.
Verification: the patched reference on hidden_3 (record `dev/task-394683/evidence/fits_v2.jsonl`), then the live
oracle re-run on all six hidden datasets in the verifier image (`logs/stream_a2.log`, `control_results_a.json`),
calibration table and README regenerated, zip rebuilt. Docker/WSL note: the first diagnostic (four fits at once)
starved the WSL VM (CreateVm/ERROR_TIMEOUT); rule added to CLAUDE.md (at most two heavy local processes, pre-check).
