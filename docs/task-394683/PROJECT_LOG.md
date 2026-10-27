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

### 7b. Deeper root cause found (same day): inaccurate Laplace inversion, not only the optimiser

Checks after the restarted-Nelder-Mead patch: (i) a fully converged three-state Nelder-Mead on hidden_3 kept
"improving" the log-likelihood to 1,800 units beyond the two-state optimum on a two-state dataset, which no correct
likelihood allows; (ii) the inverted density matrices integrated to 1.019 (fast start state) at the two-state
optimum and to 1.03-1.04 at the suspicious three-state point, with large negative oscillations floored away
(A = 18.4, N = 11, M = 8 Euler nodes; the first upload's 12/9 setting has the same defect). The optimiser was moving into
the region where the inversion overshoots most. With A = 22, N = 24, M = 14 every row integrates to one within 1e-5
(`dev/task-394683/proto` session record); (iii) the finite-difference gradient of the likelihood is consistent across
step sizes 1e-7 to 1e-3, and L-BFGS-B with DEFAULT options converges in 288 evaluations / 78 s to the two-state
optimum at the generating parameters (hidden_3 errors -0.2 / -0.2 / -0.4 %; Powell reaches the same point), so the
earlier stall came from the custom options, not from the likelihood.

Reference v3 (`solution/estimate.py`): 39-node inversion; the likelihood returns 1e30 when any density matrix's
integrated mass deviates from one by more than 0.05 (numerical sanity guard); L-BFGS-B (default options, bounded)
from three moment-based two-state starts, then the three-state stage from the best two-state optimum; no time
budget needed. Nelder-Mead and the restart scheme removed.

### 7c. Final reference (v5) and the convergence evidence

Ledger of the rebuilds on the two hardest hidden datasets (hidden_2 and hidden_6 are three-state truths, hidden_3 a
two-state truth with a rarely occupied slow state), log-likelihood of the fit against the log-likelihood at the
generating parameters (lower is better; a fit at or below the truth's value is converged):
- v1 (Nelder-Mead capped, 20-node inversion): platform oracle check FAIL (hidden_3 t90 -2.4 %).
- v2 (restarted Nelder-Mead): hidden_3 three-state stage cut by the budget; the restarts kept finding "improvements"
  of hundreds of units, which turned out to be the inversion's overshoot (section 7b).
- v3 (39-node inversion, L-BFGS-B bounded): line search stalled at the start (18 evaluations).
- v3b (log-velocities, unbounded L-BFGS-B, default stopping): hidden_3 -0.5/-0.2/+0.1 %; hidden_6 single
  three-state start merged two states: -3.0/+3.0/+3.7 % (local optimum, 4,000 units above the truth).
- v4 (three three-state starts, 2 processes, 27 nodes): hidden_6 converged (67168.7 against 67169.2 at the truth;
  -0.04/+0.28/+0.41 %); hidden_2 stopped early (46768 against 46247; t10 +4.0 %).
- v5 (tight stopping tolerances ftol 1e-13 / gtol 1e-7, two direct three-state starts plus the three two-state-derived
  ones, Powell polish of the best candidate of each stage): hidden_2 46242.2 against 46246.8
  (+0.05/-0.11/-0.17 %), hidden_3 44975.2 (-0.22/-0.32/-0.51 %). v5 is the shipped reference; its records on all six
  hidden datasets are in `dev/task-394683/evidence/fits_v5.jsonl` and `solution/evidence/calibration_table.txt`.
Timing: on this 4-core laptop under full load 2,620-3,480 s per dataset, and 5,017 s on hidden_6 (its three-state Powell
polish alone took 2,145 s; two worker processes per run, two runs at once). The platform's oracle check ran the v1
reference 2.5x faster than this laptop, which would put hidden_6 near 2,000 s: too close to the 1800 s cap. The per-run
limit was therefore raised to 3600 s everywhere it is stated (instruction.md limit sentence, `CALL_TIMEOUT_SEC`,
`[verifier] timeout_sec` 6 x 3600 + 1800 = 23400, README Verification); the instruction edit is a one-number factual
change (disclosed). Final v5 relative errors on the six hidden datasets (fits_v5.jsonl): worst |error| 0.0051
(hidden_3 t90); every one of the 18 quantiles is within 0.0051 against the 0.02 tolerance (3.9x margin).

### 8. Task Data Validation AR of v1.0.1 (2026-10-27): input-domain coverage (tests Correctness check 2) FAIL

Finding: "the instruction permits a three-state chain with zero direct transition rates, but every graded three-state
generator has all off-diagonal rates positive (generate_data.py:39-49), and the oracle parameterisation assumes positive
rates via exponentiation; a solver hard-coding complete connectivity can score 1 without handling a conforming sparse
chain." Every other dimension PASS (framing, output contract, execution contract, anti-cheat, threshold rationale).

Root cause: an invariant of all generated datasets (complete connectivity, smallest off-diagonal rate 0.05) that the
instruction never stated, exactly the #393490 rule (CLAUDE.md, 2026-10-25). Fix chosen: state it as a fact rather than
add a sparse-chain dataset (a new dataset would need the reference re-run, 50-85 min per dataset here, plus the comparator
and the controls). Edits:
- instruction.md: one clause added to the chain sentence: "every direct transition rate between two distinct states being
  at least 0.04 per time unit" (generated range [0.05, 0.80], margin 1.25x; the floor reveals nothing about the form and
  the reference's log-rate parametrisation handles any positive rate). **Disclosed AI-assisted factual edit.**
- README Identifiability paragraph: the floor and the generated minimum; `solution/evidence/facts.txt` has the new row
  (`dev/task-394683/evidence/make_facts.py`).
Other invariants re-checked against the generator: velocities distinct and ordered (irrelevant, states unrecorded and
unlabeled), K in {2, 3} (a one-state chain is nested in the stated class and in the reference's three-state fit), levels
fixed and stated, L1 < L2 < L3 and 5 L3 <= Lq stated, particle counts stated.
