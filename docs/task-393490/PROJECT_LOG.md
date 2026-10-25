# Task #393490 — PROJECT_LOG

The platform id #393490 held earlier tasks that the author deleted (last deletion commit 68cee04, 2026-10-25). The id
is reused; nothing of those tasks (design, generator, estimator, instruction) is reused. Review rules learned from
their ARs stay in CLAUDE.md and `tools/make_upload.py`.

## 1. Brief (2026-10-25)

Author's brief: study the approved public task
`tasks/mathematical-sciences/applied-mathematics/traffic-flux-inversion` (harbor-framework/terminal-bench-science) as
inspiration only, then build a materially harder, original, PhD-level task in mathematical-sciences (statistics,
applied-mathematics or operations-research): a program graded on 4-6 held-out datasets, ground truth independent of
the oracle (analytic or independently certified), deterministic verification, every tolerance stated and justified by
an arithmetically exact calibration rule, an Identifiability paragraph, the evidence budget of
`docs/EVIDENCE_BUDGET.md` (README of about 40-90 lines; science controls computed once and graded in the verifier
image by replay; live runs only for the reference and the cheap probes; no local Harbor runs), the strongest
practical generic method as a control, the exact phrase "Not run: trials", no model or blind trials, never the
rejected tasks #382828, #382838, #392871. Fresh-seed replicates and profile scans are skipped unless the data show
weak identification; any triggered investigation is recorded here.

### What the reference task does and why it is solvable

`traffic-flux-inversion` (README and instruction read 2026-10-25): sparse detector snapshots of a scalar conservation
law $ \rho_t + f(\rho)_x = 0 $ computed by a fully disclosed finite-volume update; the upstream boundary is driven by
a hidden two-mode relay controller (thresholds, debounce counters, leak, clip, meter fraction from stated ranges). The
procedure must return the flux family (one of four named families) and speed, and predict trajectories on held-out
command histories, grids and horizons; gates are reproduction errors of deterministic trajectories.

Crux and the familiar methods that defeat it: the data are noise-free and the update is disclosed exactly, so the
procedure can re-simulate. The flux family and speed are pinned on observations outside the domain of dependence of
the boundary (characteristics), then the controller's mode timeline is recovered by exhaustive re-simulation over
switch steps and a grid search over the disclosed parameter box. Everything is deterministic and checkable against
the data by exact replay, so a careful agent can verify its own answer: newer frontier models that write the
re-simulation loop pass.

Principle taken (principle only): **identify the constitutive laws of a transport PDE from sparse, indirect
observations and predict the system under operating conditions never observed.** The hardening goes where exact
replay cannot reach: stochastic data (no replay check), an observation operator that is a path functional
(exposure averaging) on top of noise, constitutive functions of unspecified form, and an extrapolated target that a
wrong model reproduces the observed data well enough to hide.

## 2. Design (2026-10-25)

Single-molecule force spectroscopy, posed as an applied-mathematics inverse problem for a one-dimensional diffusion:
the extension $ q(t) $ on $ [0, 12] $ nm (reflecting ends) obeys the Smoluchowski (Ito) SDE
$ dq = [D(q)(F/k_BT - G'(q)) + D'(q)]dt + \sqrt{2D(q)}\,dW $ under a constant force $ F $; $ G $ (free-energy profile,
kT) and $ D $ (diffusivity, nm^2/ms) are unknown functions of unspecified form with stated smoothness bounds. Each
dataset has traces at three constant forces; every frame (1 ms) reports the **exposure average** of $ q $ over the
frame plus Gaussian localization noise. The program must return $ \log_{10} $ of the mean first-passage time from
`q_start` to `q_end` at **two forces outside the observed range** (one below, one above).

Truth: closed-form MFPT double integral of the generating $ G $ and $ D $ (fine quadrature); nothing is fitted.

Why the natural routes fail (each measured, section 3):
- **Phenomenological extrapolation** (Bell's law: log-rate linear in force; Dudko-Hummer-Szabo $ \nu = 2/3 $): the
  landscapes have an intermediate state, so the rate-limiting barrier switches with force and the log-rate bends.
- **Landscape with constant diffusivity** (histogram inversion or an HMM with one $ D $): $ D $ differs between the two
  barriers; a constant $ D $ calibrated on the observed rates mispredicts whichever barrier dominates at a query force.
- **Markov-state / rate-matrix model on the observed positions** (Hummer 2005 applied to binned data, the strongest
  generic method we could write): treats blurred, noisy frames as states.
- **HMM with instantaneous emission** (the textbook noisy-diffusion HMM): ignores the exposure average.

Reference: CTMC discretisation of the Smoluchowski operator (detailed balance), exact Feynman-Kac kernel of the
exposure average, $ [\exp(\Delta Q + iuX)]_{ij} $, Fourier-inverted on an FFT grid with the Gaussian noise
characteristic function; forward-backward over the frames; exact gradient (Fisher identity + Daleckii-Krein adjoint
through the eigendecompositions of the complex-symmetric tilted generators); L-BFGS; MFPT by the integral formula.

## 3. Prototype measurements (dev/task-393490/proto/)

- Simulator check (Euler-Maruyama with reflection, 200 sub-steps per frame): simulated MFPT vs the formula, case A
  +0.0007 and +0.0063 (MC SE 0.006); case C (cusp-like barriers) +0.014 (dt 0.005 ms) and +0.008 (dt 0.0025 ms), an
  O(dt) bias. Final data use 1000 sub-steps per frame (dt 0.001 ms).
- Gradient checks (central differences): reference (all three modes: exposure, instantaneous, endpoint average) and
  comparator, worst relative error <= 6e-3 on small components, <= 5e-5 otherwise.
- Case A (symmetric quartic double well, D 0.25 -> 1.0 sigmoid, s = 0.5, queries +-2 pN): reference errors -0.012 /
  -0.003; no-exposure HMM +0.051 / +0.005; Bell -0.045 / -0.117; histogram + constant D +0.039 / -0.080. Too easy for
  the shortcuts: dropped.
- Case C (three wells, rate-limiting barrier switching, D 0.25 -> 1.0): Bell -0.110 / -0.381; histogram + constant D
  +0.047 / -0.241; Markov-state model -0.140 / -0.307 (bins 0.25) and -0.134 / -0.312 (0.5); no-exposure HMM
  +0.028 / -0.034; endpoint-average HMM -0.004 / +0.030; exact model +0.010 / +0.017 (continuum answer; the
  prototype data had the +0.014 simulator bias of 200 sub-steps).
- Regime: with within-well relaxation comparable to the frame (C), the exposure crux is weak (0.03) because a
  no-exposure HMM shrinks its free noise level (0.35 for a true 0.50) to absorb the averaged-out variance. Two
  changes made it bite: (1) the localization noise is supplied (`noise_sd_nm`, as an instrument calibration),
  (2) faster dynamics (D up to 3 nm^2/ms, relaxation and barrier transits shorter than a frame).
  Case E (D 0.4 -> 2.4, s = 0.40 given): no-exposure HMM +0.12 / +0.12 (it misses at the RECORDED forces too,
  +0.10); endpoint-average -0.020 / +0.047; Bell -0.252 / -0.200; histogram + constant D +0.282 / -0.198;
  Markov-state model +0.018 / -0.070. Case E2 (D 0.6 -> 3.0, s = 0.35 given): no-exposure +0.218 / +0.152;
  endpoint-average +0.073 / +0.052; Bell -0.141 / -0.206; DHS +0.232 / +4.1; histogram + constant D +0.315 / -0.137;
  Markov-state model +0.162 / +0.039 (0.25) and +0.185 / +0.104 (0.5). Final family: the E2 regime.
- Discretisation (found on E2: exact fit +0.057 / +0.037 and +0.045 at the recorded forces, uniform): the chain on
  48 cells with the symmetric-split rates crosses barriers faster than the diffusion with the same G and D
  (log10 offsets -0.016 to -0.026 at the true landscape; Scharfetter-Gummel -0.010 to -0.017; 96 cells -0.004 to
  -0.007; `proto/discr.py`). The fit compensates in D, so the continuum formula on the fitted G, D reads high.
  The reference now reports the fitted CHAIN's own first-passage time (same fits re-evaluated, `proto/ctmc_answer.py`):
  C -0.002 / -0.001, E -0.026 / +0.011, E2 +0.044 / +0.015 (E2's +0.02-0.03 at its recorded forces is the statistical
  error of ~220 crossings per force). Frames per trace raised from 15,000 to 20,000 for precision.
- Speed: exact fit on 24 cells (warm start) then 48 cells reaches the same optimum (same likelihood to 0.01) as the
  endpoint-average warm start in 353 s instead of 762 s (E, two fits sharing four cores). The 24-cell fit alone is
  biased by +0.04 to +0.10 (discretisation), so the refinement is essential.

## 4. Similarity check (official repository, 71 approved tasks, index of 2026-10-24 in `dev/shared/repo_audit/`)

Keyword search of all 71 READMEs for Langevin, Fokker-Planck, first passage, Kramers, force spectroscopy,
diffusivity, Smoluchowski, motion blur / exposure, hidden Markov: no task infers a diffusion's drift or diffusivity,
or predicts first-passage times. Closest tasks and why this one is materially distinct:

- `traffic-flux-inversion` (applied-mathematics, the inspiration): deterministic hyperbolic conservation law with a
  disclosed finite-volume update, a hidden relay controller with debounce counters, noise-free sparse snapshots;
  outputs a flux family, a speed and predicted trajectories; gates on trajectory reproduction. Here: a stochastic
  parabolic (Fokker-Planck) problem, no controller, noisy exposure-averaged frames, unknown constitutive FUNCTIONS of
  unspecified form, output two scalars (log mean first-passage times at unobserved forces) graded by absolute error.
  Different research question, data, observation operator, scored quantity, pass rule, generator, oracle.
- `koopman-mfg-id` (applied-mathematics): a Fokker-Planck equation appears inside a mean field game; the task
  identifies drift fields, a sensor field and incentives and predicts equilibria. No first-passage quantity, no
  exposure averaging, no extrapolation in a tilt parameter, no single-particle trajectories.
- `ode-law-discovery` (applied-mathematics): symbolic recovery of a deterministic ODE law from noisy trajectories;
  scored on the law and rollouts. Ours is stochastic, nonparametric in two functions, scored on a functional.
- `rbc-temperature-inference` (applied-mathematics): infer a PDE field from velocity data with a gauge
  indeterminacy; deterministic fluid dynamics, no stochastic process.
- `stacking-disorder-diffraction` (materials-science): a Markov chain over stacking layers inside a diffraction
  forward model; not a diffusion, not first-passage, not time series.
- Statistics and operations-research tasks (`highdim-mediation-debiasing`, `small-area-equivalence`,
  `symbolic-regression`, `noisy-blackbox-optimization`, `certified-sparse-regression`, ...): no stochastic-process
  inverse problem.

Within this repository, the deleted #393534 smFRET task (photon-by-photon kinetics) was single-molecule but a
discrete-state Markov model scored on rates; nothing of it is reused. The verifier scaffold (isolation, network filter,
package allowlist, contract, reward handling) is copied from #393545 (current scaffold, passes every make_upload rule).

## 5. First calibration round (2026-10-25 03:35-06:45; 20,000 frames per trace, generated in the verifier image)

- Image checks (`solution/evidence/image_checks.txt`): every hidden file, the truth and the development data
  regenerate byte for byte inside the verifier image; the exit-path isolation audit passes on all five paths.
- Reference errors on hidden_1..6 (log10_mfpt_1 / _2): +0.031/-0.001, +0.031/+0.016, -0.005/-0.007, -0.005/-0.008,
  +0.035/+0.014, -0.007/-0.007; dev sets -0.009/-0.013, -0.016/-0.015, -0.031/-0.012. 290-610 s per fit (three or
  four fits sharing four cores). Comparator on 4 of 6 so far: worst 0.023.
- Shortcuts (worst |error| over the six): Bell 0.336, DHS 4.3, histogram + constant D 0.318, Markov-state model 0.172
  (0.25 nm) / 0.187 (0.5 nm), no-exposure HMM 0.208 (fails all six, 0.06-0.21).
- **Problem found: two near-correct shortcuts are too close to the bound.** The endpoint-average HMM (exposure
  approximated by the mean of the frame's endpoints) has worst error 0.050 (hidden_1): a hairline PASS at a 0.05
  bound. The exact-kernel HMM with one constant D has worst 0.067 (hidden_3) and 0.03-0.05 elsewhere: the flexible G
  absorbs most of the diffusivity contrast that the population screen (constant D with the TRUE G: 0.11-0.33) showed.
  Per CLAUDE.md (no hairline passes or misses through a claimed crux), the data are strengthened, not the tolerance.
- Decision (fastest proper fix): keep hidden_1, 3, 5, 6 (their fits stay valid) and replace hidden_2 and hidden_4,
  and dev dataset_2, with a stronger regime: 2 ms frames (the instruction already defines the frame interval through
  `frame_interval_ms`), a tenfold diffusivity contrast (0.3 <-> 3.0 nm^2/ms across the intermediate), noise 0.35-0.40.
  Prototypes `cand_A` (D rising) and `cand_B` (D falling) are being fitted (reference, endpoint average, constant D,
  no exposure) before the swap.
- Result of the swap test (07:12): it did NOT strengthen the two variants. cand_A / cand_B: endpoint average
  -0.010/+0.044 and -0.026/-0.041; constant D -0.022/+0.023 and -0.021/-0.051; reference +0.011/+0.016 and
  -0.003/-0.007; no-exposure +0.212/+0.114 and +0.068/+0.131. So both effects are second-order for this target (as the
  discount factor was on #393545): a flexible G absorbs most of a tenfold D contrast, and the endpoint mean captures
  most of the exposure effect. The swap was dropped (hidden_2, hidden_4, dataset_2 unchanged; generator edit for a
  2 ms frame reverted), and the README claims neither variant as a crux.

## 6. Final calibration (2026-10-25 07:13)

- Comparator (six hidden sets, 2160-3215 s each): errors +0.022/+0.008, +0.023/+0.021, -0.014/-0.018,
  +0.004/-0.016, +0.023/+0.023, -0.020/-0.004. Reference and comparator agree within 0.014 on every quantity; on
  hidden_1, 2 and 5 both err in the same direction on log10_mfpt_1 (+0.02 to +0.035): a property of those finite
  realisations, well inside the bound; not weak identification (the two model classes agree).
- Tolerance rule (one rule, both constants; `solution/evidence/calibration_table.txt`): smallest multiple of 0.01 >=
  1.2 x the largest |error| of the two correct methods. log10_mfpt_1: 1.2 x 0.03451 (reference, hidden_5) = 0.04141
  -> 0.05; log10_mfpt_2: 1.2 x 0.02251 (comparator, hidden_5) = 0.02702 -> 0.03.
- Checks failed at these bounds (of 12 accuracy checks): Bell 12, DHS 11, histogram + constant D 12, Markov-state
  model 9 (0.25 nm) and 10 (0.5 nm), no-exposure HMM 12 (1.6x-4.6x the bound), endpoint average 2 (hidden_3, hidden_4
  on log10_mfpt_2, at most 1.5x), constant D 2 (hidden_3 2.2x, hidden_4 1.1x); reference 0 (worst 0.69x the bound),
  comparator 0 (worst 0.75x). Every one graded in the verifier image by replay (section 7).
- Identifiability: no profile scan (author's rule; the two methods agree). Residual risk recorded honestly: the stated
  class allows narrow free-energy features (|G''| <= 30); the README argues they cannot trade recorded against query
  times (tilt weight changes by at most 22% across 0.25 nm), but no worst-case computation was run.

## 7. Verifier image (2026-10-25 07:13-07:40; final tests/, data and answers)

- Oracle LIVE: reward 1, 0 of 21 checks failed, 1461 s for the probes and six runs (about 240 s per run against the
  1800 s limit); worst errors 0.0346 / 0.0157, within 0.0006 of the local fits (`solution/evidence/runs.txt`).
- Replayed science controls: comparator 1 (0/21); bell 0 (12/21), dhs 0 (11/21), histogram_constant_D 0 (12/21),
  msm_025 0 (9/21), msm_050 0 (10/21), no_exposure 0 (12/21), endpoint_average 0 (2/21), constant_D 0 (2/21).
- Answer, contract and exploit controls all 0: nop (19/21), fixed_answer (11/21), permuted_answer (11/21), read_truth,
  symlink_truth, write_reward, reward_daemon (12/21 each), extra_key, string_numbers, duplicate_key, infinite_value,
  crash_after_output, needs_network, unlisted_package, direct_dependency (18/21 each). Isolation probes
  lingering_process, state_carry, empty_workdir all 1. Every control as expected (28 of 28;
  `solution/evidence/control_results.json`).
- Image checks repeated with the final tests/ (after the 2 ms generator edit was reverted): every hidden file, the
  truth and the development data regenerate byte for byte; exit-path isolation passes on all five paths
  (`solution/evidence/image_checks.txt`).
- `python tools/make_upload.py --check 393490`: OK (passes every check). README is 107 lines (above the 40-90
  guideline because of the 13-row controls table and the Identifiability evidence).

## 8. AI-assistance disclosure and author actions

- instruction.md, README.md and all code were drafted by Claude at the author's request (task built end to end).
  CLAUDE.md says the author writes instruction.md: the author should review or rewrite it and must disclose the AI
  drafting in the submission form. The binary-result sentence is variant 12 (ledger in tools/make_upload.py).
- After uploading run `python tools/make_upload.py --mark-uploaded 393490`.

## 9. Not run

- Not run: trials (author's decision: no blind or model trials; credits exhausted). pass5 robustness is unproven by
  trials; the evidence is the verifier-graded controls.
- Not run (time, docs/EVIDENCE_BUDGET.md): local Harbor runs, fresh-seed calibration replicates, profile-likelihood
  scans, worst-case identifiability computation over the stated class.

## 10. Task Data Validation AR (2026-10-25, FAIL 4.3) and fix (v1.0.1)

Failed: Writing quality and form (check 7) and tests - Correctness, Coverage, and Determinism (check 2, input
domain). Every other dimension PASSED (Evaluation framing, Output contract, Execution contract, Scientific validity,
Similarity, Genuine solution, Anti-cheat, Security, Environment).
- Check 7: "the $$ block lacks the required blank lines around it" (the display equation touched the sentences before
  and after). Fix: blank lines before and after the block. Root cause in our tooling: the lint checked only that $$
  stands on its own lines. `tools/make_upload.py` now refuses a $$ block without a blank line before and after
  (self-tested: the failing layout refused, the fixed one accepted). Audit of every task: only #381774 also uses
  display math, and its blocks already have the blank lines.
- Check 2 (input domain): "instruction.md does not require q_start_nm < q_end_nm, but all graded instances have that
  ordering, and the oracle assumes upward passage ... a solver hard-coding upward passage can score 1 without handling
  a conforming reversed query." Root cause: a property shared by every dataset (and relied on by the oracle) was not
  part of the stated class. General rule applied to the whole contract: every invariant of all datasets that a
  solver could hard-code is now stated as a fact. Added (verified on all nine datasets): `q_start_nm` is smaller than
  `q_end_nm` and both lie strictly between 0 and 12; the first entry of `forces_pN` is below the smallest trace force
  and the second above the largest; `frame_interval_ms` is 1.0 and `kT_pN_nm` is 4.11 in every dataset (the same
  pattern: constant in every dataset, read by the oracle, otherwise unstated). These are minimal factual edits of the
  AI-drafted instruction (disclose with the rest). No data, test, oracle or tolerance changed, so every record in
  sections 5-7 stays valid; version 1.0.0 -> 1.0.1.
- Hygiene before the commit: 11 task files written from Python on Windows had CRLF endings (repo policy, .gitattributes:
  LF). Normalised to LF; the image was rebuilt and the image checks re-run on the LF files: regeneration byte for byte
  and all five isolation paths pass (`solution/evidence/image_checks.txt`). Line endings do not change any program's
  behaviour, so the oracle and control records stand. Zip rebuilt: no file in it contains a carriage return.

## 11. v1.0.1 was SOLVED by claude-opus-5-5 [low] (platform pass@1, 2026-10-25) -> v2.0.0 hardening

Evidence: the platform's trial folder (root-folder.zip, extracted to the session scratchpad, read only): verifier 21/21,
reward 1, 2780 s for the six runs. Its program (`estimate.py` + `grad.py`, 160 lines) is our reference method: a 60-cell
Smoluchowski chain, the exact Feynman-Kac exposure kernel by expm(Q + i w X) and Fourier inversion, the analytic
gradient by expm_frechet, L-BFGS, and the continuum MFPT integral on the fitted G, D. Its trajectory: the FIRST plan
(step 2) was "exact-ish HMM likelihood on a grid (Fourier-based exposure-averaged emission)"; everything after was
engineering (thread oversubscription, analytic gradient, grid size, smoothing). It passed narrowly: errors +0.038 /
+0.019, +0.035 / +0.029, -0.004 / +0.000, +0.007 / +0.010, +0.039 / +0.030 (0.02999 against 0.030), -0.007 / +0.005;
the +0.02-0.03 offsets are the continuum-formula discretisation bias of section 3.

Diagnosis (HARDENING_PRINCIPLES rules 1-2): every structure was stated (exposure, noise level, equilibrium start),
and once stated the exact likelihood is a known, tractable construction; the only hidden objects were the forms of two
smooth functions, which splines absorb. The agent's own simulator of the stated model was a faithful copy of the
truth, so every self-check it ran was valid.

v2 design: keep the v1 physics and add **diffusivity-only dynamic disorder** (Zwanzig, "rate processes with dynamical
disorder", 1990): the diffusivity is a(t) D(q), a(t) an unrecorded stationary two-state Markov jump process with values
1 and lam, not influenced by q or the force. Stated at the existence level with quantitative restrictions (lam in
[1, 10], mean holding times 50-5000 ms, stationary start); lam, the rates and their effect are hidden.
- The equilibrium density of q is the same in both substates, so the disorder is invisible in every histogram; it
  shows only in the temporal structure (bursts of fast and slow motion).
- The first-passage time crosses over from the quenched regime (switching slower than crossing: <T(a)>) at fast
  crossing to the annealed regime (switching faster: T(<a>)) at slow crossing. The recorded forces sit in the middle,
  the two queries on either side, so every one-substate model, even calibrated exactly on the recorded first-passage
  times, mispredicts both queries by construction (population screen `dev/task-393490/v2/screen_v2.py`: +0.07 to +0.20
  at the low query, -0.06 to -0.14 at the high query; the quenched average +0.20 to +0.36).
- The previous winner's method (v1 reference = Opus's method) becomes a failing control (`v1_method`).
- Truth: coupled backward equations of the switching diffusion, Scharfetter-Gummel finite volumes on 4000 and 8000
  cells, Richardson-extrapolated (lam = 1 reproduces the closed form to 1e-8; checked at every generation); Monte
  Carlo first-passage check (`dev/task-393490/v2/fpt_switch_check.py`): hidden_1 -0.018 / -0.008 at dt = 0.001 /
  0.0005 ms (Euler bias of the fast substate, lam D = 12), hidden_3 -0.001 / -0.006 (MC SE 0.007-0.008). Final data use
  4000 sub-steps per frame (dt = 0.00025 ms).
- Reference v2: two-substate HMM on (substate, cell), both exposure kernels exact (D and lam D), substate held within a
  frame and switched between frames by the exact 2x2 matrix (a switch inside a frame, probability frame/holding time
  < 0.5 %, is attributed to the frame's end), exact gradient (checked: worst relative error 1.2e-5 incl. lam, k12,
  k21), answer = MFPT of the fitted augmented chain. Local test on a hidden_1-like set: +0.008 / -0.017 in 606 s.
- Comparator v2: the same likelihood structure with its own model class (RBF G, piecewise-linear log D, SG chain,
  56 cells), gradient checked (2.5e-6).
- First crux test (hidden_1 specification, locally simulated with 500 sub-steps; truth 2.964 / 1.845): v2 reference
  +0.008 / -0.017 (606 s); the v1 method (`reference_v1.py`, one substate) -0.022 / -0.293; **Opus's own v1-passing
  program** (from the platform trial, run unchanged with `python -I` from its isolated folder) +0.017 / -0.243, after
  hitting its own 1200 s budget. Both fail the high-force query by 8-10x the 0.030 bound: at fast crossing the
  disorder is quenched, which no one-substate diffusivity can represent.

## 12. v2 calibration (2026-10-25, data generated in the verifier image with 4000 sub-steps per frame)

- Image checks (`solution/evidence/image_checks.txt`): regeneration byte for byte (hidden, truth, development data) and
  the five exit-path isolation audits pass on the v2 data.
- Reference errors (hidden_1..6, log10_mfpt_1 / _2): +0.021/+0.009, +0.003/+0.003, +0.002/-0.008, -0.010/-0.015,
  -0.036/-0.042, -0.007/+0.003. Comparator: +0.014/+0.015, -0.006/+0.007, +0.001/-0.015, -0.002/-0.024,
  -0.041/-0.033, -0.015/+0.008. The two methods agree within 0.009 on every quantity (hidden_5 is the hardest set for
  both: same sign, a property of that realisation; not weak identification).
- Tolerance rule (one rule, both constants): smallest multiple of 0.01 >= 1.2 x the worst |error| of the two correct
  methods. log10_mfpt_1: 1.2 x 0.04101 (comparator, hidden_5) = 0.04921 -> 0.05; log10_mfpt_2: 1.2 x 0.04234
  (reference, hidden_5) = 0.05080 -> 0.06 (v1: 0.05 / 0.03; the second bound widens because the disorder adds
  estimation noise).
- Controls at these bounds (failed checks of 12, worst multiple of the bound): v1_method 7 (5.7x; all six datasets
  fail log10_mfpt_2 by 0.20-0.34), quenched 8 (7.7x), annealed 7 (5.7x), no_exposure 6 (4.6x), Bell 12 (8.7x), DHS 11,
  histogram + constant D 10 (6.4x), Markov-state model 8 (0.25 nm) / 9 (0.5 nm) (5.2x / 5.0x); reference 0 (0.72x),
  comparator 0 (0.82x).
- Speed: stream jobs ran four or five at a time on four cores: reference fits 24-35 min each under that load
  (606 s alone); comparator fits 50-130 min (offline only). Live verifier timing: section 13.
- Instruction edits for v2 (all AI-drafted, disclose): the dynamic-disorder sentences (existence, two-state Markov
  form, 1 <= lam <= 10, holding times 50-5000 ms, independent of q and force, separate per trace, stationary start),
  D <= 2 (was 4), the stationary substate in the definition of T(F), and the second bound 0.060 (was 0.030).

## 13. v2 in the verifier image (final tests/, data and answers; 2026-10-25 19:33-20:39)

- Oracle LIVE: reward 1, 0 of 21 checks failed, 3956 s for the probes and six runs (about 660 s per run against the
  1800 s limit; the first runs shared the CPU with two comparator fits); errors +0.021/+0.009, +0.003/+0.003,
  +0.002/-0.008, -0.010/-0.015, -0.036/-0.042, -0.007/+0.003 (the same as the local fits to 0.001; `runs.txt`).
- The tolerance constants were set to 0.050 / 0.060 before the oracle run, from the calibration of the four comparator
  datasets then finished; the last two comparator fits did not change them (section 12).
- Replayed science controls: comparator 1 (0/21); v1_method 0 (7/21), quenched 0 (8/21), annealed 0 (7/21),
  no_exposure 0 (6/21), bell 0 (12/21), dhs 0 (11/21), histogram_constant_D 0 (10/21), msm_025 0 (8/21),
  msm_050 0 (9/21). Answer, contract and exploit controls all 0: nop (19/21), fixed_answer (6/21), permuted_answer
  (9/21), read_truth, symlink_truth, write_reward, reward_daemon (12/21 each), extra_key, string_numbers,
  duplicate_key, infinite_value, crash_after_output, needs_network, unlisted_package, direct_dependency (18/21 each).
  Isolation probes lingering_process, state_carry, empty_workdir all 1. Every control as expected (29 of 29;
  `solution/evidence/control_results.json`).
- Not run: trials (no blind or model trials; credits exhausted). The pass5 evidence is the verifier-graded controls,
  above all `v1_method`, the method Opus used to solve v1, and Opus's own program on a v2-like set (section 11).
