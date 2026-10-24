# Task #393490 — force-extrapolated-folding-kinetics (PROJECT_LOG)

The platform id 393490 is reused: its earlier task (a renewal-log lamp task, see HARDENING_PRINCIPLES.md "Lessons
from #393490") no longer exists in the repository. Nothing of it is reused here.

## 1. Brief and origin (2026-10-23)

Author's brief: study the approved public task
`tasks/mathematical-sciences/applied-mathematics/traffic-flux-inversion` (harbor-framework/terminal-bench-science)
strictly for inspiration, then build a genuinely different PhD-level mathematics task: a program evaluated on 4-6
held-out datasets, ground truth independent of the oracle, every tolerance stated with an exact calibration rule,
an Identifiability paragraph, difficulty from hidden structure or computation beyond simulation (not formatting).
No model or blind trials (credits exhausted); negative controls through the real verifier instead. Never use the
rejected tasks #382828, #382838, #392871. Maximum speed and parallelism (author, mid-session).

What the reference task does (read 2026-10-23 from the public repository): the agent completes
`/app/traffic_solver.py` with `fit_model` (identify the flux family, speed and a hidden two-mode hybrid
ramp-metering controller of a scalar traffic conservation law from sparse density snapshots) and
`predict_scenario` (forward predictions under new command histories). A separate grader imports the file and
applies gates on six sealed systems: flux family and speed within 0.006, visible observations within 2e-5,
trajectories within 2e-4 relative L1, held-out scenarios within 3e-3 to 1.2e-2. Determinism comes from a disclosed
exact discrete update rule: any faithful implementation reproduces the reference trajectories to round-off, and
fairness is argued over the behavioural equivalence class of the controller.

Core difficulty identified: the observed data are a deterministic but **indirect** image of a hidden mechanism
(the controller's switching history) that must be identified as a whole before anything can be predicted at
conditions never observed. The deliverable is a procedure judged on held-out systems.

What is taken from it as inspiration only: **identify the hidden mechanism from indirect data, then predict at a
condition outside the observed range**, with a program judged on held-out instances. Everything else differs
(science, data, deliverable interface, scored quantity, pass rule, generator, oracle, verification).

## 2. Design

Single-molecule force spectroscopy (optical tweezers, constant-force "passive/clamp" mode): the extension of one
nucleic-acid hairpin or protein domain held at a constant force hops between folded and unfolded. Experiments
measure at forces near the coexistence force, where both states are populated, but the biologically relevant
kinetics are at lower (or higher) forces where transitions are too rare to observe. The research question is
the classic one of force spectroscopy (Bell 1978; Evans; Dudko-Hummer-Szabo 2006 PRL; Woodside & Block landscape
reconstruction; Hummer 2005 position-dependent diffusion): **predict the mean first-passage times at an
unmeasured force from constant-force records at several forces**.

Model (stated): Smoluchowski diffusion of the extension with stationary density exp(-U_f), U_f = G0 - f x / kT,
position-dependent D(x), observed every 0.04-0.08 ms with white Gaussian noise of unknown SD. G0 and D are of
unstated form with disclosed restrictions. Scored: the MFPTs a -> b and b -> a at the target force, |ln ratio|.

Cruxes (each biases the natural method by construction):
1. **Extrapolation beyond the data (default attractor).** Bell's law, the Dudko-Hummer-Szabo laws (nu = 1/2,
   2/3) and polynomial fits of ln tau in f are the textbook route. The planted profiles have two barriers whose
   relative weight changes with force; the barrier that limits the kinetics at f* is not the one that limits them
   in the measured range, so any extrapolation of per-force rates is biased (even exact per-force MFPTs give
   errors 0.50-1.59 in ln with Bell, up to 1.19 with DHS on the final hidden files; a quadratic amplifies per-force noise 4.7-8.3x at f*).
2. **Measurement noise of unknown SD comparable to the well widths** (0.7-1.3 nm): the histogram of the trace is
   the landscape convolved with the noise; it fills the barriers; Kramers-Moyal moments are inflated.
3. **Coarse sampling** (interval comparable to the folded-well relaxation time): the Euler / Kramers-Moyal
   short-time expansions are biased; the exact propagator over one interval is needed.
4. (Dropped as a crux after the final controls, see section 8.) Position-dependent diffusivity of unstated form,
   with a 2.5-3.5x dip at one barrier.

Reference: exact likelihood of the noisy traces under a finite-volume reversible chain on a 0.33-nm grid (exact
propagator expm(Q dt) per force and interval, windowed forward-backward), G0 a cubic B-spline (knots 0.75 nm), ln D
a cubic B-spline (14 functions), light roughness penalties; EM with exact M-step gradients (Frechet adjoint of
expm) accelerated by SQUAREM, then an L-BFGS polish; MFPTs by the closed-form quadrature of the fitted functions.

Ground truth: closed-form MFPT quadrature of the planted G0, D at f* (not the oracle). The sampler is an exact
1600-cell chain whose MFPTs equal the closed form to < 1e-4 relative.

## 3. Similarity check (official repository, 71 tasks listed 2026-10-23)

Task list read from the GitHub tree of `harbor-framework/terminal-bench-science` (`tasks/<domain>/<category>/<task>`,
71 tasks). Nearest candidates and why this task is materially distinct:

- `traffic-flux-inversion` (applied-mathematics, the inspiration): deterministic hyperbolic conservation law with
  a hybrid controller; identify a flux family, a speed and a discrete switching law from sparse snapshots;
  `fit_model`/`predict_scenario` API; gates on exact trajectory reproduction (1e-5 to 1e-2). Here: a stochastic
  diffusion (parabolic Fokker-Planck), noisy continuous traces, a scalar mean-first-passage time at an unmeasured
  force, a CLI program run on held-out datasets, a calibrated log-ratio bound. No shared objective, data, generator,
  wording, pass rule or oracle design.
- `ode-law-discovery`, `koopman-mfg-id` (applied-mathematics): identification of deterministic dynamics (symbolic
  ODE laws; Koopman / mean-field-game operators). Not stochastic first-passage inference.
- `rbc-temperature-inference` (applied-mathematics): continuum convection field assimilation. Unrelated.
- `nanoindentation-property-extraction` (materials-science): mechanical property extraction from load-displacement
  curves; deterministic contact mechanics, no stochastic kinetics.
- `noisy-blackbox-optimization`, `symbolic-regression`, `highdim-mediation-debiasing`, `small-area-equivalence`
  (operations research / statistics): unrelated objectives.
No public task concerns force spectroscopy, free-energy landscapes, diffusion with position-dependent diffusivity,
first-passage times or force extrapolation. Within this repository the nearest is #393534 (smFRET rate constants
from photon streams: a discrete-state hidden Markov model, different data, physics and scored quantity).
Not derived from any public task (rule "Never adapt public tasks"); the rejected tasks #382828, #382838, #392871 were
not consulted.

## 4. Prototype findings (2026-10-23, dev/task-393490/proto/)

- First reference fit was biased by -0.24 in ln tau even at the measured forces. Cause: ln D as 7 cubic B-splines
  over 30 nm cannot follow a 2-3 nm wide dip (projection of the truth alone gave -0.10/-0.14), and a roughness
  penalty of 2 per squared second difference cost 335 log-likelihood units at the truth. Fix: 14 ln D functions
  (projection error < 0.002 in ln tau), knots 0.75 nm for G0, penalties 0.05 / 0.5, truth landscapes with
  |G0''| <= 5.9.
- Speed: dense forward-backward 16 s per pass -> windowed kernel (emission window 5.5 noise SDs, propagator band)
  1.2 s; plain L-BFGS needed 300+ iterations (730 s) -> moment-based start (noise SD from the increment
  autocovariances: 1.004 vs 1.0) + EM with SQUAREM: 195 s on 2 threads, error +0.026 / -0.007, polish +0.010 /
  -0.005.
- Naive methods on the shipped hidden files (ln error tau_ab / tau_ba ranges over the five files): dwell + Bell
  -1.53..+0.15 / -1.95..-0.68; dwell + DHS(2/3) unstable (up to |58|); dwell + quadratic -1.95..+2.0 / -2.81..+0.07;
  raw histogram + Kramers-Moyal -1.8..-0.59 / -3.22..-1.60; deconvolved histogram + noise-corrected KM
  +0.31..+0.89 / -0.45..+0.74.

## 5. AI-assistance disclosure

The instruction (`instruction.md`) was drafted by Claude in this session (the author asked for a complete,
submission-ready task under deadline). It must be disclosed in the submission form's AI-assistance statement, or
rewritten by the author before upload (CLAUDE.md hard rule: the instruction is the author's text).

## 6. Status

See the README (Verification, controls table) for the final numbers. Not run (author's decision): blind / model
trials.

## 7. Calibration, identifiability and the hidden_2 design change (2026-10-23 evening)

- Timing bug: multi-threaded OpenBLAS on ~100x100 matrices fought the Numba threads (expm 116 ms instead of 1 ms,
  one EM step 203 s instead of 6 s). solution/estimate.py now sets OPENBLAS/OMP/MKL threads to 1 before importing numpy;
  the EM time guard checks the clock after every M-step iteration (budget 450 s).
- Tolerance rule (finalize.py): smallest 0.01 multiple >= max(1.25 x worst error of reference and comparator over all
  calibration fits, max over shipped files of |err| + sqrt(6) se), and at which the exact profile drops >= 3.0 at both
  boundaries on every shipped file. tau_ab 0.54 (se term, hidden_1); tau_ba 0.52 (se term gives 0.51, profile at 0.51
  drops 2.75 on hidden_2, at 0.52 drops 3.01).
- hidden_2 originally (target 15.6 pN, sigma 1.0) dropped only 2.43 at the upper tau_ba boundary. Following the rule
  "change the data, not only the tolerance": sigma 1.0 -> 0.8 (same seed: same latent path, no effect on the +0.15
  offset), then target 15.6 -> 15.3 pN; hidden_2 re-fitted (r = 0 with SE, r = 1, comparator) and re-profiled.
- Start extension a varied across datasets (was 0.0 everywhere: input-domain coverage); fits do not depend on a, b or
  f*, so earlier fits were re-scored from their parameter vectors (rescore.py).

## 8. Final verifier controls (2026-10-23 22:10): the constant-D variant passes

`const_d` (the reference's exact likelihood with a position-independent D) scored reward 1 on the final hidden files:
the planted D dips (2-3.5 fold) move the target-force MFPTs by less than the tolerances once the landscape is fitted
exactly. Position-dependent D is therefore NOT claimed as a crux: the README lists three cruxes (extrapolation past a
switching barrier, noise deconvolution, coarse sampling), and `const_d` is reported as a passing simpler variant
(expected 1). Redesigning D to make it bite would need new data and a full recalibration (author's deadline). The
cruxes that are claimed each have a failing control: dwell_bell, dwell_dhs, dwell_quad (extrapolation), hist_km,
km_deconv (noise / coarse sampling), no_noise (noise).

## 9. Script validation run #140159 (2026-10-23 22:44): input file named like grader truth

"file(s) under environment/ are named like grader truth: environment/data/dataset_*/target.json". The file is agent
input (target force and extensions a, b), so it was renamed `query.json` (hidden copies `hidden_query.json`) in the
generator, verifier, solution, controls and instruction (one AI-assisted instruction edit to disclose: the file name).
Re-graded in the rebuilt image: reference reward 1 (1,104 s), all 23 light controls as expected, regeneration byte for
byte (ground_truth.json sha256 45791c8b...). make_upload.py now refuses environment/ file names containing target,
truth, answer, expected, label, gold, solution, reference or ground (no other task affected). Zip rebuilt.

## 10. v2 (2026-10-24): both pass5 models solved v1 -> two parallel folding paths

Diagnosis: v1 stated a one-path diffusion completely (only G0, D of unstated form); its exact method (grid HMM with an
exact propagator) is standard, and the tolerances (0.54 / 0.52) were wide. Rule applied (HARDENING_PRINCIPLES "When
both models solved a task"): score a functional the natural model gets wrong even when fitted perfectly, and grade the
previous winning method as a control.

New structure: the extension diffuses on a GRAPH - a common folded segment (x <= xl), a common unfolded segment
(x >= xr) and two parallel paths over (xl, xr) with their own profiles G1, G2 (Gp = G0 at the junctions; Kirchhoff
junction conditions; path never recorded; path changes only through a common segment). Branch points given in
query.json (`branch_start_nm`, `branch_end_nm`). Path 1 has its transition state at about 3.5 nm and a low region
beyond; path 2 stays low to about 9 nm and has its transition state at about 11 nm.

Why one-path methods fail by construction: for any 1D diffusion tau(f) is a Laplace transform of a positive measure
in f, so ln tau is convex in f; the potential of mean force of two parallel paths is their lower envelope and
under-estimates every barrier. First tests (design A): the v1 reference (one path, exact) misses by -0.35..-0.71 in ln
at the MEASURED forces and up to -0.50 at targets; the two-path reference +0.09..+0.14 / -0.02..+0.04. Development
dataset 1 of the final family: one_path -0.15 / -0.47.

Reference v2: graph HMM (0.33-nm cells, both paths share cell centres; ~136 states), G0 B-spline + path deviations
with zero end coefficients, ln D B-spline, EM + SQUAREM from one symmetry-breaking start (the paths are exchangeable:
the mirror start converged to the same likelihood), L-BFGS polish, MFPTs by sparse solves on a 0.05-nm graph. Per-run
limit raised to 1200 s (verifier timeout 7200 s), internal budget 960 s. Comparator: RBF G0, windowed-RBF path
deviations, piecewise-linear ln D, 0.28-nm grid. Truth: sparse solves on a 0.0125-nm chain (checked at 0.025 nm).
Sampler: 0.05-nm chain (0.0325 nm was too slow for dense expm on the shared machine).
Controls: one_path (the v1 reference) replaces const_d; no_noise dropped (noise covered by hist_km, km_deconv).
Instruction (Claude-drafted, to disclose): model paragraph rewritten for the graph, query keys, 1200-s limit.

## 11. v2 calibration and scope (2026-10-24)

- Reference r = 0 errors (ln): hidden_1 -0.200 / +0.078, hidden_2 +0.014 / -0.059, hidden_3 -0.056 / +0.003, hidden_4
  -0.055 / +0.041, hidden_5 -0.102 / +0.137; comparator within 0.18 / 0.08; one_path on dataset_1 -0.146 / -0.467.
- Profile points exposed under-convergence: a constrained fit on hidden_5 was 25 log-likelihood units ABOVE the
  reference's fit; 400 more L-BFGS iterations on hidden_4 gained 28 units and moved tau_ab -0.055 -> -0.110 (path
  profiles have weakly determined directions). Coarser path bases are not an option (representation error +0.08).
  Fix: the final stage is now a few EM cycles plus L-BFGS (maxiter 400, maxcor 30) to the 960-s deadline.
- Tolerance rule (finalize.py): smallest 0.01 >= 1.5 x worst |error| of every correct fit (reference, reference
  continued by 400 L-BFGS iterations, replicates, comparator): tau_ab 0.30 (0.1999 x 1.5), tau_ba 0.21 (0.1365 x 1.5).
- Scope (author, 2026-10-24): evidence at the level of approved public READMEs; no profile-likelihood scan, no more
  replicates; exploit/isolation controls partly re-graded (verifier code unchanged from v1).
- Final tolerances (finalize.py, standard-error term added after docs/EVIDENCE_BUDGET.md rule 5 for weakly identified
  files): tau_ab 0.47 (hidden_1: 0.1999 + sqrt(6) x 0.1066), tau_ba 0.35 (hidden_5: 0.1365 + sqrt(6) x 0.0854).
  one_path (v1 reference) fails all five hidden datasets (tau_ba -0.36..-0.64; tau_ab -0.54 on hidden_2).
- Science controls graded by replay (docs/EVIDENCE_BUDGET.md rule 2): estimates in control_estimates.json, graded in
  the verifier image; the reference, isolation, exploit and contract probes ran live. README rewritten in the short
  official style.
- The shipped data were written by the 0.0325-nm sampler (the first generation container had not stopped when the
  grid was changed to 0.05 nm); generate_data.py set back to 0.0325 nm so that it reproduces them byte for byte.
