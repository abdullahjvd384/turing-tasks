# Project log — TB-Science task #393545 (`collar-records-behavioural-bout-lengths`)

Built with Claude Code on 2026-10-21 at the author's request: "a new mathematics task (applied mathematics,
formal mathematics, operations research or statistics), exceptionally challenging and research-level,
original, rigorous and objectively verifiable, different from the existing ones; follow every project and AR
requirement (qualityChecks, pass5RewardValidation); **no blind trials or other model trials** (credit limit,
time); essential static review instead; do not claim checks that were not run; maximum speed". The author's
machine had all 4 cores busy with another session; heavy jobs (calibration, controls, Harbor) were run only
after the author freed them.

Metadata: `mathematical-sciences` / `statistics` / `hidden semi-Markov models: nonparametric bout-length
estimation from censored animal tracks with state-dependent record loss and animal-specific step scales`;
schema 1.4 new structure (`turing/collar-records-behavioural-bout-lengths`).

## 1. Design choice

The repo's tasks so far are Hawkes cascades, delay distributions under truncation, a selection model,
rough volatility, unlabelled renewal superpositions (#393490) and a multistate panel model (#393492, another
session). This one is a **hidden semi-Markov model** problem from movement ecology: behavioural bout lengths
from hourly collar records.

- 150 animals per dataset, each tracked for 60–200 consecutive hours. Two behavioural states (encamped,
  travelling) alternate; bout lengths are i.i.d. per state from $ p_s(d) $, $ 2 \le d \le 120 $, form not given
  (geometric, negative binomial, discretised Weibull / lognormal, discrete uniform, two-component mixtures).
- Records: lost with a state-dependent probability (at most 0.4); otherwise step = animal factor $ c_a \in
  [0.5, 2] $ times a draw from the state's step law (lognormal, gamma, Weibull, mixtures), and a turning angle
  from the state's angle law (von Mises, wrapped Cauchy, uniform, mixtures). Encamped step median at most a
  quarter of the travelling one (stated; label convention and separation).
- **Stationary start** (the behaviour process has run long before tracking starts) and an end unrelated to
  the behaviour: the first bout of every track is length-biased and left-censored, the last right-censored.
- Scored per state: mean bout length $ \mu_s $ and time-weighted mean bout length
  $ \lambda_s = E[D_s^2]/E[D_s] $ (relative errors).

Cruxes:
1. **Bout-length form.** The movement-ecology default is an HMM (geometric bouts, $ \lambda \approx 2\mu $);
   flexible parametric families (negative binomial) miss bimodal, flat-topped and truncated-heavy-tail laws.
2. **Edge bouts.** With tracks of 60–200 h and encamped bouts up to 120 h, a large share of bouts is
   censored. The textbook HSMM starts the first bout at the track start and treats the last as complete; the
   exact likelihood uses $ P(\text{first bout ends at } r) = P(D_s \ge r)/(\mu_E + \mu_T) $ (stationary
   residual) and survival for the last. An agent's simulator that starts bouts at the track start reproduces
   its own wrong assumption, so its self-check cannot see this error.
3. **Informative record loss, animal scales, emission forms**: secondary; they bias some methods on some sets.

Reference (`solution/estimate.py`): EM for the explicit-duration HSMM with exact stationary-start and
right-censoring terms; free pmfs (2..120), step law as a 48-kernel Gaussian grid on log-step minus the
animal's log-factor, 36-bin angle histogram, per-state loss probabilities, per-animal log-factors. The
dwell M-step solves the stationary-start coupling exactly ($ p_s(d) = n_s(d)/(\kappa_s + A d / M) $).

Comparator (`solution/evidence/independent_comparator.py`): different model class and different computation:
logistic-spline discrete hazard for the bouts, 3-component normal mixture (log-step) and 2-component von
Mises mixture (angle), expanded-state (bout-age counter) forward-backward.

### Design iterations (negative results kept here, not shipped)

1. **First draft (50 animals, tracks 250–600 h, bouts up to 200 h).** Reference on dev 1: errors ≤ 2.4 %.
   Screen on dev 1: HMM default got both MEANS right (0.1 %, 0.0 %) and missed both time-weighted means by
   26–27 %; but naive edge handling, ignoring record loss, no animal scales, parametric emissions and
   Viterbi run lengths all stayed within 3.3 %, and the negative-binomial HSMM passed dev 1 (2–3 %). A
   nonparametric HSMM with any edge treatment would have passed: too easy. Also, $ \lambda $ was exposed to an
   identifiability attack through tail mass near 200 h that tracks of 250–600 h barely resolve.
   **Redesign:** 150 animals with tracks of 60–200 h (same record count), bout support 2..120 h, encamped loss
   probability raised to 0.25–0.40. Edge bouts become a large share of all bouts, and every bout fits inside
   the longer tracks.
2. Comparator first run: log-likelihood oscillated and the bouts collapsed to 2 h. Cause: Numba's parallel
   transform hoisted the per-hour `np.zeros` buffer out of the backward loop, so `be` and `nb_` aliased after
   the first swap (the pure-Python version was correct). Fixed by an explicit copy; the Numba and Python
   versions now agree exactly. Cross-check: on 6 tracks of dev 1 the comparator's expanded-chain forward pass
   and the reference's segment recursion give the same log-likelihood to 13 digits (−8855.954613110875 vs
   −8855.954613110862).
3. EM stopping: the four scored moments are stable to 1e-4 after about 20 iterations; the first rule (relative
   log-likelihood change 1e-7) ran 300+ iterations. Now: stop when the log-likelihood change is below 1e-6
   (relative) and no moment moved by more than 1e-4 over 10 iterations (80 s instead of 551 s on dev 1).

4. **Old-design calibration (150 animals, every bout 2..120 h; archived in `dev/task-393545/evidence/old_design/`).**
   Reference and comparator agreed fit by fit (their errors are the data's sampling noise), worst 0.076 / 0.129
   (mean / time-weighted mean) -> tolerances 0.10 / 0.17. Real-verifier controls all as expected after
   reclassifying three nuisance-only variants (parametric emissions, fresh first bout with the last bout still
   censored, no animal scales), which PASSED and are therefore not cruxes. **But the profile likelihood failed
   the D3b rule**: pinning a scored value at truth x (1 +/- tol) cost less than 3.0 log-likelihood units on
   several files, worst +17 % on the travelling time-weighted mean of hidden_4 for 0.41 units and of hidden_6 for
   0.11 units. Mechanism: $ \lambda = E[D^2]/E[D] $ is leveraged by tail mass; for travelling bouts (mean 5-8 h)
   with support up to 120 h, a mass of 0.05 % at 120 h raises $ \lambda_T $ by 17 % while the data expect about
   half a bout of that length, so the data cannot exclude it. A reviewer would construct exactly this pair.
   **Redesign (v3):** a stated support of 2..40 h for travelling bouts (every generating travelling law already had
   less than 0.3 % mass beyond 40 h; the laws are now truncated there and the truth recomputed), and 200 animals
   instead of 150 (records 25,202-26,570). The reference, comparator, controls and profile scripts take the
   per-state support. The Harbor oracle run on the old design was stopped (moot).
5. **v3 calibration (2026-10-22, 144 fits, 4 workers):** worst errors of the two correct estimators 0.080 / 0.084
   (tw fell from 0.129); every crux shortcut fails in 3/3 realisations (at most 4/18 sets within).

6. **Profile likelihood (v3, D3b).** First attempt (`profile_moments.py`, reference stopping rule) understated
   drops: the free fit stops when the moments are stable while the log-likelihood still creeps up. Final scan
   (`profile_final.py`): free fit continued until the gain is below 1e-3 per EM iteration (819-1983 iterations,
   23-56 min per file), constrained fits warm-started from it (11-93 iterations). **Bug found in my own tool:** six
   upper-side constrained fits had not met their pinned value (e.g. hidden_2 travelling tw: target 8.56, end 7.59,
   "drop" 0.92) because the free fit gives zero probability to long bouts and an EM M-step cannot move mass onto a
   length with zero expected count. Fix: a pseudo-count of 1e-6 on every allowed length in the constrained M-step,
   plus a check that the pinned value holds at the end (`attained`). All 48 boundaries were re-run with the fix.
7. **Tolerances.** Calibration rule (1.25 x worst error of the two correct estimators over 36 fits): 0.10 / 0.11.
   Chosen 0.12 / 0.15 from a quadratic reading of the first-design profiles; the strict scan at 0.12 / 0.15 found
   hidden_3's travelling tw at -0.15 only 2.71 units below the best fit (the reference's own error there is -0.084),
   so TOL_TW became 0.17. Final: **0.12 / 0.17**, every boundary >= 3.16 units (median 12.5). Every crux shortcut
   still fails 3-6 of 6 sets in every realisation at 0.12 / 0.17.
8. **Not cruxes on v3 (real verifier, reward 1):** parametric emissions, fresh first bout with censored last bout,
   no animal scales, and lost records treated as uninformative together with no animal scales. They are reported
   as correct variants that show what is not needed; the claimed cruxes are the bout-length form and the censored
   last bout.

## 2. instruction.md provenance (DISCLOSE in the AI-assistance statement)

The instruction of this task was drafted by Claude Code (the author asked for every artifact to be prepared,
with no time to write it). Sentences copied verbatim from the author's final #393474/#393490 instructions (they
passed every Task Data Validation dimension there): the development-data opening pattern, the execution
contract (time, CPUs, memory, disk, offline sandbox with `socket()`/`io_uring_setup()`, reset, exit status,
read-only directories, temporary files), the package sentence, the binary-result sentence and the closing
line. **Written by Claude (new; the author should review and may reword them before upload):** the title; the
description of `records.csv`; the behaviour model (two states, bout-length support, stationary start); the
record model (loss, animal factor, step and angle laws, median restriction); the definitions of $ \mu_s $ and
$ \lambda_s $; the output keys; the additional-datasets size sentence; the relative-error sentence.

**v4 (2026-10-22), also written by Claude (disclose):** the behaviour-model paragraph (tempo factor $ \theta_a $ in
[0.5, 2] with an unstated law; bout length $ \lfloor \theta_a X + 1/2 \rfloor $ with a base law $ F_s $ supported within
[3, 60] / [3, 20]; start and stop chosen without regard to the behaviour and to $ \theta_a $); the step variable renamed
$ Y $ (it clashed with the bout variable $ X $); the targets paragraph ($ \bar\mu_s $, $ \sigma_E $); the three output
keys; the record-count sentence (24,500-26,500); the accuracy sentence with 0.12 / 0.30. The time-weighted means of
v3 were removed from the instruction.

## 3. Results (2026-10-22, v3)

- Calibration: 144 fits (`solution/evidence/calibration_table.txt`). Correct estimators 0.080 / 0.084 worst; every
  crux shortcut fails 3-6 of 6 sets in every realisation at the final tolerances 0.12 / 0.17.
- Profile likelihood: 48/48 boundaries attained and >= 3.16 units (`solution/evidence/profile_scored.txt`).
- Real-verifier controls: 31 controls, all as expected (`solution/evidence/control_results.txt`).
- Verifier image: regeneration byte for byte (ground_truth sha256 7373d34f...), isolation check ALL PASS.
- Harbor (TOL_TW 0.15 copy): oracle 1.0, nop 0.0.
- Not run (author's decision): blind / model trials; pass5 robustness unproven.
- New repo rule ported before grading: `/logs/verifier` root-only 0700 in test.sh and `_lock_reward_dir`
  (from #393490's updated verifier).

## 4. v4 hardening (2026-10-22): both models solved v3 at pass5

Author: "both AI models solved the current version successfully; redesign into an exceptionally challenging task".
No trials (credits); evidence by calibration, crux controls, profile likelihood and real-verifier controls.

### 4.1 Diagnosis of v3 (why it was solvable)
1. **Fully stated model.** Two alternating states, i.i.d. bouts, supports, stationary start, loss model: an agent
   writes exactly that explicit-duration HSMM (a standard tool: Guedon 2003, mhsmm) and checks it by simulating the
   stated model; the "invisible" crux (stationary start) was disclosed in words and, alone, not decisive.
2. **Target = parameter of the textbook model.** Bout-length moments are what a correct nonparametric HSMM
   estimates; careful pattern matching (HSMM + survival for the last bout) lands on the answer.
3. **Data-noise-limited tolerances** (0.12 / 0.17) forgave approximations; the nuisances never bit.

### 4.2 Hardening principles applied (reusable; also added to docs/HARDENING_PRINCIPLES.md)
- Score a **functional the natural model gets systematically wrong even when fitted perfectly** (here: an
  animal-averaged quantity under hidden individual heterogeneity, where any pooled law is length-biased), not a
  parameter of that model. The agent's best v3-style solution becomes a failing control.
- Add a target the natural model **cannot produce at all** (between-animal SD: the pooled model has none; per-unit
  estimates are dominated by their own noise) that is identified only through within-unit dependence, i.e. by a
  genuine deconvolution of a mixing law.
- Keep per-unit information thin (1-34 censored bouts per animal) so "estimate each unit and average" is biased.
- Hide the forms (tempo law, base laws), state quantitative restrictions (tempo in [0.5, 2], base supports
  [3, 60] / [3, 20], exact rounding rule) so the targets stay identified.
- Check the crux against the *previous winning solution* explicitly (v3 reference = control `pooled`).
- Pure scale heterogeneity leaves some functionals unbiased under pooling: the pooled time-weighted mean
  E[D^2]/E[D] is exactly the animal average for a pure scale factor (+0.000 on every set), so v3's tw keys were
  dropped. Always compute the pooled bias of every candidate target before scoring it.

### 4.3 v4 design
- Animal a: tempo theta_a in [0.5, 2] (law not given: two-/three-point, log-uniform, truncated lognormal); given
  theta_a, bout = floor(theta_a X + 1/2), X from base law F_s on [3, 60] (E) / [3, 20] (T), form not given
  (truncated lognormal / Weibull, uniform, bimodal mixtures). Records as in v3.
- Scored: mean_encamped, mean_travelling = average over the dataset's animals of mu_s(a); sd_encamped = SD over
  animals of mu_E(a). Truth exact from the per-animal pmfs and the dataset's drawn tempo factors.
- Pooled bias factor 1/(E theta E 1/theta) - 1 = -0.10 .. -0.24 on the hidden sets.
- Reference: pooled v3 HSMM warm start, then EM with a 9-point free tempo grid, 0.25-bin base histograms, exact
  rounding maps A[k, d, b], per-animal E-step under every theta_k (stationary start of that tempo, censored last
  bout), exact M-step with the stationary-start term. E-step loops bounded by each state's largest bout length
  (about 3x faster). Stops when no output moves > 0.1 % over 10 iterations (EM's tail is slow along the
  tempo/base trade-off: 300 iterations otherwise).
- Comparator: three-component log-normal tempo law on 9 nodes, 20 log-spaced-knot piecewise-linear base densities,
  expanded-state chain per node, L-BFGS / Nelder-Mead M-steps.

### 4.4 Iterations (negative results kept)
1. First comparator (two-component tempo law, 12 equally spaced knots): +6.8 / +7.2 / +32.9 % on hidden_5 (peaked
   Weibull(4) base: knots 5.2 h apart too coarse) and -8.5 % SD on a three-point set (two components cannot fit three
   clusters); also an OverflowError when Nelder-Mead pushed a log-width far out. Fixed: 20 log-spaced knots, three
   tempo components, parameter box; all comparator fits re-run.
2. hidden_6 first had a mild tempo law (log-sd 0.3, true SD 4.6 h): both estimators missed its SD by +14 %. Then
   log-sd 0.55 with a very dispersed base law (lognormal log-sd 0.9): reference +22 %, comparator +7 % on the same
   file, i.e. a flat likelihood in the spread. Final hidden_6: tempo log-sd 0.55, base lognormal log-sd 0.6; all
   its fits re-run (results replace the earlier ones; earlier records kept in
   dev/task-393545/evidence/calibration_runs_with_old_hidden6.jsonl).
3. A reference test with 11 grid points and unbounded loops took 1671 s on the loaded machine (300 iterations);
   9 points, bounded loops and the 0.1 % stopping rule: 2-11 min per fit on one core.

### 4.5 Calibration (v4)
36 fits of the two correct estimators (6 sets x shipped + 2 replicates): worst mean 0.042 (reference, hidden_6 rep 2),
worst SD 0.183 (reference, hidden_6 rep 2; the comparator 0.145 on the same replicate). Rule (1.25 x worst, next
0.01): 0.06 / 0.23, later widened to 0.12 / 0.30 by the profile likelihood (4.6). Crux controls (shipped + 1 replicate, 12 fits each): pooled, ratio, HMM, frailty with textbook
edges fail 6/6 sets in every realisation; decoded bouts 4-5/6; all still fail >= 3/6 at 0.08 / 0.30.

### 4.6 Profile likelihood and final tolerances (v4)
- First scan at the calibration bounds 0.06 / 0.23: on hidden_1 the mean boundaries were only 0.61-2.43
  log-likelihood units below the best fit (implied SE about 3.6 % vs a calibration spread of about 2 %). A
  continuation test showed the free fit was converged (+0.09 units in 10 more iterations), so this is real: the
  animal-averaged mean is identified only through the within-animal information that corrects the length bias. The
  0.06 records are archived (dev/.../profile_v4_tol006.jsonl).
- Final bounds 0.12 (means) and 0.30 (SD): all 36 boundaries attained and >= 3.0 units (smallest 3.74, hidden_5
  travelling mean +tol; median 7.64). solution/evidence/profile_scored.txt. Crux shortcuts still fail >= 2/6 sets
  in every realisation at 0.12 / 0.30; the v3 winner (exact pooled HSMM) fails 6/6 in both.
- Profile-tool pitfalls fixed on the way (all logged in dev/.../logs): an SLSQP h-step was far too slow (50 min per
  boundary); a linearised SD step without a ramp could not reach +-30 % in one step; a "closest attainable" fallback
  collapsed the tempo weights (SD 0.001, drop 1940, not attained: rejected records). Final SD step: exact SLSQP on the
  9 tempo weights + linearised base-law tilt with the multiplier root-found on the exact SD, target ramped over 20
  iterations, min 25 iterations; failures are recorded instead of stopping the pool. A process kill by command-line
  pattern also killed an unrelated run whose --only list contained the pattern: kill profile runs by PID only.

## 5. Task Data Validation AR of v4 (2026-10-22): FAIL 4.7, "instruction.md - Writing quality and form" check 1 -> fixed

Every other dimension passed (Output contract check 10 and Evaluation framing included). Check 1: "The padding is: 'The
task is solved only if every listed bound holds on each of the six additional datasets, and it is not solved otherwise;
satisfying only some bounds is insufficient.' Its latter two clauses repeat the first without adding a condition." The
judge classed every other flagged sentence (invocation, sandbox, packages) as contract text. Root cause: the repo's
required binary sentence (variant 6, and every later variant 7/8) adds restating clauses to satisfy the other two
judges. Fix (variant 9, the Data Quality rubric example's own form): "The task is solved only if every listed bound
holds on each of the six additional datasets." It names the task's result and unit (check 10) with no "otherwise"
dichotomy (framing) and no restatement (check 1). **Disclose:** Claude deleted the two trailing clauses of the last
sentence of the accuracy paragraph; nothing else changed (tests, data, solution and controls unaffected; the controls
do not read the instruction). `tools/make_upload.py` now requires variant 9 for every binary task (self-tested: v3-v8
refused, v9 accepted); CLAUDE.md item 9 and REVIEW_CHECKS A2.3 record it. Zip rebuilt; `--check 393545` OK.
