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
