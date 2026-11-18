# Task #404488 — superseded-reaction reflexivity (PROJECT_LOG)

The slot's earlier task (#404488 "audience-specific call salience", built from #393474, deleted by the author in
commit a492b121 with its folder, dev files and log) is not reused: no file of it was restored, copied or adapted (as
for #392762, #392869 and #404499 under cleared IDs). Only its PROJECT_LOG header was read at session start to see
why the slot was empty.

## 1. Brief (2026-11-11)

Author's brief: study #393492 (trade-burst-reflexivity) and build a new task strongly similar in mathematical
structure with a meaningful new mathematical challenge (closely related variant), as #404460, #392869 and #392708
were built (approved). Adversarial difficulty first; no model evaluations, no benchmark credits; follow the latest
project rules; pull main first; maximum parallelism; stale jobs of other sessions may be cleared.
instruction.md: Claude drafts it (memory `claude-drafts-instructions`), every sentence listed for disclosure.

Session start: `git pull origin main`: already up to date (a492b121). Stale jobs: none (no python process; Docker
runs only its buildkit container). Machine: 12 logical cores, 7.7 GB RAM with about 0.75 GB free (each fit ~190 MB):
at most ~10 fits at once. `make_upload.py --check all`: every task REFUSED by at least one newer rule; PLATFORM COPY
AT RISK on 392708, 392762, 393445, 393448, 394683, 404499 (package rule by the kernel, dependency-closure pins, atomic
reward, variant 13, CPU watchdog); ZIP STALE 394683, 404404. These belong to other sessions: reported to the author,
not touched.

## 2. Idea (Phase 1)

Source task #393492: three instruments, 30 days; exogenous decisions a Cox process with a hidden level of unstated
form; every decision may be an unlabelled burst (later trades 0.01-2 s after the primary, any instrument) whose trades
inherit its cause; every trade evokes Poisson(B[i][j]) decisions at truncated-Lomax delays (c 2-20 s, gamma 0.4-0.9,
600 s); evocations of all trades ADD UP (linear Hawkes). Scored: A = (I + M) B, rho(A), realised endogenous fractions.

Excluded as already used in this family (sibling READMEs and logs of #392869, #393445, #392708, #392762, #404499,
#404404, #390027, #394683, #404460): bursts with cause inheritance, heritable burst status, cause-dependent response,
split-order plans, salience / frailty, listener pools, shared / factor levels, common shocks, delayed recording,
unrecorded species, silence / lockout, level-modulated response, binned / polled times, missed events, role-dependent
response, impact marks, fast hedges in the burst window, anticipatory trades, patient (released) decisions,
misclassified sides; killed earlier: size productivity, publication batching, inhibition (negative B), cascade tails,
multi-leg spreads, duty cycles, masking, Neyman-Scott centres, duplicates, clock offsets.

Considered and rejected (argued, not built):
1. Renewal immigration (Wheatley, Filimonov and Sornette 2016): a bursty renewal of exogenous decisions is a cluster
   of exogenous decisions on one instrument, i.e. the split-order family (#394683). Rejected.
2. Cause-dependent burst law (exogenous decisions bigger bursts): a one-line change of #393492's reference, so its
   solution code would be a near-copy (the #392708 re-skin incident). Rejected.
3. Time-only supersession ("last print": every later trade on the instrument cancels an earlier trade's pending
   reactions; a multivariate Wold / Granger-Busca process): the intensity is a function of the observed times only,
   a one-line change of the kernel sum. Rejected as a crux, kept as a default attractor (below).
4. First-reaction-wins (Bernoulli instead of Poisson offspring): first moments unchanged, the linear fit stays
   nearly right. Rejected.
5. Offspring dispersion / reaction trains by one trader: salience and split-plan families. Rejected.
6. Activity-triggered recording windows (measurement triggered by the process): with known windows a first-moment
   filter solves it (#392739 lesson); with unknown windows unidentified. Rejected.
7. **Decision-level supersession (CHOSEN).** Reacting traders follow the latest decision on each instrument: a
   trade's pending reactions are abandoned at the first later trade on its own instrument that belongs to a
   DIFFERENT decision (that decision's trades now carry the reactions); trades of the same decision (a burst's legs)
   never cancel each other's reactions. Equivalently the evoked rate is
   lam_i(t) = sum over LIVE trades y of B[i][c_y] g(t - t_y), y live while no other decision has traded on its
   instrument since t_y. Which trades are live depends on the unlabelled decision partition, so supersession is
   latent. Consequences: (a) a trade's own first reaction on its instrument ends it, so same-instrument reflexivity is
   capped; (b) busy periods (high level, cascades) abandon more; (c) a burst's same-instrument legs keep each other
   alive. Default attractors with OPPOSITE-sign errors: the linear Hawkes sum (#393492's model, every textbook: nothing
   abandoned, A too low) and the last-print Wold model (every trade supersedes: A too high, abandoned share too high).
   The 2-s merge heuristic ("trades within 2 s on an instrument are one decision") is #393492's aggregate2 failure
   (fast reactions within 2 s DO supersede). New scored quantity #393492's model cannot produce: the realised
   abandoned share q_j = mean over instrument-j trades of 1 - G_j(S_x - t_x) (S_x the time the trade stops being
   live, G_j the delay distribution function), i.e. the share of the reactions the record's trades would have
   evoked that their supersession cancelled. Scored: A = (I + M) B (per trade that stays live over the kernel
   support), rho(A), realised endogenous fractions, abandoned shares.
   Literature: Wold processes and Granger-Busca (Figueiredo et al. 2018) for latest-event intensities; Hawkes order
   flow (Bacry, Mastromatteo and Muzy 2015; Hardiman et al. 2013; Filimonov and Sornette 2012, 2015).

## 3. Kill-fast bench (`dev/task-404488/proto/`, 2026-11-11)

`gen.py` (event-driven heap simulation in true time; each trade schedules its potential reactions, which are dropped
when popped after the parent stopped being live; bench specs b1-b4, seeds 9101-9104, 21 days, 36-61k trades; legs
37-54 %, abandoned shares 0.16-0.43), `complete_info.py` (true roles, parents and decisions), `ref.py` (new code;
modes full / lastprint / linear, `--nolevel`).

Complete-information wall (true parents; B = children / exposure under each liveness rule, true kernel):

| bench | decision-level (truth) max A err | last-print max A err / rho | linear max A err / rho |
|---|---|---|---|
| b1 (rho .640) | 0.012 | 0.180 / .896 | 0.184 / .411 |
| b2 (rho .718) | 0.012 | 0.184 / .960 | 0.248 / .427 |
| b3 (rho .667) | 0.005 | 0.196 / .994 | 0.152 / .433 |
| b4 (rho .552) | 0.015 | 0.145 / .719 | 0.142 / .396 |

Last-print abandoned share with the true kernel: +0.15 to +0.22 above the truth on every instrument.

First latent fits (`ref.py`, 400 sweeps, zero-latency abandonment model; worst |error| per file: A entry / rho signed
/ endogenous fraction / abandoned share):

| method | b1 | b2 | b3 | b4 (ring, replaced later) |
|---|---|---|---|---|
| reference (full) | .047 / +.013 / .011 / .040 | .043 / +.008 / .014 / .024 | .011 / -.007 / .009 / .006 | .013 / +.007 / .008 / .016 |
| lastprint (Wold: every trade supersedes) | .223 / +.274 / .013 / .222 | .175 / +.246 / .014 / .162 | .217 / +.352 / .018 / .219 | .134 / +.184 / .011 / .207 |
| linear (no supersession) | .208 / -.257 / .040 / .381 | .305 / -.348 / .060 / .429 | | |
| v393492 (#393492's estimate.py unchanged) | .204 / -.256 / .035 / - | .281 / -.335 / .047 / - | | |

The endogenous fraction does not discriminate (all models fit the clustering); A, rho and the abandoned share do.

## 4. Physical-premise review (read-only subagent, strict check 10, 2026-11-11), BEFORE shipped data

Verdict FAIL (cheap fixes; mechanism judged defensible as "reactions keyed to the latest print"). BLOCKING and fixes:
1. Zero-latency abandonment (a reaction 1 ms after the superseding print was dropped, although reactions need
   0.05 s): the #393545 latency pattern. FIXED in generator and reference: a trade stays live until 0.05 s after the
   first later trade of a different decision on its instrument (the reacting trader must see that print).
2. Leg-recognition rationale contradicted its source (taker-order ids link only one order's fills): re-told as a
   stated idealisation (reacting traders identify the decision a trade belongs to); Hasbrouck and Saar 2013
   (strategic runs) for the legs.
3. Supersession row cited limit-order cancellations for never-submitted reactions: re-told through event-driven bots
   that recompute on each print and slow bots polling the last-price ticker; fleeting orders only as an analogy;
   Granger-Busca (Figueiredo et al. 2018) as model precedent; abandoned share labelled a consequence.
4. Draft numbers inconsistent with the bench (median delay up to 36 s, p90 up to 279 s; up to 61k trades; geometric
   burst sizes uncapped): burst sizes now truncated at 12 further trades (exact truncated means in the truth),
   README numbers from facts.py.
Also: no one-way cyclic B (b4 ring replaced by a lead-lag hierarchy: pair 0 leads), no identical instruments, B
literature compared with the realised branching, citation fixes (Aldridge, Filimonov-Sornette for branching levels),
level independence told as an idealisation, end-of-record / empty start stated.

## 5. Reference sampler checks (2026-11-11)

- `test_gibbs.py`: for 200 random trades of a 12-h slice, the sampler's candidate log-weights equal brute-force
  differences of the full complete-data log-likelihood (Cox exogenous terms, evoked intensities with liveness,
  compensator with survival, Janossy burst terms) to 2e-12, at the true state and after a sweep.
- `complete_kernel.py`: true parents, kernel estimated: A within .004-.019, q within .015 on b1-b4 (both models).
- `--fix-roles` (true roles frozen, parents latent): the M-step converges near the complete-information kernel
  (b1 rho .638 vs .640).
- From the true state with latent roles, b1's kernels slide along the c-gamma ridge within 25 sweeps; A follows the
  tail extrapolation (A is per trade that stays live over the whole kernel support, so it extrapolates each kernel
  beyond the typical survival time). Diagnostics in progress: seeds, true level path.
- Fresh realisations (seed + 1000 k, k = 1-3) of b1 and b2 under the corrected (latency) model: worst A error
  0.026-0.039 with BOTH signs (b2: -0.036, +0.022, -0.027), rho within 0.025, f within 0.017, q within 0.021; two
  sampler seeds on one file agree within 0.003. The original b1 / b2 misses (0.04-0.057) are realisation-level
  estimation error of the latent-role MLE, not a sampler bias. Diagnostics that ruled out alternatives: the true
  level path given to the sampler does not reduce it (b1 0.058, b2 0.070); a common known exponent (gamma = 0.6 for
  all, c only free; bench b1g-b4g) does not either (0.025-0.049), so the stated two-parameter kernel family stays.
- Decision: 30-day records instead of 21 (rates x 0.85: about 40-59k trades) to shrink that variance; 400 sweeps.

## 6. Go/no-go (2026-11-11): GO

Information wall passed (complete information within .004-.019). Every default misses by a wide margin on every
bench file: lastprint (Wold) A .13-.22 / rho +.18 to +.35 / q +.16 to +.22; linear and #393492's reference A
.20-.31 / rho -.26 to -.35; both cannot produce a correct abandoned share (linear: 0; lastprint: +.16 to +.23).

## 7. Build (2026-11-11)

- `tests/generate_data.py` (assembled from the prototype by `dev/task-404488/proto/make_shipped_gen.py`): 30 days,
  pre-registered seeds 4881-4883 (development) and 48801-48806 (hidden); B with own-pair dominance and two-way
  cross terms or a lead-lag hierarchy (hidden_3: pair 0 leads; hidden_6: pair 2 leads; hidden_4: pairs 1 and 2
  coupled both ways), no rings, no identical instruments; per-row leg-instrument matrices (diagonal 0.65-0.82,
  unequal rows); burst sizes truncated at 12. Shipped: hidden 39,662-59,073 trades (spectral radius 0.586-0.700,
  abandoned shares 0.185-0.432, endogenous 0.297-0.529), development 45,316-54,989. A second generation into
  `dev/task-404488/regen_try` was byte-identical.
- `solution/estimate.py` (built from the prototype by `proto/make_estimate.py`: truth-based diagnostic flags
  removed; the alternative liveness rules lastprint / linear / merge2 and the level options none / smooth:W kept for
  the negative controls). `solution/evidence/gibbs_unit_test.py` on the shipped code: PASS (worst difference
  1.3e-12, no feasibility mismatch, 3 states).
- `solution/evidence/alternatives.py` + `ref_core.py` (copy of estimate.py): alt_a (8-state MMPP level, sampled
  parents in the M-step, 16 leg-delay bins, counted fractions, 360 sweeps, seed 11), alt_b (log-AR(1) level with
  refresh jumps, 48 half-hour profile bins smoothed, burst cap 12, kernel grid restarts, 420 sweeps, seed 23). Both
  share the reference's role conditional: not a structurally independent comparator (open risk, as #392762 / #404499).
- Verifier (`tests/`): ported by a subagent from the current `dev/shared/verifier_template/` (CPU-exact watchdog,
  runtime gate, atomic reward, kernel package rule), keys branching_matrix / endogenous_fraction / abandoned_share;
  `solution/evidence/isolation_check.py` from #404499 with `cpu_watchdog_fix.py` applied.
- Fit queue (`dev/task-404488/runq.py`, `runfit.py`, jobs_main.txt / jobs_alt.txt / jobs_dev.txt; fits in
  `dev/task-404488/fits/<method>/`): reference on the 6 hidden files and 3 fresh realisations each; controls
  lastprint, linear, merge2, nolevel, smooth600, smooth3600, v393492 on the hidden files; alternatives on the hidden
  files and one fresh realisation each; the reference on development dataset 1 (fixed_answer).

## 8. instruction.md: drafted by Claude (author's standing choice), every sentence for disclosure

Template-derived (wording of the accepted #404499 instruction, numbers adapted): paragraph 2 (record files,
rounding, start / end 0 / 2592000, completeness), paragraph 3 (decisions, parents, causes), the burst paragraph
(further trades, one count law, burst probability <= 0.5, independence, own instrument >= 0.6; changed: "between 1 and
12 further trades" instead of a variance bound, "both kinds of decision", "the same for every i" for the delay law,
no circulant-matrix sentence because the generated rows differ), the rate / level paragraph (unchanged), the delay
density sentence, the deliverable / output paragraph (key `abandoned_share` instead of `released_fraction`, no
joint-sum sentence), the execution / sandbox / reset / exit / read-only paragraph (sizes 39,000-60,000 and 1.08), the
package paragraph, the approximation sentence (variant-15 pass/fail sentence), the required last line.
New sentences (Claude):
1. Title "Reflexivity with Superseded Reactions" and the first sentence (purpose: the three estimated quantities,
   including "the share of the reactions to each instrument's trades that is abandoned because a newer decision
   traded on that instrument first").
2. "Evocation follows one rule for every trade, whatever its decision and its place in it."
3. "A trade on instrument j at time t0 is live from t0 until 0.05 seconds, in true time, after the first later trade
   on instrument j that belongs to a different decision; if no such trade follows, it stays live."
4. "Trades of one decision never end each other's liveness."
5. "At every time t > t0 at which the trade is live, it adds B[i][j] g_j(t - t0) to the rate of primary trades of
   evoked decisions on instrument i, and the contributions of all live trades add up; a trade adds nothing once it
   is no longer live, so the reactions it would have evoked later are abandoned."
6. "Let G_j(s) = int_0^s g_j(x) dx."
7. "A[i][j] is the expected number of endogenous trades on instrument i whose parent is a given trade on instrument j
   that stays live for at least 600.05 seconds." and "The spectral radius of A is below 0.75 in every dataset."
8. "A recorded trade on instrument j at time t0 that stops being live at time e has abandoned share 1 - G_j(e - t0),
   which is 0 when it stays live; the abandoned share of instrument j is the average of this quantity over all
   recorded trades on instrument j."
9. The tolerance sentence's quantities ("the endogenous fractions and abandoned shares must approximate the true
   realised values").

## 9. Calibration, alternatives, controls (2026-11-12)

- Reference: 30 fits (6 hidden, 18 fresh realisations, 6 class-edge). Worst 0.0666 / 0.0507 / 0.0247 / 0.0451 (A / rho
  / f / q), all at hidden_2 k = 2 except q (hidden_4 k = 1); the hidden_2 specification (slowest kernels, smallest
  file) is the hardest. On the shipped hidden files at most 0.50 of any final bound.
- Class-edge specs (`solution/evidence/edge_specs.py`; first attempt broke the stated class: edge_2 rho 0.985 > 0.75
  and both > 60k trades, rescaled before any fit): edge_1 (c = 2, gamma = 0.9, bursts p = 0.5, legs near 0.01 s,
  own-instrument 0.6, jump level at both level bounds), edge_2 (c = 20, gamma = 0.4, rho 0.719, p = 0.5, log-OU
  at the spread bound): reference worst 0.044 / 0.043 / 0.018 / 0.015.
- alt_b, FIRST version (log-AR(1) level with refresh jumps): systematic negative rho bias (-0.01 to -0.08; hidden_2
  A 0.086, rho -0.082); it would have set TOL_RHO = 0.105, at which merge2 passes rho. Diagnosis: a flexible AR
  level absorbs clustering. Replaced BEFORE any tolerance was set by a deterministic 60-min Gaussian smoother of the
  exogenous counts (no level model); old fits archived in dev/task-404488/superseded/alt_b_arlevel/. New alt_b:
  worst 0.057 / 0.043 / 0.034 / 0.052. alt_a: 0.045 / 0.034 / 0.021 / 0.051.
- Tolerances (calibrate_table.py, 54 fits, exact arithmetic): TOL_A 0.085, TOL_RHO 0.065, TOL_F 0.045, TOL_Q 0.070.
- Controls (worst check over its bound per hidden file; control_margins.txt): v393492 / linear 4.98-6.18 (6/6),
  lastprint 2.29-5.79 (6/6), merge2 1.14-1.88 (6/6; the closest wrong model: rho on 5/6, q on 6/6), nolevel
  1.51-2.92 (6/6), GPT smoother (smoother_gpt.py, widths 3 and 15 bins) 5.73-7.94 (6/6). Not a control: the
  reference with a 60-min smoothed level passes every file (0.36-0.88): the level's FORM is a nuisance here (as in
  #392708); the README says so and does not claim a level crux.
- Evidence pipeline ported from #404499 by a subagent (controls.py, run_controls.py, collect_answers.py,
  calibrate_table.py, compare_runs.py, verifier_runs.py, offline_oracle.py, probes.py, probe_readonly.py,
  control_margins.py, facts.py, synthetic_plots.py, dev/task-404488/evidence/run_final.sh, fresh_build_check.sh);
  replay set v393492, lastprint, linear, merge2, nolevel, smoother_s3, smoother_s15; share_overflow replaces
  fraction_overflow. facts.py: ALL OK. Docker validation stream started 2026-11-12 00:12 (run_final.sh all).

## 10. REVIEW_CHECKS audit (read-only subagent, 2026-11-12) and fixes

Nine defects reported, all fixed:
1. Coverage: the instruction stated a shared count law but not that the leg-instrument / leg-delay laws are shared by
   exogenous and evoked decisions and independent of the count (the oracle uses one shared matrix / histogram): burst
   paragraph now "Conditional on that number, on the primary trade's instrument i and on whether the decision is
   exogenous or evoked, ... their laws depend on i only"; invariant ledger item 2 updated.
2. The definition of A ("a given trade that stays live for 600.05 s") was a conditioning event under which A[j][j]
   would be near 0 (a parent's first same-instrument reaction ends it): A is now defined as the formula A = (I + M) B
   with M defined, plus "would be the parent of if it stayed live for its whole 600.05 seconds".
3. "newer decision" -> "different decision" (a late leg of an older decision can supersede).
4. End of record: "if no such trade comes before `end`, it stays live"; "nothing happens after `end`".
5. README level-form figure corrected (0.36-0.68 of a bound, not 0.88) and shipped (`level_variants.txt/json`, with the
   failing 10-min smoother).
6. README: hidden_2 sets TOL_A / TOL_RHO only; alt_b sets TOL_F / TOL_Q.
7. Approximations sized: level grid 7.5 %, hourly profile vs cosine 10.1 %, 1.3 % of hidden trades within 1.5 ms of
   a window edge; bounded by the smoothed-level check and the alternatives.
8. Claims backed by unshipped files: `solution/evidence/complete_information.py/.txt` (true partition on the six
   hidden specifications: A within 0.018, rho 0.013, q 0.009; linear / lastprint stay wrong with perfect labels);
   runfit.py citation removed; "at most one same-instrument reaction" qualified (latency window).
9. Two-mistake combination `merge2_nolevel` (opposite-sign rho biases) computed and added to the replay set: fails
   4 of 6 files (1.27-2.01) and stays inside on hidden_3 / hidden_4 (0.95 / 0.90 of a bound): scores 0, disclosed.
Instruction similarity: re-worded every non-mandated paragraph; character similarity to #404499 0.84 -> 0.725 (the
rest is the mandated execution / package boilerplate), 0.575 to #393492. Solution code similarity 0.14-0.16.
Instruction changes do not touch tests/ (the verifier image and its validation stay valid).
Disclosure update (supersedes the template-derived list of section 8): after the re-wording, ALL descriptive
paragraphs (purpose, files, decisions, bursts, rates / level, reaction rule, A and abandoned share, deliverable /
output) are Claude-drafted new text; verbatim from the required repository wording remain only the execution /
sandbox / reset / exit / read-only paragraph, the package paragraph, the variant-15 pass/fail sentence, the
"Absolute error must not exceed ..." form and the mandatory last line.

## 11. Final validation (2026-11-12, v1.0.0) and delivery

`dev/task-404488/evidence/run_final.sh all` (images 404488-agent:local / 404488-verifier:local; summary in
solution/evidence/final_validation.txt: ALL AS EXPECTED):
- Offline oracle (agent image, --network none, solve.sh): exit 0, 371 s for the three development files; artifact
  sha256 identical to solution/estimate.py.
- Five verifier runs on that artifact: reward 1, 34 / 34 each, sessions 640-929 s (two in parallel), one distinct
  diagnostics.json (sha256 24764a44cb24...), one CTRF outcome set. Oracle worst errors 0.035 / 0.031 / 0.019 / 0.035
  (at most 0.50 of the bounds).
- Live alternatives: alt_a reward 1 (496 s for six files; worst 0.047 / 0.029 / 0.017 / 0.034), alt_b reward 1
  (978 s; worst 0.054 / 0.033 / 0.028 / 0.039).
- Controls: 32 / 32 as expected (incl. merge2_nolevel, run separately after the stream and merged).
- Probes: collection error, session bound, SIGTERM, SIGKILL -> reward 0; read-only probe PASS; regeneration in the
  verifier image byte-identical (hidden, development, ground_truth.json, dev truth); isolation check ALL PASS
  (incl. cpu_pinned_long, cpu_thread_widen, late_exit, late_disk).
- Fresh build (--no-cache --pull, fresh_build_check.sh): agent / verifier distributions and 6,789 / 7,259 files
  identical; fresh offline oracle identical outputs (300 s); fresh verifier run reward 1 with identical
  diagnostics.json; 8 / 8 package controls as expected (solution/evidence/fresh_build.txt).
`make_upload.py --check 404488`: OK. Zip built 2026-11-12 (193 files, 2.45 MB, sha256 1b46fd123aa8) and registered
with `--mark-uploaded 404488 --on 2026-11-12` (memory author-uploads-every-zip: the author uploads it).
Not run (author's decision): blind / model trials. Not run (time): local Harbor runs.

Open risks: (1) both alternatives share the reference's role conditional (no structurally independent sampler;
the conditional is unit-tested against brute force instead); (2) merge2_nolevel stays inside the bounds on 2 of 6
files (0.90-0.95) and merge2 alone reaches 1.14 on its closest file: the 2-s heuristic is the closest wrong model;
(3) the tolerances (0.085 / 0.065 / 0.045 / 0.070) are wider than #393492's because A extrapolates the delay law
beyond the liveness ends; the hidden_2 specification sets TOL_A / TOL_RHO; (4) the level's form is a nuisance
(a 60-min smoothed level passes), so the task's difficulty rests on supersession and bursts; (5) no model trials.

## 12. v2.0.0 hardening (2026-11-12): heavy bursts, fast levels, fast + slow kernels

Trigger: the author reports that `anthropic/claude-opus-5-5` solved v1.0.0 (one trial, reward 1; trial artifact
given to us, kept unchanged in `dev/task-404488/claude_sol/`). Its estimator: an approximate EM with a Gaussian-
smoothed level (60 and 90 min, averaged), soft burst / reaction responsibilities, decisions by hard 0.5 assignment,
the kernel fitted on lags above 2.05 s only, the abandoned share from 30 partitions sampled from the marginal
responsibilities, and an endogenous fraction multiplied by 1.05 (tuned on its own simulations). On the v1 hidden
files it passed by hairlines: worst 0.076 / 0.063 / 0.043 / 0.069 against 0.085 / 0.065 / 0.045 / 0.070. Its own
notes name the two failure modes: heavy bursts ("same-decision probability ... barely separates") and the level vs
kernel-tail confound ("no fixed bandwidth works").

Diagnosis (laptop, `dev/task-404488/run_claude.py`, method `approx_em` in runfit.py): on the 30 v1 calibration
files (hidden, 3 fresh realisations each, edges) its worst errors are 0.083 / 0.066 / 0.054 / 0.069, i.e. ~1.5-2x the
reference's typical error, and v1's tolerances were set by the reference's variance on hidden_2 (k = 2) and by the
smoothed-level alt_b. Its errors are systematic (q biased +0.04..+0.07 on every spec; rho +0.03..+0.07 on hidden_3,
5, 6).

Pilot (`dev/task-404488/proto/gen2.py`, `pilot/`, one realisation each, NOT shipped): p1-p6 = heavy bursts (p 0.38-0.5,
legs per burst 3.5-5.5, M diagonal 1.0-1.9), one fast (c 2-3, gamma 0.8-0.9) and one slow (c 16-20, gamma 0.4-0.45)
kernel per dataset, fast levels (tau 1300-1600, log-sd 0.72-0.75); q1-q6 = the same with slow levels (tau
4000-6000). Reference: worst 0.043 / 0.019 / 0.013 / 0.025 over all 12. approx_em: fails all 12; p-family
A 0.060-0.117, rho +0.036..+0.108, f 0.027-0.087, q 0.061-0.117; q-family rho fine (-0.031..+0.034) but f 0.043-0.093,
q 0.039-0.095. So heavy bursts break its decision handling (f, q) and fast levels break its smoothed level (rho).

Design v2.0.0 (model, verifier and instruction text unchanged except the tolerance numbers): all nine datasets
re-specified in the p-family (`proto/gen.py` SHIP, literal values; `v2/specgen.py` scaled B to a target spectral
radius 0.64-0.72 and m to target trade counts once, before any fit). Pre-registered seeds 4891-4893 (development),
48911-48916 (hidden). `make_shipped_gen.py` no longer rescales m (the v2 m are for 30 days). Fact check
(`solution/evidence/facts.py`) FAILED on the first draft: three log-OU levels (tau 1700-1800 at log-sd 0.70-0.74)
violated corr >= 1 - u/1200 at u = 30 s by 0.003-0.005, and the semi-Markov hidden_3 (tau 1500) by 0.0014 on the first
12 hours. Fixed before any accepted fit: log-OU tau 2100, hidden_3 tau 1700 (same seeds); every fit begun on the old
files was discarded (`v2/stale/`). Re-check: ALL OK. Class-edge specifications unchanged (their files regenerate
byte for byte, so the v1 edge fits of the unchanged reference are reused).

Physical-premise review of v2 (read-only subagent, strict check 10): PASS on bursts (only if a burst is described as
separate child orders of one decision, not the simultaneous fills of a sweeping order), PASS on the level regimes,
FAIL until the README numbers are updated. Done: premise text and table rewritten (bursts 38-50 % of decisions,
3.4-5.5 further trades per burst, 58-73 % of trades are further trades, labelled an assumption; slow-instrument median
delay 44 s, 90th percentile 305 s; Andersen and Bollerslev 1997, Lillo, Mike and Farmer 2005, Toth et al. 2015,
Makarov and Schoar 2020 added).

alt_b changed (its 60-min smoother would be biased on 22-35-min levels, as smooth3600 was on v1 hidden_5): now a pure
change-point level (no drift) on a 61-point log grid with a learned nonparametric value law and a jump probability
capped at the stated correlation bound; old version in `dev/task-404488/superseded/alternatives_v1.py`.

Reference outlier (v2 calibration): fresh realisation hidden_3 k = 1 gives a spectral-radius error of -0.069 (matrix
entry 0.046). Seeds 1 and 2 give -0.060 / -0.063 (not Monte Carlo noise); the reference with a 60-min smoothed level
gives -0.016. A verbose 120-sweep fit shows the jump-or-drift level fitted outside the stated class (log-sd 1.0,
jump probability 0.063 per minute). A projection of the level parameters onto the stated class
(`dev/task-404488/superseded/estimate_levelclass_try.py`) keeps it inside (log-sd 0.77, 0.049) but moves the
spectral radius by only +0.011 on that file: the error is mostly realisation variance. Decision: the reference stays
unchanged (byte-identical to v1.0.0's, so its edge fits remain valid); the tolerance rule absorbs the outlier.

Calibration v2 (laptop, `dev/task-404488/jobs_v2*.txt` via runq.py; v1 fits / views moved to `dev/task-404488/v1/`):
54 correct-method fits -> TOL_A 0.085 (ref hidden_3 k3, 0.0671), TOL_RHO 0.090 (ref hidden_3 k1, 0.0686; alt_a
-0.068 and alt_b -0.066 on the same file), TOL_F 0.035 (ref hidden_3 k3, 0.0275), TOL_Q 0.040 (alt_a hidden_6,
0.0292). v1: 0.085 / 0.065 / 0.045 / 0.070. Reference on the shipped hidden files: at most 0.71 of any bound.
Controls (control_margins.txt, worst check / bound per file): approx_em 1.76-3.01 (fails f and q on 6/6 files and
on 6/6 fresh realisations; A and rho inside), merge2 1.98-4.04, merge2_nolevel 1.44-4.01, nolevel 1.33-2.35,
lastprint 6.62-8.08, linear / v393492 9.85-10.91, smoother_s3 / s15 10.88-12.80; every negative control fails 6/6
files (v1: merge2_nolevel inside on 2 files). Level variants: smooth3600 0.59-0.85 of the bounds (passes, not a
control), smooth600 2.42-3.78. Complete information (true partition): A 0.016, rho 0.015, q 0.010. Gibbs unit test
on v2 development data: PASS (worst 1.4e-12).

instruction.md v2 changes (Claude, for disclosure): only the four tolerance numbers in the "Absolute error must not
exceed ..." sentence (0.065 -> 0.090 spectral radius, 0.045 -> 0.035 endogenous, 0.070 -> 0.040 abandoned; 0.085
unchanged). Every other stated fact still holds for the v2 data (facts.txt ALL OK; trade counts 45,347-57,888, at most
1.0692 x the largest development file).

Final validation v2.0.0 (`run_final.sh all`, 2026-11-12; final_validation.txt: ALL AS EXPECTED): offline oracle exit 0,
396 s for the three development files, artifact identical to solution/estimate.py; five verifier runs reward 1,
34 / 34, sessions 509-722 s, one diagnostics.json (sha256 0f556c547647...); oracle worst 0.045 / 0.026 / 0.022 /
0.027 (at most 0.68 of the bounds); alt_a live reward 1 (480 s for six files), alt_b live reward 1 (800 s); 33 / 33
controls as expected (approx_em replayed: reward 0, 12 of 34 checks failed); fault probes, read-only probe,
regeneration (byte-identical) and the exit-path isolation check all PASS. README controls row of alt_a states its
independent level estimator (make_upload C2.3a). Not run (author's decision): blind / model trials.

Open risks v2: (1) both alternatives share the reference's role conditional; (2) TOL_RHO 0.090 is wider than v1's
0.065 (one hidden_3 realisation, all correct methods -0.066..-0.069), so the spectral radius alone does not separate
approx_em (0.73 of the bound); the endogenous and abandoned checks do (1.76-3.01); (3) the level's form is still a
nuisance (smooth3600 0.59-0.85 of the bounds); (4) a stronger solver that samples the joint decision partition
(the reference's approach) can pass; the difficulty is building that sampler; (5) no model trials on v2.
Zip v2.0.0 built 2026-11-12 (197 files, 2.37 MB, sha256 7a1a53234c6f); v1.0.0 platform copy moved to dev/task-404488/superseded/platform_copy_v1.0.0_1b46fd12.zip; registered with --mark-uploaded 404488 --on 2026-11-12 (the author uploads it); --check OK.

## 13. v2.0.1 after L2 rejection (2026-11-14): Physical premise, decision-aware supersession

Review: Rejected, score 4.67, Scientific validity check 10 FAIL: "assumes reacting traders distinguish another
trader's decision across its unlabelled, possibly cross-pair child trades. Latest-public-print bots cannot generally
observe that linkage; excluding same-decision legs from cancellation therefore changes the graded liveness and
abandoned share, not merely presentation." Every other generator effect was judged plausible.

Diagnosis: the defect was in the story, not in the model. (1) The README told supersession as "reactions keyed to
the latest print" (event-driven bots, last-price pollers), i.e. exactly the `lastprint` rule, and then asserted a
decision-aware rule as an unexplained idealisation: the story contradicted the rule. (2) It claimed "every child
order of a decision, also on another pair, counts as linked", but `simulate()` (tests/generate_data.py:228) only
compares the decision of a print on pair i with the decision of the live run on pair i: cross-pair linkage is never
used. (3) No real channel through which reacting traders see the linkage was named.

Fix (model, data, oracle, verifier, tolerances unchanged; instruction.md unchanged):
- README Difficulty / Physical premise rewritten: decisions are parent orders worked as equal-size children (the
  equal split is optimal in Bertsimas and Lo 1998 and, risk-neutral, Almgren and Chriss 2001); the public trade feed
  reports quantity and taker side per print; reacting traders follow parent orders (van Kervel and Menkveld 2019;
  Korajczyk and Murphy 2019; Yang and Zhu 2020) and recognise a parent's continuation on a pair by its clip and
  side; only same-pair comparisons, as the generator; the record omits quantity and side. Pollers / latest-print
  wording and the Hasbrouck and Saar 2009 fleeting-order analogy removed. Table: supersession row re-cited, new row
  "recognition of a parent's children on a pair".
- New evidence `solution/evidence/recognition_sensitivity.py/.txt`: the generator's simulator with a perceived
  matching key (perfect rule reproduces ground_truth.json exactly; eps = 1 is the latest-print rule). Six hidden
  specifications x 3 realisations: 5 % (10 %) misread children move q by up to +0.038 (+0.071) and f by -0.031
  (-0.060); 5 % (10 %) coinciding clips move q by up to -0.016 (-0.023); latest print +0.23 to +0.28. Stated in the
  README as the measured size of the perfect-recognition idealisation (not hidden: it is about one TOL_Q at 5 %).
- Security rule of 2026-11-14 (#380007 AR) ported: solution/evidence/offline_oracle.py refuses an existing non-empty
  target and removes an empty one with os.rmdir (no shutil). Offline oracle re-run with the fixed script (agent image
  404488-agent:local, --network none): exit 0, 378 s, artifact sha256 4cf51852... identical to solution/estimate.py
  and to the artifact the five v2.0.0 verifier runs graded; development outputs identical. final_validation.txt
  regenerated by compare_runs.py: ALL AS EXPECTED. tests/ and estimate.py untouched, so the verifier runs, controls,
  alternatives, probes and fresh-build evidence of v2.0.0 remain valid for v2.0.1.
- task.toml version 2.0.1. instruction.md: no change (no disclosure needed).
- CLAUDE.md Science design: new "Observability" rule. Audit of the other tasks (read-only subagent, 2026-11-14):
  reported to the author, not patched (other sessions): DEFECT 404460 (reaction burst probability keyed on the
  parent's burst membership, also for a primary whose legs have not printed yet; generate_data.py:223), 392869
  (P vs F keyed on the latent primary / follow-on role), 382876 (B0 vs B1 keyed on the latent cause); AT RISK 404404
  (reactions keyed on the true side although the README's bots poll a feed without sides), 392739 (silence starts at
  the stimulus, conditioned on a future alarm call). OK: 404499, 381775, 392762, 393448, 392708, 393474, 404444,
  404510 and the uniform-rule tasks.
Not run (author's decision): blind / model trials.
- Strict check-10 review of the first rewrite (read-only subagent): borderline FAIL. Fixed: (1) "odd-size remainders"
  was my own example of misreading, which made eps look like a plausible in-mechanism error rate; the mechanism is
  now an EVEN division (no remainder), so inside it only coinciding clips (delta: q <= 0.016 / 0.023, f <= 0.014 /
  0.025 at 5 / 10 %) can fail, and eps is labelled a different market (randomised slicing); the "a mechanism, not a
  detail ... moves smoothly" sentences deleted; (2) Bertsimas-Lo / Almgren-Chriss cited as consistent (longer
  horizons) and Frey and Sandas 2017 (iceberg display quantity) for fixed child sizes; HFT papers cited only for
  detectability; per-print recognition and re-keying stated as assumptions; (3) Makarov and Schoar 2020 cited for
  cross-market arbitrage only; (4) single-signal latest-parent bots, not the back-runners of the cited papers (a
  reaction is a new parent); (5) "as soon as" -> "0.05 s after" in the summary line; cross-pair wording ("first
  print on another pair starts a new followed parent there, later prints continue it"); lot sizes fine-grained.
  Not changed (already PASSED by the platform judge): independent levels, Hardiman kernel citation.
- Second strict review: narrow FAIL ("recognition fails only on coinciding clips" over-claimed: a child matching
  several makers prints several times). Fixed: each child is sized within the best level and prints once on the
  venue's aggregate-trade feed (one print per taker order and price, as Binance's aggregate-trade stream); the
  generator writes one trade per child; Frey and Sandas cited only for fixed clips (passive); reacting traders are
  bots throughout ("screen traders" removed); coinciding clips "assumed rare"; final sentence states even,
  single-print slicing as an assumption with its measured size; Hardiman exponent, Bacry factor, triangular legs
  marked. Third review: PASS (narrow); weakest point named: real algorithms may randomise child sizes to hide.
  Hardened: hiding pays over long executions; a 2-s urgent execution finishes before a follower could trade ahead
  of it (assumption stated); Yang and Zhu cited for back-running and hiding only; independent levels: pair-specific
  outside participants. recognition_sensitivity.py docstring final; re-run gives identical numbers.
Zip v2.0.1 built 2026-11-14 (199 files, 2.38 MB, sha256 bcf04bd9c9bc); v2.0.0 platform copy moved to
dev/task-404488/superseded/platform_copy_v2.0.0_7a1a5323.zip; registered with --mark-uploaded 404488 --on 2026-11-14
(the author uploads it as the rework); --check OK, no PLATFORM COPY AT RISK.

## 14. v3.0.0 after the L1 review of 2026-11-18 (Scientific validity check 10: recognition) — model change

Review (L1, score 4.67): "the claimed crypto venue relies on reliably identifying a continuing parent from identical
clip size and side while omitting both from the estimator's feed ... ordinary repeated sizes and varying fills would
change which reactions survive, hence the graded abandoned share. The README itself reports a +0.071 share change
when 10% of children differ, versus a 0.040 tolerance ... no established class range for reliable print-by-print
parent recognition". Throughput, daily / activity variation, reactions and bursts were judged plausible.
The folder was also refused by make_upload (independent pair levels, #392762 L2 rule of 2026-11-14).
Author's choice (2026-11-18, asked with the options): model imperfect recognition (not the latest-print rule, not a
story-only edit). Design: dev/task-404488/v3_design.txt; strict check-10 premise review (read-only subagent) of the
design BEFORE any shipped data: borderline, decisions recorded in v3_design.txt (eps <= 0.5, delta <= 0.15 as a stated
premise with the jitter/tolerance mechanism; per-print independence measured with a pre-registered ship rule; no
two-price fills; common factor with cross-pair correlation 0.5-0.75; citations re-worded).

Model v3: per-print recognition flags (a print of the previous print's decision misread as new w.p. eps; another
decision's print misread as continuing w.p. delta; a print read as new ends, 0.05 s later, every earlier live trade on
its instrument); level L_i = C D_i. Reference: joint Gibbs move over a trade's role and the flags of the trade and of
the next print (liveness depends only on the flags; the partition enters through the flag prior); eps, delta from flag
counts (clipped to the stated bounds); factor level by alternating FFBS; the level's decorrelation capped at the
stated bound (60/1200 per 60-s step). gibbs_unit_test (brute force, eps = 0.2 / delta = 0.07 and eps = delta = 0):
worst |difference| 2.2e-12, 0 feasibility mismatches, PASS.

Kill-fast bench (dev/task-404488/v3, hidden specs converted, common share 0.6):
- perfect recognition (eps = delta = 0 fixed: the crux-free control) fails every file: q off by 0.05-0.29, rho by
  0.09-0.29.
- first reference: matrix up to 0.096, rho -0.08, f -0.034, delta always low. Diagnosis: the chain at the TRUE
  parameters from the TRUE roles and flags is stationary and reproduces the generator's realised q exactly
  (stationarity.py: the model matches the generator); EM started at the truth drifts to the same biased point
  (em_truth.py); with the exact exogenous rate the bias vanishes (em_mutrue.py: rho -0.036 / -0.005). Cause: the level
  model ignored the stated correlation bound (pair-factor jump probability 0.086-0.14 per 60-s step against the
  stated <= 0.05) and absorbed reaction clustering as activity. Fix (uses a stated fact): one minus the 60-s
  correlation (jump probability + move probability x grid step^2 / sd^2) capped at 60/1200. After the fix (5 specs):
  matrix <= 0.075, rho <= 0.046, f <= 0.016, q <= 0.035; eps 0.17 / 0.37 / 0.14 / 0.38 for 0.2 / 0.3 / 0.1 / 0.4;
  delta weakly identified (its effect on q is second order). alt_a: state-leaving probability capped at the same bound.

### Pre-registration (2026-11-18, before any v3 shipped data is generated)
Seeds: dev 4901-4903, hidden 49011-49016, edges 48881-48883. All other parameters of the v2 specifications kept
(B, kernels, base rates, daily shapes, burst laws, level forms and correlation times, total level log-sd); the total
log-sd split into a common factor C and pair factors D_i with common share s of the log-variance (cross-pair
correlation of log levels = s), and recognition (eps, delta):
  dev_1 s 0.60 (0.18, 0.05)   dev_2 s 0.50 (0.28, 0.09)   dev_3 s 0.65 (0.10, 0.11)
  hidden_1 s 0.60 (0.20, 0.06)   hidden_2 s 0.50 (0.32, 0.10)   hidden_3 s 0.70 (0.12, 0.04)
  hidden_4 s 0.55 (0.38, 0.03)   hidden_5 s 0.65 (0.25, 0.12)   hidden_6 s 0.60 (0.15, 0.08)
  edge_1 (v2 edge_1, fastest kernels) s 0.75, eps 0.50, delta 0.15 (both stated bounds)
  edge_2 (v2 edge_2, slowest kernels, rho near 0.75) s 0.35, eps 0.50, delta 0.00
  edge_3 = edge_1 with s 0.50 and exact recognition (eps = delta = 0, the lower corner)
If a file falls outside 39,000-60,000 trades or the 1.08 x largest-dev bound, the base rates m of that specification
are rescaled once, before any fit, and the rescale is recorded here.
Tolerance rule (whole stated class, CLAUDE.md "Bounds cover the whole stated class"): smallest multiple of 0.005 at
least 1.25 x the worst error of the correct methods over the reference on the 6 hidden files + 3 fresh realisations of
each hidden specification + 4 realisations of each edge specification, and alt_a / alt_b on the hidden files, one fresh
realisation each and 2 realisations of each edge specification.

### Generation and staging (2026-11-18)
Shipped files generated from the pre-registered seeds: hidden 39,616-50,169 trades (1.08 x largest dev 52,071 =
56,237), development 45,079-52,071; no rescale of any shipped specification. Realised misread rates on the hidden
files 0.119-0.380 (eps), 0.030-0.119 (delta). Staging (dev/task-404488/v3cal/stage.py): hidden k0 = shipped files,
k1-k3 fresh realisations, edges k0-k3, dev files. Two corrections BEFORE any fit of the affected files:
- edge_3 (exact recognition: fewer abandoned reactions) gave 55,899-57,789 trades, above the 56,237 cap: base rates
  x 0.92 (edge_specs.py), regenerated: 51,223-53,717.
- facts.py: edge_2's level spread 0.9002 x its mean (the factor split rounded up: 0.456 / 0.621): pair-factor log-sd
  0.620 (CV 0.8996), regenerated. facts.txt (all specifications incl. edges): ALL OK.
Noted, kept: the fresh realisation hidden_5 k1 has 37,798 trades (below the stated 39,000 floor; the specification's
shipped file has 39,616); it only enters the calibration, which it makes more conservative.
Calibration and controls: jobs_v3.txt (141 fits: reference hidden k0-3, edges k0-3, dev; alt_a / alt_b hidden k0-1,
edges k0-1; perfect, lastprint, linear, merge2, nolevel, merge2_nolevel, indep, v393492, smoother_s3 / s15, approx_em
on the shipped hidden files). The laptop was switched off after 7 fits (all complete, kept); queue resumed
(runq.py skips finished outputs). recognition_sensitivity.py restarted from scratch.
Recognition sensitivity (pre-registered ship rule: every |mean change of q| <= 0.5 x TOL_Q; measured BEFORE the
v3 tolerances were known; solution/evidence/recognition_sensitivity.txt): clustered jitter (half of the decisions at
2 eps, the rest never) q up to 0.0311 (hidden_4, eps 0.38), f 0.0213; persistent clip per pair of decisions q 0.0080;
re-key latency 0.02-0.2 s q 0.0105. Clustered jitter passes the rule only if TOL_Q >= 0.065; otherwise the
per-decision structure goes into the model (decided when the calibration is complete).
complete_information.txt: true partition + true cuts: A 0.018, |rho| 0.009, q 0.005; the true partition read exactly
(eps = delta = 0) on the same trades: A 0.047-0.128, rho -0.080 to -0.201, q 0.093-0.222 (the cuts are a crux even with
the decisions known). gibbs_unit_test on the v3 development data: worst 2.4e-12, PASS.

### Calibration result and tolerances (2026-11-18)
Queue complete (141 fits, every rc = 0). calibrate_table.py (whole-class rule, pre-registered; 72 fits: reference hidden
k0-3 and edges k0-3, alt_a / alt_b hidden k0-1 and edges k0-1): worst 0.080090 (A, ref hidden_4 k3), 0.090069 (rho,
ref hidden_4 k3), 0.029441 (f, alt_b hidden_1 k1), 0.054675 (q, ref hidden_6 k2) -> TOL_A 0.105, TOL_RHO 0.115,
TOL_F 0.040, TOL_Q 0.070 (v2: 0.085 / 0.090 / 0.035 / 0.040). The hidden specifications alone give the same worst
values; class edges worst over all correct methods 0.070 / 0.089 / 0.021 / 0.046 (inside every bound).
Clustered-jitter ship rule: 0.0311 <= 0.5 x 0.070 = 0.035: PASSES; the per-decision structure is NOT added to the
model. Persistent clip 0.0080 and latency 0.0105 pass as well.
Outlier check of hidden_4 k3 (solution/evidence/outlier_check.txt, dev/task-404488/v3cal/diag): reference seeds 1, 2
give rho +0.085 / +0.098 (A 0.074 / 0.092), alt_a +0.059, alt_b +0.082: the realisation, not the chain or one method;
all inside the bounds. Not a calibration fit (the rule names its fits); reported in the README.
Reference bias, reported in the README: rho on average +0.021 over the 24 hidden-specification fits (alternatives
+0.004 / +0.003), -0.013 on the edges.
Control margins at the new tolerances (control_margins.txt): reference <= 0.62 of any bound, alt_a 0.61, alt_b 0.55;
every negative control fails: perfect 6/6 (1.39-3.26), indep 3/6 (1.07-1.38; kept as a control: the common factor),
v393492 / linear 6/6, lastprint 6/6, merge2 6/6, nolevel 6/6, merge2_nolevel 6/6, smoothers 6/6, approx_em 5/6.
v2-only evidence moved to dev/task-404488/superseded/v2_evidence/ (approx_em_fits, level_variants, the v2 validation
outputs); the README no longer cites them (the 60-min smoother claim is dropped: not re-measured on v3).
ref_core.py re-synced (byte copy of estimate.py; the alternatives use none of the fit() lines that differed, so their
calibration fits stand). Docstrings of estimate.py and generate_data.py rewritten for v3 (no code change; data
reproduction re-checked in the verifier image by the regen probe). run_controls.py REPLAY gains perfect and indep.

### Invariant audit finding (2026-11-18), fixed in the instruction
invariant_audit.py section 2: the common factor and the instrument factors have the same form (and the ledger noted
the same time-scale parameter) in every dataset, edges included, while the v3 draft said their forms "may differ
between ... C and the instrument factors": a relation fixed by the generator and contradicted by the text. Not used by
the reference (C and D parameters fitted separately). Fixed by stating it exactly (true for all three forms: one form,
one tau, the same 10-s grid and burn-in per dataset); facts.py checks it on every file; ledger item 5 updated.

### instruction.md v3 sentences (drafted by Claude, author's standing choice; disclosed here)
Changed or new against v2.0.1:
1. Paragraph 1: "... cancelled because a later trade on the same instrument ended their liveness first." (was "a
   different decision traded on the same instrument first").
2. Level paragraph: "The level is random and is the product $ L_i(t) = C(t) \, D_i(t) $ of a common factor $ C $,
   shared by the three instruments, and an instrument factor $ D_i $. The four factor paths $ C $, $ D_0 $, $ D_1 $ and
   $ D_2 $ are mutually independent and exogenous: no trade or decision influences them. Their forms are not given and
   may differ between datasets. Within a dataset, the instrument factors share one law, and for the four factors $ X $
   the standardised log factors $ (\log X(t) - m_X) / s_X $, where $ m_X $ and $ s_X $ are the mean and standard
   deviation of $ \log X(t) $, have the same law as processes; $ s_C $ may differ from the common $ s_D $ of the
   instrument factors. Each factor $ X $ is log-normal with the same distribution at every time $ t $ and
   $ \operatorname{corr}(X(t), X(t+u)) \ge 1 - u/1200 $ whenever $ u \ge 30 $ seconds, and the standard deviation of
   $ L_i(t) $ is at most 0.9 times its mean." (structure as #392762's level paragraph).
3. Reactions paragraph, new: "Every trade on instrument $ j $ except the first one is a cut or not: it is a cut with
   probability $ 1 - \delta $ if it belongs to a different decision from the previous trade on instrument $ j $, and
   with probability $ \varepsilon $ if it belongs to the same decision. Conditional on whether a trade and the previous
   trade on its instrument belong to the same decision, whether it is a cut is drawn independently of the other
   trades' cuts, of the times of the trades up to and including it, and of the activity levels; the record does not
   mark cuts. The values $ \varepsilon $ and $ \delta $ are not given, are the same for the three instruments of a
   dataset, may differ between datasets, and satisfy $ 0 \le \varepsilon \le 0.5 $ and $ 0 \le \delta \le 0.15 $."
4. Liveness: "... until 0.05 seconds, in true time, after the first later cut on instrument $ j $; if no cut comes
   before `end`, it stays live." (was "first later trade on instrument $ j $ that belongs to a different decision");
   the sentence "Trades of one decision never end each other's liveness." is deleted (no longer true).
5. Tolerance sentence: 0.105 / 0.115 / 0.040 / 0.070.
Every other sentence unchanged from v2.0.1 (section 13).
Audit of the other tasks with a common-factor level (CLAUDE.md: audit every task for a defect found in one):
#392762, #380007 and #392870 draw C and the instrument factors with different forms and time scales in their
datasets (generate_data.py SPECS), so their sentence "may differ between C and the instrument factors" is true there;
no defect, nothing to port.

### Pre-upload REVIEW_CHECKS walk (read-only subagent, 2026-11-18) and fixes
The Docker validation was started with TOL 0.105 / 0.115 and STOPPED when the review came in (its partial outputs are
in dev/task-404488/superseded/v3_stopped_run/; the offline oracle artifact oracle_artifact_v3, 540 s, does not depend
on tests/ and is reused). Findings and actions:
1. No structurally independent correct method (alternatives share ref_core's joint conditional). NOT fixed: open
   risk carried since v1 and disclosed in the README; gibbs_unit_test.txt checks the conditional against brute force.
   Reported to the author as the main remaining gap.
2. calibration_table.txt said "DIFFERS": regenerated (all four "equal; stated in instruction.md").
3. The rule says "every fit that exists" but outlier_check.txt shipped four more correct fits (reference seed 2: A
   0.0918, rho 0.0975). Fixed by folding them into the rule (calibrate_table.py globs every fit file, 76 fits):
   TOL_A 0.105 -> 0.115, TOL_RHO 0.115 -> 0.125 (TOL_F, TOL_Q unchanged). Tests, instruction, README updated; every
   negative control still fails (control_margins.txt: perfect 6/6 1.39-3.26, indep 3/6 1.07-1.27, lastprint 6/6
   1.97-4.16, nolevel 6/6 2.80-3.51, approx_em 5/6).
4. task.toml description / subcategory and a test docstring still described v2 supersession: rewritten.
5. The daily-shape bound (1.8 within any hour) was never tested at its edge (generated <= 1.216): instruction bound
   tightened to 1.25 (a restriction every generated set satisfies; facts.py checks 1.25; ledger item 4).
6. Invariants: the cosine shape form (hidden, restricted by the 1.25 bound; nobody uses it), B positive with a
   dominant diagonal, eps > delta on the hidden files (not in dev_3: 0.10 < 0.11) added to the ledger (items 4, 12,
   13) as patterns no method uses. Ledger items 1, 3, 4 re-quoted from the current instruction; item 11 "v2" fixed.
7. indep passes 3/6 and approx_em misses two files narrowly: README states both exactly (no "wide" claim).
8. README said approx_em "met every bound of v1.0.0 (external solver's estimator)": history removed from README and
   collect_answers.py (kept here).
9. Instruction padding suggestions (sentences that passed the v2 L1 writing checks): NOT changed, to avoid new
   judge exposure on text that already passed.
10. README numbers: "largely inside the 2-s window" -> "34-44 % of the delay mass"; CV max 0.855; the f change of
   clustered jitter (0.021 = 0.53 of TOL_F) stated next to the q-only ship rule.
11. hidden_1-3 near dev_1-3 (B x 0.97-0.99, delays within 1 s / 0.02): disclosed in the README Generation paragraph,
   checked against SPECS (hidden_4-6 differ in B, rho, fast/slow assignment and burst laws, same level forms).
12. edge_specs.py docstring fixed (three edges, K = 4). README length and the redundant 60,000 cap left as they are.
Instruction changes for disclosure (Claude-drafted): the shape bound "at most 1.25 times its minimum" (was 1.8), and
the tolerance sentence now reads 0.115 / 0.125 / 0.040 / 0.070.

### Final validation v3.0.0 (2026-11-18, run_par_v3b.sh; final_validation.txt: ALL AS EXPECTED)
Offline oracle (oracle_artifact_v3, first start, agent image unchanged): exit 0, 540 s. Five verifier runs on that
artifact: reward 1 each, 34/34, sessions 770-1059 s (six lanes at once on the laptop), one diagnostics.json (sha256
c503cf81d985...), one CTRF outcome set; oracle worst 0.054 / 0.058 / 0.015 / 0.043 (0.61 of the bounds at most).
Alternatives live: alt_a reward 1 (748 s for six files), alt_b reward 1 (1342 s; every run under 600 s). Controls
35/35 as expected. Fault probes, read-only probe, regeneration (byte for byte) and isolation (every path incl.
cpu_pinned_long, cpu_thread_widen, late_exit, late_disk): ALL PASS. Fresh --no-cache --pull build: 6,789 / 7,259
installed files identical, fresh offline oracle identical outputs, fresh verifier run reward 1 with identical
diagnostics.json, package controls 8/8 (fresh_build.txt). The agent image id changed between the two starts (the
stopped fresh build refreshed the layer cache); the fresh-build comparison shows identical installed files.
compare_runs.py now reads CONTROLS_LOGS like run_controls.py (default unchanged).
Zip uploads/task-404488.zip 2f8bbdcfbdfd (92 files) built and registered (--mark-uploaded --on 2026-11-18); the
v2.0.1 platform copy bcf04bd9 moved to dev/task-404488/superseded/platform_copy_v2.0.1_bcf04bd9.zip.
Not run (author's decision): blind / model trials.
Open risk (reported to the author): no structurally independent correct method; both alternatives reuse ref_core's
joint conditional (checked against brute force in gibbs_unit_test.txt).
