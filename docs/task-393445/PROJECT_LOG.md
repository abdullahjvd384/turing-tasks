# Task #393445 — salience-latency-cascades (PROJECT_LOG)

New slot (no earlier content under this id on 2026-11-10).

## 1. Brief (2026-11-10)

Author's brief: study #393474 (call-salience-dispersion), build a new task closely related to it that the platform's
duplicate check (instruction / solution-code similarity, as in the old #392708 refusal against #393534) does not flag:
a scientifically distinct problem, data and solution, not reworded text. One-hour session; no model trials (credits
ended). Author's choices (2026-11-10): scope = design + code this session, calibration and evidence later; new crux =
"salience speeds replies"; #393445 is a SEPARATE task from #404488 (paired-salience-cascades, also derived from
#393474), so it must differ from both.
instruction.md: drafted by Claude (author's standing choice, memory `claude-drafts-instructions`); every sentence is
disclosed (section 5).

Session start: `make_upload.py --check all` run; refusals / PLATFORM COPY AT RISK belong to other tasks (381774,
381775, 392739, 392762, 393474, 393492, 393534, 393540, 394683, 404444) and were reported to the author, not touched.

## 2. Design

What is kept from #393474: three calling species, linear Hawkes replies with a truncated Lomax delay, unlabelled
co-evoked calls 0.01-2 s after a spontaneous call, an unrecorded per-call salience (mean 1, law unstated, support
[0, 8]) multiplying the number of replies.

What is new (the crux): the salience also sets the SPEED of the replies (Pieron's law: reaction time falls as a power
of stimulus intensity). Delay density of a reply to a call with salience nu: Lomax with scale c_j nu^(-beta), tail
gamma_j, truncated at 600 s; one latency exponent beta in [0, 1] per dataset. Scored: A (abs), spectral radius (abs),
Var(nu) (relative), beta (abs). Response fractions are no longer an output.

What is removed: #393474's hidden activity level (its weak crux: hourblocks failed by only 1.03x). Spontaneous calls
are a Poisson process with an unknown hour-of-day rate. Saves runtime for the extra salience-delay coupling.

Why it is a crux / traps:
1. Default attractor: delays independent of the evoking call (every Hawkes text; #393474's reference). With beta > 0
   the pooled kernel is a scale mixture, and an estimator ignoring the coupling reports beta = 0 (fails at
   |beta| > TOL_B on five of six hidden files; hidden_5 has beta = 0 so hard-coding coupling fails too).
2. Salient calls' replies are fast (scale c / nu^beta, down to ~0.4 s at nu = 8, beta = 0.9) and fall into the co-evoked
   window: co-evoked bursts mimic fast replies of salient calls and vice versa.
3. Identification only through latent sibling structure: calls with many replies have short reply delays; the parent
   is not recorded.
4. Slow mixing of the salience (inherited): from a Poisson-like start the chain needs hundreds of sweeps.

Identifiability restriction added: given nu > 0, sd(ln nu) >= 0.5. With a single positive salience value (two-point
law {0, 1/p}), every replying call has the same nu and c_j and beta trade off exactly (c_j nu^-beta is all that is
seen); the two-point law of #393474 is therefore not used. Other stated restrictions: Var(nu) in [1, 3],
E nu^4 <= 8 (E nu^2)^2, column sums of A >= 0.35, 2 <= c_j <= 20, 0.7 <= gamma_j <= 1.5, hourly rate ratio <= 1.8 within
any hour. Generated values (2026-11-10): Var 1.207-2.275, kurtosis ratio 4.95-6.68, sdlog+ 0.62-3.42, column sums >= 0.40
(hidden_4 raised from 0.35 to 0.40 for margin), within-hour ratio <= 1.704, c 3-16, gamma 0.82-1.35, beta 0-0.9.
To check later (class edge, memory `stated-class-edge-identifiability`): sdlog+ = 0.5 with Var = 1, and beta near 1
with large c.

Specifications (tests/generate_data.py, seeds 44501-44503 dev, 44511-44516 hidden): salience forms scaled beta,
truncated log-normal, finite atoms ({0, 1, 4}, {0, 0.5, 2, 5}); beta dev 0.5 / 0.3 / 0.8, hidden 0.6 / 0.2 / 0.9 / 0.4 /
0.0 / 0.7. Call counts (pre-fix realisation): dev 54.4k-65.8k, hidden 47.4k-67.5k.

## 3. Reference (solution/estimate.py, written new, not adapted from #393474's code)

Monte Carlo EM with an UNCOLLAPSED data-augmentation Gibbs sampler (#393474 integrates the salience out): per sweep,
causes resampled in time order given the sampled saliences (Janossy ratios for bursts); every salience resampled on a
grid (0 plus 48 log-spaced points on [0.05, 10]) given its replies' count, delays under its own scaled kernel and its
censored exposure (calls without replies and a full window share one cached posterior per species); M-step: law =
average grid posterior, A = reply counts / posterior-mean exposure, (c, gamma, beta) jointly by L-BFGS-B with an
analytic gradient (checked against finite differences: max diff 2.5e-6), burst laws and hourly rates. 500 sweeps,
second-half average, 540-s guard. Speed: ~0.6 s / sweep on dev_1 (laptop, other session running).
Known approximation: the reply-delay fit ignores end-of-record truncation of replies (parents in the last 600 s of
30 days); its size is to be measured.

Smoke tests (dev_1 realisation, truth A [[.30,.10,.05],[.10,.25,.10],[.05,.15,.30]], V 1.667, beta 0.5, c [5,9,7]):
30 sweeps: A max err ~0.03, V 1.56, beta 0.83; 60 sweeps: A max err 0.015, V 1.56, beta 0.755 (c drifting up,
not converged). 500 sweeps (210 s): A max err 0.011, V 1.691 / 1.667 (+1.4 %), beta 0.449 / 0.5 (-0.051),
c [5.58, 11.06, 8.66] / [5, 9, 7], gamma [0.93, 1.21, 0.94] / [1.0, 1.2, 0.9] (c and beta trade off along the
ridge c nu^-beta). One realisation only; beta's spread across realisations decides TOL_B.

## 4. Status / next steps

- [x] 500-sweep smoke result on dev_1 (section 3): works, 210 s.
- [ ] Validate the specification on several realisations (all nine specs, --seed-offset), check beta is identified;
      if not: stronger coupling range, larger A, or more calls. Then generate the shipped files from the pre-registered
      seeds. HEAVY CPU: ask the author first (memory `heavy-cpu-ask-author`).
- [ ] Physical premise table (Pieron exponents for auditory reaction time; songbird counter-singing latencies;
      salience range) and the read-only check-10 reviewer subagent BEFORE generating shipped data.
- [ ] Calibration -> TOL_A / TOL_RHO / TOL_V / TOL_B (test_state.py constants are PROVISIONAL placeholders).
- [ ] Structurally independent comparator (alternative 1) and a second correct alternative, both live in the verifier.
- [ ] Controls: nop, constant, permuted, >= 3 exploits, isolation probes, beta=0 (crux omitted), #393474-style
      salience-only model, Poisson Hawkes, generic smoother at two widths; required verifier controls.
- [ ] README (template dev/shared/readme_example), evidence in solution/evidence (.txt).
- [ ] instruction.md from dev/task-393445/instruction_draft.md with {N_MIN}, {N_MAX}, {RATIO}, {TOL_*} filled.
- [ ] Similarity self-check against #393474 and #404488 instructions and solutions before upload.

## 5. instruction.md disclosure (drafted by Claude)

Every sentence of dev/task-393445/instruction_draft.md was drafted by Claude (2026-11-10): title; data description
(2 paragraphs); the three causes (spontaneous, co-evoked, salience, reply paragraphs and the delay-density display);
output contract; execution contract (the mandated CLAUDE.md sentences); package list; tolerance sentence and the
mandated pass/fail sentence; closing line (mandated).

## 6. Premise review, first validation and redesign (2026-11-10, 05:10-06:00)

Author freed the CPU at 05:10 ("start now"). Step 1 (36 fits, 4 workers) started on the first specification.
Check-10 review round 1 (read-only subagent, dev/task-393445/premise_table.txt revision 1): FAIL. Issues: Lomax mode
at 0 s (5-24 % of replies within 0.5 s: no latency / refractoriness, the #393545 defect); salience as loudness
contradicted by playback studies (Brumm & Ritschard 2011; Richards 1981); cosine daily pattern with night rate =
daily mean; "counter-calling" inconsistent with mean cascades of ~2 calls; Pieron exponents ~0.07-0.31 with an
intercept vs beta up to 0.9 without one; co-evoked bursts (p 0.2-0.4) too frequent for raptor passes; sound travel
time; idealisations; four citation errors (Naguib & Todt 1997 and Hall 2004 do not support the rows).
First validation results (old specification, offset 1, 5 fits, then stopped): A max err 0.008-0.015, V -7 % to 0 %,
but beta 0.567 / 0.5, 0.754 / 0.6, 0.513 / 0.3, 0.683 / 0.8, 0.418 / 0.2: errors 0.07-0.22, pulled toward the start
value 0.5 (slow mixing along the c - beta - nu ridge: the sampled saliences follow the current beta). Archived in
dev/task-393445/val/results_v1_oldspec.jsonl.

Redesign (before any shipped data exist):
- Generator: reply delay = 0.5 s + Lomax(c nu^-beta, gamma), truncated at 600 s; beta in [0, 0.5] (dev 0.35 / 0.2 /
  0.5, hidden 0.45 / 0.15 / 0.5 / 0.3 / 0.0 / 0.4); spontaneous rate constant within each clock hour (daylight
  profile, night 2 % of peak); co-evoked probability 0.06-0.15; peak rates rescaled: 46,349-58,181 calls (largest
  dev 58,181). Story: contact and alarm calls, salience = urgency (Templeton et al. 2005), call answering, several
  birds per species within ~50 m.
- Reference: the delay parameters (c, gamma, beta) are fitted by the SALIENCE-MARGINAL likelihood of the current
  reply assignment (each evoking call's salience integrated over the grid law; analytic gradient, finite-difference
  check max diff 1.6e-6); saliences are still sampled to drive the cause sweep. Grid 0 + 36 log points; delay refit
  every sweep for 40 sweeps, then every 2nd; L-BFGS-B maxiter 8 warm-started; 400 sweeps (~250 s on dev_1 alone).
  Dev_1 smoke: 100 sweeps beta 0.355 / 0.35, V 1.641 / 1.667.
- Comparator (dev/task-393445/alt/comparator.py) and verifier contract updated (latency_exponent in [0, 0.5]).
- Instruction draft and premise table revision 2 rewritten; review round 2 requested.
Step 1 restarted on the new specification (dev/task-393445/val/results.jsonl, data in the scratchpad val_data2).
Check-10 review round 2 (revision 2): PASS WITH FIXES, all wording / README items (no regeneration): instruction now
says "30 days around the summer solstice" and "at least five birds of each species"; premise table revision 3 adds
Leavesley & Magrath 2005 and Stowell, Gill & Clayton 2016, drops the unsupported calls-per-day source, and lists the
README idealisations (hourly-binned dawn rise, hard edge at the 0.5-s floor, disturbances that prompt calling follow
vocal activity, urgency drawn per call, minute-scale contagion, sound travel <= 0.15 s) and one TO DO on the shipped
files (share of same-species onsets < 0.8 s apart, by cause).

## 7. Step 1 on the revised specification (2026-11-10, 05:41-06:34)

36 fits, 4 workers, 292-440 s per fit (4 fits alongside on 4 threads). Harness bug: the beta0 control set the module
global estimate.B_BOUNDS = (0, 0) inside reused pool workers, so all 18 later reference fits (offsets 2, 3) ran with
beta held at 0 (all report beta 0.000). Moved to val/results_contaminated_k2k3.jsonl; the harness now sets the bound
on every job; rerun queued (plus hidden_2 offsets 4, 5). The 9 offset-1 reference fits ran before any control job.
Reference, offset 1 (valid): A max err 0.0049-0.0157, rho err 0.0005-0.0136, V rel -10.7 % .. +7.9 %, beta err
-0.067 .. +0.095 on eight specifications, but hidden_2 (beta 0.15) 0.334: +0.184.
Crux-omitted control (beta held at 0), offset 1: beta error = -beta_true (0.15-0.50), V rel -2.4 % .. +25.9 %
(the salience variance absorbs the latency coupling), A max err <= 0.015.

## 8. beta diagnosis and co-evoked redesign (2026-11-10, 07:07-07:30)

Rerun of offsets 2, 3 (+ hidden_2 offsets 4, 5) with the harness fixed: 29 valid reference fits. Worst A 0.0202,
rho 0.0126, V rel 15.4 %, beta 0.184 (hidden_2: +0.184, +0.119, +0.033, -0.034, +0.141; dev_2 k3 +0.145; hidden_4
k2 -0.138). Per-spec mean beta errors -0.071 .. +0.088. Archived in val/archive_v2/.
With TOL_B = 1.25 x 0.184 = 0.23 on a [0, 0.5] range a constant 0.25 nearly passes: crux too weak.
Diagnostics (val/oracle_beta.py, seed_check.py, variant_check.py):
- TRUE parents: beta within 0.03 on every tested realisation (hidden_2 k1/2/3/5 0.13-0.17, true-nu or
  salience-marginal fit): the data identify beta; the error comes from the latent reply structure.
- Other chain seeds: hidden_2 k1 0.334 / 0.342 / 0.293 and dev_2 k3 0.345 / 0.346 (systematic); hidden_4 k2 0.162 /
  0.283 (chain noise).
- hidden_2 variants (offset 1, one realisation each): no bursts 0.167, burst p 0.04 0.164 (was 0.33 with p 0.12 and
  geometric mean 2.5); higher salience variance 0.078, both 0.069.
Conclusion: co-evoked calls in the 0.5-2 s overlap with fast replies bias beta upward when bursts are frequent and
large. Change (before shipped data): burst probability 0.04-0.08 (was 0.06-0.15), burst sizes smaller (Poisson
1 + 0.7..1.0, geometric mean 1.5-1.8, uniform 1..3). Round-3 validation: 27 reference fits (offsets 1-3, all nine
specifications), val/results.jsonl, data in scratchpad val_data3.

## 9. Round 3 (lower co-evoked rates) and identifiability variants (2026-11-10, 07:27-)

Author (07:37): maximum parallelism, all cores free, stale jobs of other sessions may be cleared. Checked: no
other-session jobs (only Docker Desktop / WSL idle, kept for the verifier runs); 4 threads = 4 workers.
Round 3, first 12 fits (stopped at 07:50, the conclusion was clear): beta errors k1 dev_1 -0.154, dev_2 +0.087,
dev_3 -0.154, hidden_1 +0.043, hidden_2 +0.181, hidden_3 -0.141, hidden_4 -0.108, hidden_5 +0.020, hidden_6 +0.081;
k2 dev_1 -0.045, dev_2 +0.027, dev_3 -0.028. V rel within -18 % .. +10 %, A <= 0.017. Fewer co-evoked bursts did NOT
tighten beta: the single "fewburst" realisation of section 8 was luck. beta's realisation-to-realisation spread is
~0.12-0.15 with the latent reply structure, against 0.03 with true parents.
Pipeline prepared meanwhile (CPU-free): dev/task-393445/evidence/{control_sem.py, pool.py, controls.py,
run_controls.py, final_validation.sh, calibrate_table.py, smoother_gpt.py, probe_readonly.py}, alt/exact_variant.py,
tests/isolation_check.py (output contract adapted), estimate.estimate() helper.
Variants (val/variant2.py; hidden_2 and dev_1, offsets 1, 2): short = c x 0.4 and gamma + 0.3 (replies closer to
their parent); lowbg = spontaneous peak x 0.6 and A x 1.3 (less background per reply).
Variant results (07:55): short: hidden_2 k1 +0.177, k2 +0.086, dev_1 k1 -0.050, k2 +0.019; lowbg: hidden_2 k1 +0.169,
k2 -0.068, dev_1 k1 -0.047, k2 +0.120. No clear gain.
Start-at-truth check (val/start_check.py, reference started at the true c, gamma, beta): hidden_2 k1 0.15 -> 0.316,
dev_3 k1 0.50 -> 0.317, hidden_3 k1 0.50 -> 0.360, dev_1 k1 0.35 -> 0.213: the chain returns to the same values from
the truth, so these are the data's (observed-data likelihood's) answers, not a mixing failure. With unlabelled
replies beta is identified only to ~0.12-0.15 (true parents: 0.03). On the stated [0, 0.5] range this makes the
latency crux weak (TOL_B ~0.23 by the rule; a constant 0.25 nearly passes). Design decision put to the author.

## 10. RESUME HERE (state at 2026-11-10 ~08:10, office laptop; work moves to the other laptop)

Open decision (asked, not yet answered): how to make the latency crux strong enough, given beta is identified only
to ~0.12-0.15 from unlabelled replies (section 9). Options put to the author:
  (1) widen beta to [0, 1] (recommended): same model/story; one validation round (~1 h); re-run check-10 review
      (frame beta as a stated urgency exponent; the 0.5-s minimum latency is the Pieron intercept);
  (2) make salience partly visible (a recorded loudness / urgency proxy): bigger change, ~2-3 h before calibration;
  (3) drop beta from scoring (fast, weak crux: beta0 control biases V by only +13..+26 %).
State of the files:
- tasks/task-393445: tests/generate_data.py (spec of section 6-8: MIN_LAT 0.5, hourly daylight profile, beta
  [0, 0.5], bursts p 0.04-0.08), tests/test_state.py (template port; TOL_* PROVISIONAL; latency_exponent in
  [0, 0.5]), tests/test.sh, tests/Dockerfile, tests/isolation_check.py, environment/Dockerfile, solution/estimate.py
  (salience-marginal delay fit, 400 sweeps, estimate() helper, run(init=...) for diagnostics), solution/solve.sh,
  task.toml. NOT yet: environment/data, tests/data (shipped files are generated only after the spec is final),
  instruction.md (draft in dev/task-393445/instruction_draft.md), README.md.
- dev/task-393445: premise_table.txt (revision 3, check-10 round 2 PASS WITH FIXES applied), instruction_draft.md,
  alt/comparator.py + alt/exact_variant.py (correct alternatives, not yet run on the new spec), val/ (validation
  scripts and results: results_v1_oldspec.jsonl, archive_v2/, results.jsonl = round 3 partial), evidence/ (pipeline:
  pool.py + control_sem.py for fits, controls.py + run_controls.py for verifier grading, final_validation.sh for
  Docker, calibrate_table.py, smoother_gpt.py, probe_readonly.py).
- Validation data live in the scratchpad (not in git): regenerate with tests/generate_data.py --only NAME
  --seed-offset K (val/run_validation.py does this automatically; set VAL_DATA to a local folder).
Next steps once the decision is made: change generator (+ instruction draft + premise table), validation round
(val/run_validation.py 4, offsets 1-3), check-10 re-review if the physics changed, then generate shipped files
(python tasks/task-393445/tests/generate_data.py tasks/task-393445 --dev-truth dev/task-393445/dev_truth.json),
calibration fits (evidence/pool.py: ref on shipped hidden, independent + exact_variant on shipped + k1, beta0, nocm,
smoother_w2/w8 on shipped), calibrate_table.py -> TOL_*, fill instruction placeholders, Docker final_validation.sh
(build, A, B, C; at most 2 verifier streams), README, REVIEW_CHECKS.md, make_upload.py --check 393445.

## 11. Decision: beta in [0, 1]; round 4 (2026-11-10, 12:20-, other laptop)

Session start: `git pull` (up to date); `make_upload.py --check all`: refusals of other tasks (381730, 381775, 382876,
390027, 392739, 392762, 392870, 393406, 393413, 393490, 393492, 393534, 394683, 404444, 404460) and PLATFORM COPY AT
RISK for 393448 (one "independent of" wording rule) reported to the author, not touched; 393445 refused only for the
missing instruction.md. No stale jobs of other sessions: no python processes; the only container is Docker's own
buildx builder (buildx_buildkit_desktop-linux, idle); three claude.exe processes are VS Code chat panels. RAM is the
constraint on this laptop (~200-450 MB available with the usual apps open), so fits run with 4 workers.
Author's decision (12:25): option (1), widen beta to [0, 1].
Changes (no other generator change):
- generate_data.py: beta dev 0.7 / 0.4 / 0.95, hidden 0.85 / 0.3 / 0.95 / 0.6 / 0.0 / 0.75 (the round-3 values x ~2,
  kept below the bound 1 so a clamped estimate can err both ways except at the edge); docstring 0 <= beta <= 1.
- estimate.py: B_BOUNDS (0, 1), start beta 0.5 (middle of the range). comparator.py, exact_variant.py, control_sem.py
  clamp to [0, 1]; controls.py beta_mid = 0.5; isolation_check.py answer 0.5; test_state.py contract latency_exponent
  in [0, 1]; val/oracle_beta.py bounds (0, 1).
- instruction_draft.md: "$ 0 \le \beta \le 1 $" and "a number between 0 and 1" (Claude's edits, disclosed here).
- premise_table.txt revision 4: latency rows recomputed (median over all replies 2.5-6.2 s; 8.6-22 % within 1 s,
  22-44 % within 2 s, 4.1-8.2 % after 60 s; species-0 medians at urgency 0.25 / 1 / 4 from 6.5 / 4.5 / 3.1 s at
  beta 0.3 to 21.4 / 6.1 / 2.0 s at beta 0.95); beta framed as an urgency exponent (assumption), not Pieron's sensory
  exponent. Check-10 re-review requested (read-only subagent).
- Round-3 results archived in val/archive_v3/. Round 4: val/run_validation.py 4 (27 reference fits, offsets 1-3,
  all nine specifications; data in the scratchpad val_data4; VAL_DATA is now a required environment variable).
- The Docker pipeline (evidence/final_validation.sh, run_controls.py) assumed WSL bind mounts; ported to the
  docker create / cp pattern of tasks/task-404404/solution/evidence (no WSL on this laptop).
Check-10 review round 3 (revision 4, read-only subagent, 12:45): PASS WITH FIXES, wording only, no regeneration. Every
latency number re-derived from the generator and matching. Fixes applied to premise_table.txt: truncated medians
(6.3 / 4.4 / 3.1 s at beta 0.3; 20.2 / 6.0 / 2.0 s at beta 0.95), nu = 0.25 marked illustrative (the beta 0.95 sets
use atom laws), beta = 0 row value 7.5 s, slow-reply tail (Lomax scale > 30 s: 0-3.3 % of replies, > 100 s:
<= 0.16 %; also for the README), Leavesley & Magrath 2005 annotated as a non-vocal analogy for the direction only and
"no numeric source relates vocal reply latency to urgency: the effect size is an assumption", the identifiability
reason for the range moved out of the table (it is development history, kept here).
Round 4 result (27 reference fits, 12:35-13:05, val/results.jsonl; data scratchpad val_data4): hidden specifications
(18 fits) worst A 0.0223, rho 0.0169, V rel 16.7 % (hidden_2 k1), beta 0.177 (hidden_2 k1, +); all 27: beta within
-0.210 .. +0.142. Per-spec mean beta error -0.09 .. +0.13 (hidden_1 +0.13 on all three: a systematic pull toward 1 at
beta 0.85). Independent comparator on two realisations: dev_3 k1 -0.258 (reference -0.210), hidden_1 k1 -0.003: the
errors are the data's, as in round 3. Expected TOL_B ~0.22-0.25 against true beta 0-0.95: every constant fails
(hidden_5 = 0 and hidden_3 = 0.95), the beta0 control fails five files (0.3 to 0.95 off). Spec accepted; the shipped
files were generated from the pre-registered seeds (12:45; dev 46,580-51,789 calls, hidden 38,388-50,810).
Fit times rose to 350-466 s when 7 processes and a container shared the laptop (RAM swapping); alone ~150-220 s.
Docker: images built (12:48; slc-verifier / slc-agent); offline oracle run started. Calibration fits:
evidence/fits_main.jsonl (ref x6 + dev_1, beta0, nocm, smoother_w2/w8 x6; pool.py 2 workers), evidence/fits_alt.jsonl
(independent, exact_variant on the shipped hidden files and on val_data4 k1; pool.py 4 workers).
Instruction draft: "about 50 m" -> "the recorder's 50-m detection radius" (hedge rule) and the new sentence "The
processes of the three species are mutually independent, and no call influences them." (joint-law rule); both
Claude's, disclosed. dev/task-393445/invariant_ledger.txt written (ALL STATED; new make_upload rule).
Offline oracle run (13:12, evidence/oracle_offline.py; agent image, --network none, 2 CPUs, 4096 MB): exit 0, 1377 s for
the three development files while 7 fit processes ran (alone ~150-220 s per file); artifact estimate.py identical to
solution/estimate.py. Dev estimates: beta 0.651 / 0.532 / 0.767 (truth 0.7 / 0.4 / 0.95). The five verifier runs must
run with no fits alongside, or the 540-s guard could cut a chain and break determinism.
Class-edge attack started (val/edge_check.py, edge_1: law {0, v1, e v1}, mean 1, Var 1, sdlog+ 0.5 exactly, beta 1,
c 20/15/20, gamma 0.7/1.5/1.0, column sums 0.35; offsets 1, 2).

## 12. Review fixes, instruction rewrite, class-edge failure (2026-11-10, 13:15-)

REVIEW_CHECKS pass (read-only subagent, 13:15): (1) runtime gate missing in tests/test_state.py (exit observed after
the 600-s limit was still graded; no final limits check at exit) -> template's else-branch and check(final=True)
ported, isolation_check.py late_exit / late_disk ported from #404488; (2) SIMILARITY with #393474: whole instruction
ratio 0.67, record.csv sentence 0.97, rounding 0.92, count-law 0.89, key description 0.89, every stated constant equal
-> instruction rewritten from scratch by Claude (new structure: objective first, origin paragraphs headed
"Spontaneous calls." / "Co-evoked calls." / "Urgency." / "Replies.", output contract after the model; "urgency"
for salience in the prose) and the stated class moved inside the old one with margin to the generated values:
support [0, 9] (max 8), Var [1.1, 2.6] (1.21-2.28), E nu^4 <= 7.5 (E nu^2)^2 (<= 6.68), 2.5 <= c <= 18 (3-16),
0.75 <= gamma <= 1.45 (0.80-1.35), column sums >= 0.38 (>= 0.40). The estimator keeps its wider box (c [2, 20], gamma
[0.7, 1.5]); README says so. Similarity after the rewrite (difflib, paragraph best match): non-mandated paragraphs
0.26-0.50 against #393474 and 0.28-0.50 against #404488, the files paragraph 0.63 / 0.71 (paths); whole 0.54 / 0.48,
the rest being the mandated execution-contract sentences. (3) joint law sentence and (4) hedge fix now in
instruction.md; (5) README gamma 0.80-1.35; (6) estimate.py docstring stale (48 grid points, conditional delay fit):
to fix after the calibration fits (they import the file); (7) "without error" for the species labels added;
(8) hidden_4's urgency law equals dev_3's ({0, 1, 4}): not changed (no ground truth of the dev files is shipped);
(9) README to state the guard never fired; (10) README claims to recheck after calibration.
Every sentence of the new instruction.md was drafted by Claude (disclosure; author's standing choice); mandated
sentences unchanged. invariant_ledger.txt rewritten for the new paragraphs (ALL STATED).

Class-edge attack (val/edge_check.py, edge_1 at the OLD bounds: law {0, 0.886, 2.410}, Var 1, sdlog+ 0.5, beta 1,
c 20/15/20, gamma 0.7/1.5/1.0, column sums 0.35): beta 0.161 (k1) and 0.294 (k2) for a true 1.0, V +23 % / +29 %,
A <= 0.016. beta is NOT identified at that corner. Variants running (val/edge_variants.py): corner of the NEW class
(Var 1.1, c 18/15/18, gamma 0.75/1.45/1.0, column sums 0.38), the same with c 8/6/8, and edge_1 started at the true
(c, gamma, beta).
Calibration so far: independent comparator beta errors up to -0.245 (hidden_4 k1) and -0.207 (hidden_4 shipped):
TOL_B will be ~0.31.
Edge diagnosis (val/edge_variants.py, val/edge_results.jsonl; one realisation each unless stated; beta truth 1.0):
edge_1 started at the true (c, gamma, beta): 0.162 (returns to the same value: the estimator's fixed point, not a
mixing failure). NEW-class corner (Var 1.1, sdlog+ 0.5, c 18/15/18, gamma 0.75/1.45/1.0, column sums 0.38): 0.389;
c 8/6/8: 0.244; sdlog+ 0.6: 0.310; 0.7: 0.302; 0.9: 0.185 (V +43 %); column sums 0.50: 0.227; gamma 1.0/1.1/1.0: 0.354;
low bursts (p 0.04): 0.205; beta 0.8 truth: 0.230; Var 1.8: 0.573 (V -2 %). Every corner variant overstates V by
23-43 % except Var 1.8. The generated laws all put E[nu 1{nu >= 3}] = 0.27-0.60 on large urgencies (corner laws:
none); a corner law with that share exactly 0.2 (atoms {0, 0.924, 2.351, 3}, Var 1.1, sdlog+ 0.5): 0.268 and 0.270
(two seeds), and 0.089 for a true 0.5. So the tail restriction alone does not restore identification; the failure
needs several edges at once (low urgency variance, slow and heavy-tailed kernels, few replies, beta near 1), far
from every generated specification. Next test: the corner of a class tightened to just outside the generated values
(Var 1.15, sdlog+ 0.6, tail share 0.25, c 16/12/16, gamma 0.8/1.4/1.0, column sums 0.40, beta 0.95; two seeds).
Calibration: fits_alt.jsonl complete (24); fits_main 20 of 31, smoothers also in fits_main2.jsonl (second pool).
Near-generated corner (Var 1.15, sdlog+ 0.6, tail 0.25, c 16/12/16, gamma 0.8/1.4/1.0, column sums 0.40, beta 0.95):
0.142 and 0.140 (two seeds): moment bounds cannot restore identification; the lumpy low-variance law is the problem.
Author's decision (14:05): DISCLOSE THE URGENCY-LAW FAMILIES (scaled beta 8 Beta(a, 7a), 0.25 <= a <= 0.6; truncated
log-normal rescaled to mean 1, 1.25 <= sigma <= 1.45, 8.5 <= b <= 10.5; at most four values incl. 0, largest >= 4 with
probability >= 0.1), no new data. Family corners with the harshest stated kernel (c 18/15/18, gamma 0.75/1.45/1.0,
column sums 0.38, bursts p 0.08, beta 1): beta 0.582 / 0.902 (beta a 0.6), 0.810 / 0.798 (log-normal 1.25, 8.5),
0.798 / 0.839 (atoms {0, 0.9, 4}); V +16 .. +31 %. Better, but beta -0.42 and V +31 % exceed TOL_B / TOL_V; every
fit pushed c to the estimator's bound 20 (slow heavy-tailed kernels). Added kernel restriction: c_j (2^(1/gamma_j) - 1)
<= 12 (untruncated median delay beyond 0.5 s at nu = 1; generated 3.8-10.7 s): "at least half of the replies to a call
with nu = 1 come within 12.5 seconds". Family corners at median 12 s (c 7.9 / 18 / 12, gamma 0.75 / 1.45 / 1.0) running.
Calibration done (14:10, 48 correct-method fits): TOL_A 0.030 (worst 0.0223 ref hidden_6 k2), TOL_RHO 0.025 (0.0169),
TOL_V 0.270 (0.2141 exact_variant hidden_1), TOL_B 0.310 (0.2450 independent hidden_4 k1). Science controls on the
shipped files: beta0 fails 4/6 (ratios 2.74, 3.06, 1.94, 2.42; passes hidden_2 0.97 and hidden_5 0.40), nocm 5/6
(1.02-2.53), smoother_w2 6/6 (3.09-4.29), smoother_w8 6/6 (3.16-4.54). Constants written to tests/test_state.py and
the instruction; images rebuilt 14:12. Docker stream B started 14:13 but waits: another session (#393448) runs 3
verifier containers since 13:49; author (14:15): wait for it, do not stop it.
Final-class corners (14:17; families at their smallest variance, every kernel at the median bound 12 s: c 7.9/18/12,
gamma 0.75/1.45/1.0, beta 1, column sums 0.38, co-evoked p 0.08; two seeds each): beta 0.816 / 0.907 (beta family),
0.974 / 0.931 (log-normal), 0.972 / 0.901 (atoms); worst beta error 0.18 (TOL_B 0.31); A <= 0.015; V +12 .. +31 %
(two of six exceed TOL_V 0.27: +0.275, +0.306). Accepted and stated in the README (Identifiability), not hidden.
instruction.md final (14:20): urgency paragraph now names the three families with parameter ranges (Claude's
sentences: "The law has mean 1, lies within ... belongs to one of three families, with parameters that are not given:
...; or a law on at most four values, one of them 0, whose largest value is at least 4 and has probability at least
0.1." and "In every case the variance ..."), kernel sentence adds "and c_j (2^{1/gamma_j} - 1) <= 12, so that at least
half of the replies to a call with nu = 1 come within 12.5 seconds". Disclosure: EVERY sentence of instruction.md was
drafted by Claude (author's standing choice); the mandated CLAUDE.md sentences are used verbatim. Similarity: whole
0.51 (#393474) / 0.46 (#404488); every non-mandated paragraph <= 0.50 except the files paragraph 0.63 / 0.71.
Evidence staged in solution/evidence/: comparator.py, exact_variant.py, control_sem.py, synthetic_plots.py (+ .txt),
premise_table.txt, calibration_table.txt, control_margins.txt, edge_results.txt. NOT shipped: smoother_gpt.py (98 %
identical to the copy #393474 ships, 90 % to #404488's: solution-code similarity risk); its stored outputs ship in the
replay answers and the README names it as the family's shared baseline. Similarity of shipped code vs the
solution/ code of #393474 / #404488 / #393534 (difflib line ratio): estimate.py 0.15, comparator 0.15, exact_variant
0.28, control_sem 0.20, synthetic_plots 0.26.
Docker (final images of 14:08-14:12): stream B started 14:47 once #393448 freed slots (it ran 3-4 containers 13:49-14:56).
24 replay / exploit / probe controls all as expected (14:47-14:56): every exploit and contract control 0, isolation
probes lingering_process / state_carry / empty_workdir 1, beta0 (9 of 34 checks failed), nocm (8), beta_mid (3),
smoother_w2 (16), smoother_w8 (19) all 0; 34 CTRF records with 34 distinct names in every run; no reward.json.
Stream A (offline oracle + verifier runs 1-3) started 14:56; chained: R 4 5 after B, then C (isolation).
15:09 Docker VM crash (docker-desktop WSL distro exited, wsl-bootstrap error; ~140 MB RAM free, heavy paging), automatic
restart failed ("checking WSL version"). Lost: stream A's verifier runs 1-3 had not started ("image not found" while
the engine was down) and stream B's exact_variant + probes. Kept: offline oracle run (15:02, exit 0, 358 s, artifact
sha256 b19bb3a6... = solution/estimate.py), 24 controls and the live independent alternative (reward 1, 34/34, 365 s),
saved as evidence/control_results_main.json. Recovery 15:15: stopped Docker processes by PID, wsl --shutdown, started
Docker Desktop (engine up in 5 s, images intact). Restarted: verifier runs 1-5 (streamA2.out) and exact_variant +
probes (streamB2.out, control_results_ev.json); isolation check after both.

## 13. Final validation (2026-11-10, 15:15-16:40; final images slc-verifier 89b1c682..., slc-agent 3f08e870...)

- Offline oracle (agent image, --network none, 2 CPUs, 4096 MB): exit 0, 358 s, artifact sha256 b19bb3a6... identical to
  solution/estimate.py.
- Five verifier runs on that artifact (15:15-16:07, one other container alongside): reward 1 each, 34/34 checks, 34
  distinct CTRF records, no reward.json, diagnostics.json byte-identical (sha256 1484fdd9009e5b24...), 620-758 s per run
  (the 540-s guard never stopped a chain). Reference worst errors 0.0126 / 0.0134 / 7.3 % / 0.125 (tolerance ratios
  0.42 / 0.54 / 0.27 / 0.40). The image's answers equal the stored host fits.
- Controls (26, control_results.json = control_results_main.json + control_results_ev.json): all as expected;
  independent live reward 1 (365 s), exact_variant live reward 1 (2643 s, ~440 s per dataset with a verifier run
  alongside).
- Fault probes (collect / bound / SIGTERM / SIGKILL: exit 2 / 124 / 143 / 137, reward.txt 0, no reward.json) and the
  read-only probe: ALL PASS.
- Regeneration in the image: every data file byte-identical; ground_truth.json identical apart from CRLF line endings
  (written on Windows by Path.write_text); follow-up check appended to regeneration.txt.
- Isolation check (16:35, SLC_ISO_LIMIT=2: one other session's container ran on the 6-CPU VM): 12 exit paths incl.
  late_exit / late_disk and the limits probe: ALL PASS, 75 s. probes.py gained the SLC_ISO_LIMIT override (default 1).
- compare_runs.py: OVERALL OK. Evidence copied to solution/evidence/. make_upload.py --check 393445: OK.
Final read-only review (16:40, subagent) and fixes:
- Identifiability: the atoms corner {0, 0.9, 4} (Var 1.14) was not the family's smallest variance; the variance bound
  1.1 binds: {0, 0.833, 4} (0.18 / 0.72 / 0.10, sdlog+ 0.513). Two fits at the final corner: beta 0.978 / 0.973, V
  +19 % / +14 %, A <= 0.014. Beta family widened to a <= 0.65 for margin and tested: beta 0.753 / 0.696, V +30 % /
  +28 % -> reverted to a <= 0.6 (hidden_2 sits on that bound; README says why). Final corners: beta 0.82-0.98, V +12 %
  .. +27.5 % (one log-normal fit over TOL_V by 0.005), A <= 0.015. README "Edges" rewritten (kernel medians 12 / 11.0 /
  12 s: the gamma 1.45 kernel is at the cap c = 18).
- instruction (Claude's wording, disclosed): "can differ between species and between datasets" (hidden_6 has three
  identical profiles), "Within a dataset, all urgencies ..." (was "In one dataset"), "`<DIR>` holds a `calls.csv` and
  a `record.csv`" (was a pointer-back "in the format above").
- premise_table.txt: co-evoked row (0.04-0.08 per spontaneous call, 1.9-4.7 per daylight hour, 2.9-9.7 % of calls),
  calls per species per day 406-664, the TO DO replaced by the measurement (5.3-15.7 % of consecutive same-species
  intervals < 0.8 s, per species and file); README states it.
- README: exact_variant distance 2.5 % (was 2.4 / 2 %), "relaxes" (was "removes"), hidden_3 Var 2.28, Lloyd-Smith 2005
  added to the references, unshipped claims dropped (true-parent beta 0.03 from round 3, the 1.6e-6 gradient check,
  the conditional-fit drift), isolation run described as "at most one other container allowed alongside" and the
  probe log annotated.
- Not changed: README length (~330 lines, as the sibling tasks), hidden_3's top-atom probability 0.10 on its bound.
make_upload.py --check 393445: OK.
