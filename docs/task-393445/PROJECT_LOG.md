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
