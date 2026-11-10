# Task #404488 — audience-specific call salience (PROJECT_LOG)

New slot, no earlier content under this id (`git log --all -- '*404488*'` empty, no folders on 2026-11-09).

## 1. Brief (2026-11-09)

Author's brief: study #393474 (call-salience-dispersion) and build a new task strongly similar in mathematical
structure and reasoning, with a meaningful new mathematical challenge (Approach A: closely related variant, or B:
cross-domain); adversarial difficulty first; complete task (reference, independent verifier, tests); no model
evaluations, no credits; follow the latest project rules. CPU: the other session holds all cores; heavy jobs only
after the author frees them (memory `heavy-cpu-ask-author`).
instruction.md: drafted by Claude (author's standing choice, memory `claude-drafts-instructions`); every sentence is
listed in section 6 for disclosure.

Session start: `make_upload.py --check all` run. Other tasks' refusals (PLATFORM COPY AT RISK: 381774, 381775,
392739, 392762, 393474, 393492, 393534, 393540, 394683, 404444; REFUSED: 404460 and others; UPLOAD STATUS UNKNOWN:
11 ids) belong to other sessions and were reported to the author, not touched.

## 2. Idea (Phase 1)

What #393474 is: three-species linear Hawkes responses (truncated power-law delay), unlabelled co-evoked clusters
after exogenous calls (2-s window), a hidden activity level of unstated form, and one hidden scalar salience per
call (mean 1, law unstated) multiplying ALL of its responses. Scored: A, spectral radius, response fractions, Var(nu).
Its difficulty: Poisson Hawkes cannot produce Var(nu) at all; a correct salience sampler started near Poisson mixes
slowly; co-evoked clusters mimic a salient call's fast responses.

Candidates considered (one paragraph each, killed on paper unless noted):
- (a) Heritable salience (child inherits parent's salience): too close to #404460 (inherited burst propensity).
- (b) Salience + a responsiveness level of the responders: the 393474 + 404444 combination; level-scaled responses
  are #404444's crux. Rejected (near-combination of two of our tasks).
- (c) Concentration functional (t20 share, P(no response)): needs the mixing law beyond its variance; with mean
  offspring ~0.5 the mixed-Poisson counts identify little beyond the second moment. Rejected (identifiability).
- (d) Cascade-size variance: a closed-form function of (A, Var nu): same information as #393474, its reference
  would pass. Rejected (no new estimator needed).
- (e) Salience-dependent detection: the zero-salience population is unidentifiable. Rejected.
- (f) **CHOSEN: audience-specific salience.** Every call carries a hidden salience PAIR (x, y): x scales the
  responses of its own species (conspecific: rivals answering a song), y those of the two other species
  (heterospecific: eavesdroppers answering an alarm). Means 1, joint law unstated; scored: A, spectral radius,
  response fractions, Var(x), Var(y) (relative) and the correlation corr(x, y) (absolute).

Why (f) is a crux, and the traps:
1. Default attractor (scalar salience): one salience per call, the model of #393474 and of every overdispersed
   branching text (Lloyd-Smith 2005), forces corr = 1 and pools the two variances.
2. Cancellation trap: when the call kinds trade off (songs draw rivals, alarms draw other species), the TOTAL number
   of responses of a call can be nearly Poisson although both audience saliences are strongly overdispersed:
   Var(M_c x + M_h y) = M_c^2 V_c + M_h^2 V_h + 2 M_c M_h C, which vanishes for V_c = V_h, M_c = M_h, C = -V. An
   agent that checks overdispersion on total response counts (or fits a scalar salience) sees little and stops.
3. Identification only through typed sibling structure: same-species sibling pairs carry V_c, pairs of
   heterospecific responses carry V_h, mixed pairs carry C. The parent is not recorded, so siblings are latent;
   co-evoked clusters (mixed species within 2 s of an exogenous call) produce exactly the mixed short-lag pairs that
   look like positive C; the level produces same-species long-lag excess that looks like V_c.
4. Slow mixing (inherited from #393474): from a Poisson start the salience chain needs hundreds of sweeps.
Exact truth: the generating A, its spectral radius, the realised response fractions, and the closed-form moments of
the generating salience law (finite mixtures of atoms and scaled Beta factors, independent or comonotone).
Negative correlation is bounded by the moment constraints: with nonnegative mean-1 coordinates and Var >= 1,
three-atom laws {(a, 0), (0, b), (0, 0)} reach corr = -1 / sqrt(V_c V_h) (for example -0.67 at V = 1.5).

Two correct methods planned: (A) reference: stochastic EM over the latent causes with the PAIR salience integrated
out (bivariate grid law, predictive weights E[x | n_c, n_h], E[y | n_c, n_h]), Markov level by forward filtering /
backward sampling with a jump-or-drift transition; (B) a structurally different comparator (sampled saliences or a
second-order method), chosen after the kill-fast round.

## 3. Kill-fast round (2026-11-09; prototype files dev/task-404488/proto/data, seeds 900+, never shipped)

Complete-information wall (true parents known, factorial moments; proto/complete_info.py, 3 reps): corr within
0.02-0.05, variances within about 8 %: the targets are identified with labels.

Latent labels, reference (600 sweeps; up to 6 fits at once on the 4-thread laptop, 430-570 s each):
| file (truth corr) | law step | corr | relV (con, het) | max A err |
|---|---|---|---|---|
| p_indep (0) | 1 EM step/sweep | -0.026 | -0.06, +0.01 | 0.010 |
| p_kinds_mid (-0.217) | 1 EM step/sweep | -0.170 | +0.01, -0.05 | 0.009 |
| p_kinds_neg (-0.463) | 1 EM step/sweep | -0.428 | -0.11, -0.09 | 0.021 |
| p_kinds_neg_logou (-0.463) | 1 EM step/sweep | -0.402 | -0.08, +0.02 | 0.010 |
| p_loud (0.925) | 1 EM step/sweep | 0.623 | +0.17, +0.17 | 0.010 |
| p_kinds_neg (-0.463) | 20 EM steps/sweep | -0.483 | -0.11, -0.11 | 0.020 |
| p_loud (0.925) | 20 EM steps/sweep | 0.824 | +0.07, +0.02 | 0.008 |
One EM step of the mixing law per sweep is far too slow for a comonotone law (loud: 0.62 against 0.925). Fixed:
LAW_INNER = 20 EM iterations per sweep on the grouped counts (a full M-step; cheap, a few hundred groups).

Shortcuts (fail by wide margins): scalar salience (#393474's model, law on the diagonal): corr 1.000 on p_kinds_neg
(truth -0.463), variances -80 %, max A err 0.051; product law (independent audiences): corr 0.000 on p_loud (0.925) and
p_kinds_neg (-0.463).

## 4. Physical premise (check 10) reviews before any shipped data (read-only subagent, dev/task-404488/premise_table.txt)

- Review 1 (revision 1): FAIL. Lomax delay with its mode at 0 s (replies within 20 ms; the #393545 failure mode); a
  day shape with 20-70 % of the mean rate at night; co-evoked calls within 0.01-0.2 s of the first (detector merge)
  and too frequent (p 0.22-0.38); independent levels unquantified; citations not supporting the rate rows.
  Fixes: reply floors d = 1.2 s (conspecific) / 0.3 s (heterospecific) before the Lomax delay (generator,
  reference, comparator, instruction); co-evoked window [0.2, 2] s and p 0.12-0.20; base rates x 1.2 to keep
  40-53k calls; measurement-only shared-level option in the generator (piecewise forms).
- Review 2 (revision 2): FAIL. The single 24-h cosine put the trough 12 h after a dawn peak (a dawn species called at
  02:00 at 1.2 x its mean); the conspecific term pooled the caller's own bout with a 1.2-s floor. Fixes: daylight-
  window day shape (logistic sunrise / sunset ramps, dawn and evening peaks, night floor; night 0.05-0.08 of the
  mean; within any 15 min max/min <= 1.47; the instruction's bound is now 1.5 per 15 minutes and the reference's
  profile has 96 bins of 15 min, the comparator 72 bins of 20 min); conspecific responses = replies of other
  individuals (the caller's own repeats are exogenous); short vocalisations (<= 0.8 s) stated; delay shares,
  Robbins citations split, free parameters marked.
- Review 3 (revision 3): in progress.
Validation realisations: k1 (old cosine day shape, with floors) and k2 (final generator).
- Review 3 (revision 3): PASS WITH FIXES (day shape not periodic: midnight step up to 1.37, wrapped 15-min ratio
  1.512 > 1.5). Fixed: periodic shape (windows of the previous and next day added), wrapped check on all 27 shapes
  (<= 1.475, night 0.048-0.079 of the mean); level attributed to species-specific state; same-species co-evoked
  overlap measured (19-33 % of co-evoked calls, 2-6 % of all calls) and stated; numbers corrected. Revision 4.

## 5. Reference accuracy on the validation realisations (2026-11-09)

k1 (cosine day shape, floors, c 2.5-15 s): corr good for zero / negative laws (|err| <= 0.03 on dev_1, dev_2, hidden_1,
hidden_2, hidden_6 = 0.647 exact) but low for strongly positive laws (dev_3 status 0.754 vs 0.906, hidden_3 loud 0.80
vs 0.925), hidden_4 -0.485 vs -0.394; variances up to -30 % (dev_2 het). A 2000-sweep chain on k1_hidden_3 still
climbed (0.80 at 600, 0.854 at 2000). Comparator (sampled saliences): 873 s (> 600) and corr 0.641: not usable as is.
Change (also better physics, replies within seconds): c 2-6 s, gamma 1.0-1.5, A x 1.15 (rho 0.51-0.54); stated
class to become 2 <= c <= 8, 1.0 <= gamma <= 1.5.
k3 (final generator): hidden_3 0.865 / 0.925, hidden_4 -0.397 / -0.394, hidden_1 -0.339 / -0.380, dev_3 0.761 / 0.906;
variance errors up to 18 %. dev_3 is a stable fixed point: 0.756 / 0.761 / 0.771 from the wide, uniform and
near-Poisson starts; complete information on the same realisation (design/complete_info.py) gives 0.882. Isolation:
no co-evoked calls 0.837, flat level 0.772, both 0.761, so it is not a nuisance confound. Lower density (60 days at half
the rate): dev_3 0.835, hidden_3 0.822 (mixed). Diagnosis: the stochastic-EM fixed point of a nonlinear M-step (the
NPMLE of the law refitted to ONE imputation per sweep) is not the MLE. Fix under test: Monte Carlo EM M-step for the
law (counts of the last POOL = 20 sweeps pooled).
Pooled MCEM (POOL = 20): dev_3 0.727 (no gain); POOL back to 1. Diagnostics with frozen.py (dev/task-404488/proto):
- truth start, free law (LAW_INNER 20/200): imputed-count corr drops 0.86 -> 0.75 within ~20 sweeps (dev_3).
- level held fixed (no FFBS), wide start, 600 sweeps: no-co-evoked + flat data 0.80, no-co-evoked 0.86, k3_dev_3 0.77
  (free level 0.76-0.77): the level model is NOT the cause.
- law held at the grid-rounded true pairs, truth start, 300 sweeps: imputed-count corr dev_3 0.877 (truth 0.906),
  hidden_3 0.914 (0.925), hidden_1 -0.319 (law -0.314 after rounding): the label imputation keeps the correlation.
Conclusion: the bias comes from the grid-NPMLE law step (EM on one imputation per sweep drifts to a smoother,
lower-correlation law and the imputation follows it). Change under test: LAW_MODE = "tilt", each sweep the law is the
maximum-entropy law on the grid points of [0, 8]^2 (exponential family in x, y, x^2, y^2, xy) matching the means 1 and
the factorial-moment estimates (Var x, Var y, corr) of the current imputed counts.
Results of the law-step changes (k3, wide start, 600 sweeps):
- tilt (maximum-entropy law with the count moments): hidden_3 0.922 / 0.925 (was 0.84), hidden_1 -0.343 (Vh +19 %),
  dev_3 0.775 / 0.906; without co-evoked calls dev_3 0.87-0.92 (v_nocm_dev_3); from the truth start dev_3 falls to 0.75.
- hybrid (grid EM for the shape, then tilted to the count moments): dev_3 0.76, hidden_1 -0.36 (Vh +15 %),
  hidden_3 0.92, hidden_4 -0.39 / -0.394.
Diagnosis: co-evoked calls and early responses (both 0.2-2 s after a call) are confounded; misassigned co-evoked calls
inflate the heterospecific counts of exogenous calls (corr down, Var y up). Change: the salience moments use only
responses later than MCUT = 2 s, each call's exposure being its kernel mass beyond 2 s. On the TRUE labels this gives
dev_3 0.908 / 0.906, hidden_1 -0.381 / -0.380 (Var 1.376 / 1.344, 1.748 / 1.776), hidden_3 0.949 / 0.925.
Kernel class narrowed to 2 <= c <= 8 s, 1 <= gamma <= 1.5 (instruction draft, solution and comparator bounds).
Reference with MCUT = 2 s (hybrid law step), k3, 600 sweeps (seed 0; seed 1 repeats in brackets): max |A err| <= 0.012,
|rho err| <= 0.010, max |f err| <= 0.009 on all nine. Salience (relV con, het; corr / truth):
dev_1 -0.6 %, -3.9 %, -0.241 / -0.218; dev_2 +16 %, -4 %, -0.107 / 0; dev_3 +11 %, -1 %, 0.882 / 0.906;
hidden_1 -3 %, +21 % (0 %, +19 %), -0.301 (-0.305) / -0.380; hidden_2 +6 %, -24 %, 0.073 / 0;
hidden_3 +6 %, -2 % (+5 %, +6 %), 0.885 (0.870) / 0.925; hidden_4 -20 %, +13 % (-22 %, +17 %), -0.425 (-0.398) / -0.394;
hidden_5 +2 %, +26 %, 0.468 / 0.556; hidden_6 +11 %, -29 %, 0.806 / 0.647.
Seed repeats agree: the errors are systematic (imputation bias), not Monte Carlo noise. Next test: moments only from
responses 2-60 s after the call (MHI = 60; on the true labels 2-60 s is unbiased, 2-30 s and 2-15 s push corr up).
Comparator (dev/task-404488/alt/independent.py): own late-response moments (> 2.5 s, calls with complete windows) and
a linear recolouring of the sampled pairs to them; on the true labels dev_3 0.916, hidden_1 -0.382, hidden_3 0.961.

## 6. Identifiability redesign (2026-11-09)

Window 2-60 s (MHI = 60): no gain (hidden_1 Vh +29 %, hidden_6 corr 0.835 / 0.647); MHI back to 600. Flat-level
variants (v_flat_hidden_1/2/5/6, level sd 0.05): errors persist and change sign between realisations (hidden_2 Vh
+35 %, hidden_5 -32 %, hidden_6 -37 %, corr 0.863 / 0.647): not the level model; the heterospecific variance is weakly
identified (few heterospecific replies per call, imputation echoes the law). Seed repeats on one file agree, so the
spread is between realisations.
Test with stronger heterospecific replies (diagonal x 0.85, off-diagonal x 1.6, rho ~0.61; v_het_hidden_1/2/5/6):
relV con +20 %, -8 %, -14 %, +21 %; het -2 %, -6 %, -11 %, -2 %; corr -0.361 / -0.380, 0.046 / 0, 0.697 / 0.556,
0.579 / 0.647. Worst errors fall from ~35 % / 0.22 to ~21 % / 0.14. Adopted for all nine specifications (A
transformed the same way; rho 0.59-0.62). This re-specification precedes the shipped data, which are generated
afterwards from the pre-registered seeds.
Premise table revision 5; review 4: PASS WITH FIXES (cross-species replies exceed conspecific ones in total, 30-40 %
vs 22-31 % of calls). Fixed by the story: the three species are members of a mixed-species group sharing alarm and
contact calls (Goodale et al. 2010); measured shares stated; heterospecific-drawing call share (30-40 % in the
call-kind laws) justified; heterospecific replies within 0.8 s (8.5-24 %) stated; shared delay shape stated.
Instruction draft: class sentences filled (0.8 <= Var <= 2.5; A[j][j] >= 0.15, off-diagonal column sum >= 0.2,
spectral radius <= 0.75); y example changed to "members of a mixed-species group answering an alarm or contact call".
Calibration: realisations k5, k6 (seed + 5000, + 6000) of all nine specifications, reference 600 sweeps; comparator on
k5 hidden; shared-level measurement (shared000/049/085_h1, offset 2); class-edge laws edge_neg_h1 (Var 2.39, corr
-0.363) and edge_pos_h3 (Var 0.815, corr 0.977), offset 7.

## 7. Run time, recalibration and final validation (2026-11-10)

Timing probe (reference alone on shipped hidden_3, 76,455 calls): 0.96 s per sweep, so 600 sweeps (~580 s) would
trip the 540-s guard on every run and make the five verifier runs differ. SWEEPS lowered to 300 (~290 s alone).
The 600-sweep calibration (proto/res15.jsonl) is therefore NOT used; everything below is on the shipped code.
Comparator (alt/independent.py): 1.7 s per sweep; at 160 sweeps it had not converged (matrix 0.056, fraction 0.118,
corr 0.36 off). draw_pairs rewritten in factorised form (posterior = law x f(x) x g(y) on the product grid; identical
draws on 200,000 test calls, about 9x faster; log-space fallback on underflow); SWEEPS = 360. Six stale comparator
records (160 sweeps) removed before the calibration was read.
Recalibration, 48 fits (cal2.jsonl.w*): reference on k5 + k6 of all nine specifications and the six shipped hidden
files; exact_variant and independent on k5 hidden + shipped hidden. Pre-registered rule (calibrate_table.py, written
before these results): every worst error comes from the comparator (k5_hidden_2, a poorly converged chain; k5_hidden_3
at the 540-s guard under 4-way load): TOL_A 0.055, TOL_RHO 0.060, TOL_F 0.090, TOL_V 0.535, TOL_C 0.290. Reference
alone: 0.016 / 0.008 / 0.011 / 0.28 / 0.14. The rule was kept (no post-hoc change); the looseness is stated in the
README. Open weakness: the comparator is the least accurate correct method and sets the tolerances.
Controls (main.jsonl.w*), worst check / tolerance per shipped file: scalar fails 5/6 (1.22-4.81), product 5/6
(1.31-3.19), nocm 3/6 (1.87, 1.25, 1.02; passes 0.55-0.96), smoothers 6/6 (1.84-2.62). Shared level: errors at
log-level correlation 0.49 / 0.85 at most 0.017 / 0.021 / 18 % / 0.021. Edges: edge_neg_h1 10 % / 0.026,
edge_pos_h3 40 % / 0.24 (within, close).
Docker (2 streams): offline oracle exit 0, 475 s, artifact sha256 = solution/estimate.py. Five verifier runs: reward
1 each, 923-1447 s, diagnostics.json byte-identical (sha256 260f45f12a86...). Live worst errors 0.011 / 0.006 /
0.007 / 29 % / 0.12.

### Instruction disclosure (Claude-drafted, every sentence)

Per the author's standing decision (memory `claude-drafts-instructions`), Claude drafted ALL of instruction.md
(dev/task-404488/instruction_draft.md -> tasks/task-404488/instruction.md): the title; the Files section; the Response
cascades section (the paired-salience intensity, the x / y examples, reply floors, kernel class, joint-law
restrictions Var in [0.8, 2.5], A[j][j] >= 0.15, off-diagonal column sums >= 0.2, spectral radius <= 0.75); the Other
causes section (adapted from #393474's instruction, also Claude-drafted); the Deliverable section (four keys, size
sentence 61,000-77,000 calls / 1.15 x, limits, sandbox, reset sentences); the Accuracy section (bounds 0.055, 0.06,
0.09, 0.29, relative 0.535; the variant-13 pass/fail sentence); the fixed last line. Late edits: `\ne` repaired in
the column-sum sentence; the variance bound rephrased as "Relative error ... must not exceed 0.535" (make_upload
requires the literal constant).

## 8. Auto Review FAIL, instruction writing quality (2026-11-10) -> v1.0.1

Auto Review (score 4.7): every dimension PASS except "instruction.md - Writing quality and form", check 1 (padding):
the sentence "So $ x $ sets how strongly the call engages its own species (for example, a rival answering a
territorial song) and $ y $ how strongly it engages the other two species (for example, members of a mixed-species
group answering an alarm or contact call)" repeats the displayed equation (kappa = x for i = j, y for i != j) without
adding a contract condition. Root cause: an explanatory paraphrase of an equation kept in the instruction.
Changes (Claude-drafted, for disclosure):
1. Removed that sentence.
2. Removed the lead-in "No animal replies at once:" (same kind of restatement); the sentence now begins "A response
   comes at least $ d_{ij} $ seconds after the call it answers".
No grading, data or solution change; the validation evidence (README) stays valid. task.toml version 1.0.1.
Audit of every other task's instruction.md for the same defect ("So ..." restatements, equation paraphrases with
examples, "in other words" / "that is" sentences): none found.

## 9. Auto Review FAIL, tests runtime gate (2026-11-10) -> v1.0.2

Auto Review (v1.0.1, score 4.7): every dimension PASS except "tests - Correctness, Coverage, and Determinism", check 4
(runtime gate): `_run` checked the elapsed time only when `proc.wait(timeout=WATCH_SEC)` timed out, so a program that
exited with status 0 inside the last 0.5-s watch interval after 600 s left the loop without the check and its output
was graded. Root cause: the exit branch of the watch loop broke out before any check. The same gap applied to the
resource limits (a CPU, memory or disk overrun in the last interval was never measured).
Fix (tests/test_state.py `_run` and `_Limits.check(final=True)`): on an observed exit the run is refused if
`time.monotonic() - start >= CALL_TIMEOUT_SEC`, else the limits are measured once more, unthrottled. Regression cases
in tests/isolation_check.py: late_exit (valid output, exit 0 after the shortened 20-s limit, watch interval 30 s) and
late_disk (120 MB stored against a 100-MB cap, exit 0 at once). Against the OLD verifier image both are graded (FAIL,
solution/evidence/isolation_old_verifier.txt); against the fixed one both are refused and every other path passes.
Same-defect audit: the identical loop is in dev/shared/verifier_template/test_state.py (fixed) and in tasks 381774,
381775, 392762, 392869, 393445, 393474, 393540, 394683, 404404, 404444, 404460, 404499, 404510 (NOT changed here:
reported to the author, ports pending). Tasks with a single wait(timeout=CALL_TIMEOUT_SEC) are not affected.
Verifier changed, so the full Docker validation is re-run on v1.0.2 (oracle, five runs, controls, alternatives live,
probes, regeneration); v1.0.1 logs archived in dev/task-404488/evidence/logs/prev_v100/.

### 9a. Status 2026-11-10, handover to the other machine (RESUME HERE)

Done and committed: the v1.0.2 fix (tests/test_state.py, tests/isolation_check.py, template), task.toml 1.0.2, README
Verification bullets, isolation evidence on v1.0.2 (solution/evidence/isolation_check.txt ALL PASS,
isolation_old_verifier.txt: old image grades late_exit / late_disk). `make_upload.py --check 404488`: folder OK; the zip
in uploads/ is v1.0.1 (ZIP STALE) and must NOT be uploaded.

NOT done: the v1.0.2 Docker re-validation. The first attempt (2026-11-10 05:40-07:25) ran while other sessions'
variant_check.py and dev/task-393445/val/run_validation.py held the CPU at 100 %: the offline oracle took 1500 s
(475 s unloaded), runs 1 and 4 took ~3280 s with reward 1 and 40/40 checks, but their diagnostics differ on hidden_1,
hidden_2 and hidden_5 (the reference's 540-s guard cut sweeps). Stopped; logs kept in
dev/task-404488/evidence/logs/loaded_v102/ (NOT evidence). Precedents: #393540 and #404499 (load / time guard).
The v1.0.1 evidence still in solution/evidence (except the two isolation files) must be replaced: CLAUDE.md wants
everything on the final version (#393448 L2 review).

Steps to resume:
1. `git pull`; check no other heavy python/Docker job runs (Get-Process python); docker_precheck.ps1 + docker_wait.sh.
2. `bash dev/task-404488/evidence/start_v102.sh` (Git Bash). About 70 min for oracle + 5 runs, then ~45 min stream B.
   Scripts derive their paths from their own location; images pair-verifier:local / pair-agent:local are rebuilt.
3. When streamB.out shows "STREAM B DONE": compare_runs.py on logs/final (five diagnostics identical, reward 1);
   controls as in controls.txt (expected rewards unchanged); alternatives live reward 1 within the limit.
4. Copy into tasks/task-404488/solution/evidence: offline_oracle.txt, determinism/run_1..5 + determinism.txt,
   alternatives_and_runs.txt, controls.txt, control_results.json, fault_probes.txt (+ read-only probe), regeneration.txt.
5. README: run times, diagnostics sha, alternative times / errors, dates -> v1.0.2; record the results here.
6. `python tools/make_upload.py --check 404488`, then `python tools/make_upload.py 404488`; commit only #404488 paths;
   push. Author uploads, then `python tools/make_upload.py --mark-uploaded 404488`.
7. Still open for the author: port the watch-loop fix to the 13 tasks listed in section 9.
