# Task #404510 — masked-aftershock-triggering (PROJECT_LOG)

## 1. Brief (2026-11-08)

Author's brief: study #393474 (call-salience-dispersion) in depth and build a new task strongly similar in
mathematical structure, reasoning and complexity with a meaningful new challenge (closely related variant or
cross-domain adaptation); adversarial difficulty first; complete task with reference, independent verifier, tests;
no model evaluations, no benchmark credits; latest project instructions; maximum parallelism (all cores free).
instruction.md: drafted by Claude (memory `claude-drafts-instructions`), every sentence listed for disclosure.

Session start: `make_upload.py --check all` run. Other tasks' open refusals (PLATFORM COPY AT RISK: 381774, 381775,
392739, 392762, 393474, 393492, 393534, 393540, 394683, 404444; REFUSED: 404460 and others; UPLOAD STATUS UNKNOWN:
381730, 382828, 382838, 382876, 390027, 392869, 392870, 392871, 393406, 393413, 393490) reported to the author, not
touched. No stale jobs of other sessions were running (checked: no python / docker processes).

## 2. What #393474 is (studied: instruction, README, PROJECT_LOG, estimate.py, generate_data.py, tests)

Three-species linear Hawkes process of call times (truncated power-law delay), unlabelled co-evoked clusters within
2 s, a hidden activity level of unstated form, and a hidden per-call salience of unstated law (offspring
overdispersion). Scored: response matrix, spectral radius, realised response fractions, salience variance. Reference:
stochastic EM over every call's latent cause, collapsed salience, FFBS level. Difficulty: Poisson-offspring models
cannot produce the variance; slow mixing from a Poisson start.

## 3. Idea (Phase 1): cross-domain adaptation (Approach B) to statistical seismology

Why not another acoustic variant: six acoustic siblings exist (393534, 393474, 381774, 392739, 404444, 404460) and
the near-copy incident (#392708 refused as a re-skin of #393534) makes a seventh risky; the free acoustic cruxes left
(cause-dependent productivity) were weakly identified on paper.

Kept from #393474 (mathematical structure): a self-exciting cascade with a truncated power-law (Omori-Utsu) delay, a
hidden persistent exogenous level of unstated form, latent events and latent parents, stochastic EM with FFBS.

New crux: **short-term aftershock incompleteness (STAI)**. After a large earthquake the network misses smaller events
(Helmstetter, Kagan and Jackson 2006: completeness magnitude M - 4.5 - 0.75 log10(t days)); the missed events still
trigger aftershocks (Sornette and Werner 2005: undetected events bias apparent clustering and background). The
observation process depends on the hidden cascade itself (TASK_DESIGN_PROMPT 1b): detection is suppressed exactly
where the cascade is densest, and the unobserved events keep driving it. Defaults that fail: ETAS on the recorded
catalog; raising the completeness magnitude; thinning the intensity by detection while letting missed events not
trigger (common approximation). Scored: productivity exponent alpha, b-value, Omori p, realised triggered fraction of
the complete catalog, realised number of missed events. Truth by construction (cluster representation).
Public overlap: none (no ETAS / seismology task in the approved public set, `dev/shared/repo_audit/readmes`).

## 4. Kill-fast prototype (`dev/task-404510/proto/`, 2026-11-08)

`sim.py` (ETAS, truncated GR, truncated Omori, hidden level, STAI) and `fit_naive.py` (deterministic EM, Numba).
- STAI effect (spec b, 21 % missed): naive alpha 1.10 vs 1.82 complete-catalog fit (truth 1.9). Spec a: 1.08 vs 1.46.
- Level effect: constant-background fit on the COMPLETE catalog n 0.78 / 0.81 vs truth 0.65 / 0.60.
- Information wall with p = 1.1 (complete catalog, correct model, no level): triggered fraction -0.05 / -0.08, p +0.05:
  the flat tail trades off with the background. With p = 1.3: triggered fraction -0.012 / -0.014, alpha within 0.007,
  p exact (`w2_*.json`). Decision: generated p 1.21-1.38.

## 5. Go/no-go (2026-11-08): GO

Design: 10-year catalogs, M >= 2.0 (24k-31k events), truncated GR to M 7.0, b 0.92-1.08, alpha 1.38-1.90,
branching ratio 0.52-0.66, c 0.002-0.012 d, p 1.21-1.38, horizon 100 d, STAI delta 3.9-4.6, kappa 0.66-0.88
(Helmstetter: 4.5 / 0.75), level forms jump / semi-Markov / shot-noise fluid pulses.

## 6. Build log

- Generator `tests/generate_data.py`; verifier adapted from the template by a subagent (40 checks:
  4 global + 6 per dataset, CTRF names in the test file); control harness ported from #393474 by a subagent
  (`dev/task-404510/evidence/`).
- Reference `solution/estimate.py` (SEM): parent Gibbs, invisible sub-cascades, FFBS level, (delta, kappa) from the
  feasible boundary of the sharp magnitude edge (recovered 4.294 / 0.800 for truth 4.3 / 0.80 on a validation file).
- **Bug 1 (generator, found by a frozen-truth diagnostic):** parent indices were not remapped after sorting by time.
  The truth (triggered flag, missed count) was unaffected; diagnostics using parents were invalid. Fixed.
- **Bug 2 (reference, invalid Gibbs block):** the first sampler removed the childless hidden events and redrew them
  as a Poisson process. Not a valid conditional: a hidden event whose children were all childless becomes childless
  after the move without belonging to the redrawn block, so the move is not reversible. Frozen at the true parameters
  it converged to 2593 / 2628 missed events for true 3117 / 2905. Fix: the block is every hidden event without a
  recorded descendant (whole invisible sub-cascades); given the visible core these form a Poisson cluster process,
  sampled exactly by proposing roots on the masked region and keeping a root's forward-simulated cascade only if every
  descendant is hidden. Frozen check after the fix: 3102 / 2905 (truth 3117 / 2905), triggered fraction 0.640 / 0.470
  (truth 0.638 / 0.472).
- **Identifiability fix (stated class narrowed before any shipped file existed):** with the persistence bound
  corr >= 1 - u / 5 days and shot-noise pulses decaying over 10 days, the two correct methods disagreed in opposite
  directions on validation hidden_2 (triggered fraction 0.676 reference, 0.456 independent, truth 0.576; p 1.21 /
  1.61 / 1.32): fast pulses trade off with long-tailed triggering. Bound tightened to 1 - u / 20 days; generated
  levels slowed (jump / semi-Markov tau 30-50 d, shot-noise decay 25-35 d). Validation files regenerated (seed offset
  1, never shipped).
- **Scored set narrowed (before any shipped file):** on the slowed-level validation hidden_2 the two correct methods
  agree on alpha (1.523 / 1.557, truth 1.55), b and the missed count (2022 / 2096, truth 2099), but bracket the truth
  on the triggered fraction (0.644 / 0.547, truth 0.602) and differ by 0.16 on the Omori exponent p (1.267 / 1.428,
  truth 1.32). p trades off with the slowly varying level and is dropped from the scored outputs (no fair tolerance:
  0.16 is most of its range); the triggered fraction stays, with the tolerance the calibration gives. Output contract:
  `alpha`, `b_value`, `triggered_fraction`, `missed_events` (verifier, estimators, harness updated).
- Correct alternatives: `independent.py` (self-contained; free-rate 8-state HMM level by Baum-Welch, offspring-thinning
  proposals of the invisible sub-cascades, direct threshold lookup, Monte Carlo kappa criterion, L-BFGS-B M-step) and
  `exact_variant.py` (the reference with tightened approximations and other seeds; NOT independent).
- Negative science controls: `control_sem.py` (naive, thinned, nolevel, smoother_w2, smoother_w20, highcut).
- Physical premise: draft table `dev/task-404510/premise_table.txt`; strict check-10 review by a read-only subagent
  started before the shipped files are generated.

## 7. instruction.md: drafted by Claude (author's standing choice) — disclose every sentence

Every sentence of `tasks/task-404510/instruction.md` is Claude-written (draft 2026-11-08; XX = numbers filled after
the calibration). The execution-limit, sandbox, reset, package, variant-13 and closing sentences reuse the wording of
the accepted #393474 / #404444 instructions; the rest is new. In order:
1. Title "Earthquake Triggering in a Catalog with Short-Term Aftershock Incompleteness and Aseismic Forcing".
2. Development data paragraph (paths, 3650 days, no ground truth).
3. File paragraph: `catalog.csv` columns, resolution, M >= 2.0; `record.csv`; no event before `start`.
4. Background paragraph: mu L(t), forcing level of unspecified form, exogenous, mean 1, stationary, sd <= 0.9 mean,
   corr >= 1 - u/20.
5. Triggering paragraph: K e^{alpha (M0 - 2)} g, truncated Omori-Utsu to 100 days, bounds on alpha, c, p, branching
   ratio, triggered events trigger. Final bounds (narrowed in section 10): 1.3 <= alpha <= 1.95,
   0.001 <= c <= 0.015 days, 1.2 <= p <= 1.4, branching ratio 0.5-0.7.
6. Magnitude paragraph: truncated Gutenberg-Richter 2.0-7.0, b in [0.9, 1.1] (final), independence.
7. Incompleteness paragraph: "Events can be missing from the catalog after a larger event." (hedge "small" removed),
   the display formula; delta in [4.0, 4.8], kappa in [0.65, 0.9] (final); unrounded magnitudes; every other event
   in the catalog; missing events trigger.
8. Deliverable paragraph: exactly five keys and their meaning; the fifth, `hidden_parent_fraction` ("a number between
   0 and 1 estimating the share of catalog events whose triggering event is missing from the catalog"), added
   2026-11-08 (section 11); `omori_p` removed earlier (section 6).
9. Additional-datasets / execution paragraph (393474 wording, this task's counts).
10. Packages sentence (393474 wording).
11. Accuracy paragraph (absolute bounds 0.085 alpha, 0.015 b_value, 0.08 triggered_fraction, 0.005
    hidden_parent_fraction; relative 0.145 for missed_events), variant-13 sentence, closing line.
Size sentence (paragraph 9): "between 23,500 and 29,000 catalog events, at most 0.98 times as many as the largest
development dataset" (measured: hidden 23,575-28,928, dev max 29,668).

## 8. Check-10 review (read-only subagent, 2026-11-08): FAIL as drafted -> revision 2 (before any shipped file)

Findings and fixes: masking-duration row wrong (recomputed per file: M6 3-15 h, M7 3-15 d); delta re-centred on the
southern California calibration (4.15-4.65, kappa 0.70-0.84; was 3.9-4.6); four citations corrected (Peng et al.
2007 JGR 112 B03306; Enescu et al. 2009 BSSA 99(2A); Hardebeck 2013 is USGS OFR 2013-1165-S, now not cited; Omi et al.
2013 Sci. Rep. 3:2218 and 2014 GRL 41:850), Bettinelli (periodic loading) dropped; 100-day horizon justified by
fast-slipping faults (Toda and Stein 2018) with the per-file mass beyond it (2.5-10.3 %); level forms recast from
'jump / semi-Markov redraws of the whole region' (no physical process) to a baseline plus Poisson transients:
swarm episodes (boxcars), fluid-pressure pulses (exponential decay), aseismic-slip transients (raised cosine);
idealisations stated with measured sizes (facts.py): sharp cut (real detection width 0.1-0.3), masking by catalog
events only (0 events change on every validation file), region as one point (2.5-6.7 % of missed events outside
the masking event's cascade), M 7 cap (mean productivity +0.4..35 % without it), no pre-record events (13-45
events), exact magnitudes. hidden_3 alpha 1.90 -> 1.85 (closer to beta made the M 7 cap dominate). Table:
`dev/task-404510/premise_table.txt` (revision 2). Validation files regenerated (seed offset 1).

Relation to #393448 (alarm-lockout-cascades, removed as done; its README is the README template): that task's crux
was a fixed per-type re-annunciation lockout whose suppressed alarms still trigger. #404510 shares the idea that
unrecorded events are parents, but the masking here is magnitude-dependent (only smaller events, threshold decaying
in log-time after each catalog event), interacts with magnitude-dependent productivity (it biases alpha and b), and
the exact treatment is a block of invisible sub-cascades; domain, data, scored quantities and code are new.

## 9. Shipped files, calibration queue, harness fixes (2026-11-08)

- Shipped files generated from the pre-registered seeds (dev 71-73, hidden 7101-7106) after revision 2: hidden
  catalogs 23,575-28,928 events (largest development set 29,668: ratio 0.975), missed events 167-2,505.
- Validation (seed offset 1, final specification, reference): alpha errors -0.032..+0.020, b -0.013..+0.013,
  triggered fraction +0.009..+0.054 (largest on the fluid-pulse files), missed -11.3..+8.7 %; `independent` on
  hidden_4: triggered fraction -0.036. The two correct methods bracket the triggered fraction (reference high,
  independent low); a random-walk level prior in the reference changed hidden_2 by 0.002 only (not adopted).
- Runs moved out of OneDrive (`C:/Users/abdul/runs404510/`): three runs failed with "Bad file descriptor" opening
  freshly copied inputs under OneDrive sync; the lane script retries a failed job once.
- Harness bug 1: the methods run two chains with spawn multiprocessing; through a runpy entry point the spawned
  workers could not import the method module (the module path was added after the pool was created) and the
  stubs had no `__main__` guard. Fixed in control_sem / exact_variant / independent (module resolved before the
  pool) and in the stubs, including the verifier's live-alternative stub in run_controls.py.
- Harness bug 2: `highcut` (about 300 events of M >= 4) drove the (c, p) search to p -> 1 (zero normaliser);
  control_sem rejects such steps. The same guard is to be added to the reference after the calibration (it only
  changes runs that would otherwise crash).

## 10. Calibration (2026-11-08) and the narrowed stated class

18 fits on the shipped hidden files (reference, independent, exact_variant; `calibrate_table.py`,
`solution/evidence/calibration_table.txt`). Worst errors: alpha 0.0675 (independent hidden_3), b 0.0091 (independent
hidden_3), triggered fraction 0.0621 (independent hidden_2), missed events 11.59 % (exact_variant hidden_4, the file
with only 167 missed events). Rule: smallest multiple of 0.005 at least 1.25 x the worst error: TOL_ALPHA 0.085,
TOL_B 0.015, TOL_F 0.080, TOL_M 0.145 (relative). Systematic part: the reference reads the triggered fraction high
(+0.002..+0.039), independent low (-0.010..-0.062): the background / triggering split under a slow level is the
least identified quantity; the tolerance covers both.

Stated class narrowed to the generated ranges plus margin (instruction): alpha 1.3-1.95, c 0.001-0.015 d, p 1.2-1.4,
branching ratio 0.5-0.7, b 0.9-1.1, delta 4.0-4.8, kappa 0.65-0.9 (generated 1.38-1.85, 0.002-0.012, 1.21-1.38,
0.52-0.66, 0.92-1.08, 4.15-4.65, 0.70-0.84). Class-edge files (`edge_specs.py`): edge_A (p 1.2, c 0.015, pulses at
the persistence bound, level sd/mean 0.9) and edge_B (alpha 1.95 with b 0.9, branching 0.7, delta 4.0, kappa 0.9;
6,685 missed events of 24,227) queued for the reference.

Reference changes after the calibration, both output-preserving: the (c, p) objective rejects degenerate steps
instead of raising (`cp_safe`), and the time guard is 540 s (was 480; it did not fire in any calibration fit, which
ran with fixed sweeps).

## 11. Controls (science, replay inputs; computed outside the verifier, 100 sweeps)

First results: naive alpha 1.277 / 1.139 / 1.471 for truth 1.70 / 1.55 / 1.85 (errors -0.38..-0.42, 4.5-5 x TOL_ALPHA).
Full set of the cheap controls (shipped files): naive alpha -0.38..-0.42 on five files (hidden_4: -0.10), missed 0;
highcut (M >= 4.0) alpha -0.85..+0.16, triggered fraction 0.19-0.35 (truth 0.46-0.65), missed 0.
**thinned PASSED all six files** (alpha within 0.058, triggered fraction within 0.04, missed within 9 %): at these
parameters the hidden events' own triggering is second order for the four scored quantities (the hidden events are
small, so their productivity is low), and the thinned-intensity approximation is as good as the calibrated
tolerances. This is the kill-fast test that should have run in Phase 1 (lesson for the design prompt: test the
"approximately correct" shortcut, not only the naive ones, before the build).

**Decision (same day, before any upload):** add the quantity that measures the crux directly, the share of catalog
events whose direct trigger is missing from the catalog (`hidden_parent_fraction`; Sornette and Werner 2005's
"apparent background" bias). True values 0.23-1.41 % on the hidden files (54-345 events); every model in which missed
events do not trigger reports 0 by construction (naive, highcut, thinned: their stored outputs carry 0, no rerun).
Data files byte-identical (sha256 checked), ground_truth.json gains the field; the reference, independent,
exact_variant and the level controls are re-run with the new output (`C:/Users/abdul/runs404510/k0b`); verifier
40 checks (4 + 6 x 6; first written as 46 by a counting slip, corrected after the P stage collected 40). Open risk, stated: a thinned fit with a post-hoc first-order count of the hidden events'
recorded children was not built as a control.

## 12. Final calibration and controls with five quantities (2026-11-08, `k0b`, 200 sweeps for the correct methods)

Re-run of every correct method and level control with the new output (lane6.sh, two lanes, 4 threads on 2 physical
cores, ETAS_GUARD=3000 so the guard never fired; every chain 200/200 sweeps). Same seeds: the earlier
four-key worst errors are reproduced to 4 decimals.

Tolerances (`calibrate_table.py`, 18 fits: reference, independent, exact_variant on the six hidden files):
TOL_ALPHA 1.25 x 0.0675 = 0.0844 -> 0.085 (independent hidden_3); TOL_B 1.25 x 0.0091 -> 0.015; TOL_F
1.25 x 0.0621 -> 0.080 (independent hidden_2); TOL_M 1.25 x 0.1159 = 0.1449 -> 0.145 (exact_variant hidden_4);
TOL_H 1.25 x 0.0016 = 0.0020 -> 0.005 (independent hidden_2). TOL_H set in test_state.py (PROVISIONAL removed),
docstring rule extended; instruction placeholder XX -> 0.005 (instruction edit, disclose).

Controls (files passing all five bounds, of 6): naive 0, thinned 1 (hidden_4, truth h 0.0023 < TOL_H), nolevel 0,
smoother_w2 2, smoother_w20 4 (fails hidden_1, hidden_2 on alpha and triggered fraction), highcut 0. Every control
scores 0. A constant hidden-parent answer cannot pass (truths 0.0023-0.0141 span more than 2 x TOL_H).

Post-hoc shortcut (the open risk of section 11), best case: thinned fit + first-order count of the hidden events'
recorded children computed from the TRUE alpha, b, branching ratio and missed count (`posthoc_bound.py`): overshoots
2-3 x on five files (errors 0.009-0.024 > TOL_H; hidden_4 0.0016). Most children of a hidden event fall into the same
masked window and are hidden too; only simulating the hidden cascade through the masking rule gives the share.

Alternatives vs reference (max over the hidden files): exact_variant 0.016 / 0.0004 / 0.015 / 2.1 % / 0.0004;
independent 0.050 / 0.0009 / 0.101 / 5.6 % / 0.0028 (alpha / b / triggered / missed / h). Weak point, stated in the
README: on hidden_2 the reference (+0.040) and independent (-0.062) bracket the triggered-fraction truth and differ
by 0.10, more than TOL_F; the level/triggering split is the least determined quantity.

Edge files (reference, `edge_results.txt`): edge_A errors -0.009 / +0.010 / +0.008 / +4.0 % / +0.0003; edge_B
+0.024 / +0.005 / +0.018 / +2.6 % / +0.0010: all within the tolerances. edge truth regenerated with the h field
(data byte-identical).

Timing (outside Docker, two lanes on 2 physical cores): reference 273-644 s per file, independent 329-773 s,
exact_variant 248-1096 s: only meaningful under that contention; the verifier runs below are the timing evidence.
The five oracle verifier runs and the live alternatives are therefore run one stream at a time (only replay
controls alongside), so that the 540-s guard does not fire and the five runs are identical.

## 13. Docker validation (2026-11-08)

Images built from the final folder. Stage P: collection error -> exit 2, session bound -> 124, SIGTERM -> 143,
SIGKILL -> 137, each with reward.txt = 0 and no reward.json; read-only probe PASS; regeneration byte-identical
(12 hidden files + ground_truth.json, 6 development files). Light controls (25: baselines, exploits, contract,
probes, the six replayed science controls): every reward as expected, 40/40 CTRF records each.
Offline oracle run (agent image, --network none): exit 0, 947 s, artifact sha256 equal to solution/estimate.py.
Verifier run 1 was interrupted by a power loss of the laptop (the container was suspended mid-run, then removed:
docker exit 137 after 10,025 s wall time); it is discarded and repeated on the same artifact after runs 2-5.
Runs 2-5 and the repeated run 1: reward 1 each, 40/40 checks, 40 CTRF records with distinct names and no retries,
identical outcomes, byte-identical diagnostics.json (sha256 bf45918f...), 1,619-2,499 s per run. The Docker values
differ slightly from the Windows calibration fits on hidden_3 (alpha 1.8921 vs 1.8943; platform floating point in
the stochastic path), identical across the five verifier runs.
Live alternatives (one stream): independent reward 1, 1,871 s, worst 0.069 / 0.009 / 0.060 / 10.7 % / 0.0016
(alpha on hidden_3 0.0686, above its calibration fit 0.0675, within TOL_ALPHA); exact_variant reward 1, 2,807 s,
worst 0.034 / 0.008 / 0.033 / 11.6 % / 0.0016. Isolation check ALL PASS. compare_runs: ALL AS EXPECTED (27 graded).
README completed (controls table from control_results.json via controls_table.py); make_upload --check 404510 OK.
Shipped evidence: solution/evidence/ (scripts, txt records, determinism/run_1..5, alternatives/, control_results.json);
the shipped final_validation.sh has the local repository path replaced by <repo> / $REPO.
Not run (author's decision): blind / model trials.

## 14. Pre-upload review (read-only subagent, 2026-11-09) and PAUSE by the author

Zip built and `make_upload --check 404510` OK, but the REVIEW_CHECKS pass found a difficulty defect. **Do not upload
the current zip.**

**Hidden-parent crux does not separate** (`dev/task-404510/evidence/posthoc_sim.py`, `posthoc_sim.txt`): thinned
fit + forward simulation of the stated model at the TRUE specification (40 fresh realisations per hidden spec), the
ratio r = h / (missed / N) times the thinned control's own missed count, passes TOL_H = 0.005 on 6/6 files (worst
0.0023); even the unconditional simulated mean share passes 6/6 (worst 0.0050). At 0.003 the ratio version still
passes 6/6; at 0.002 it fails only hidden_5 by 0.0003 (hairline). Cause: at the shipped parameters (0.7-9.3 % missed)
the hidden events' own triggering is second order, so thinned already gets the four other quantities right and the
fifth follows from simulation. The README claim "only the hidden cascades themselves give the share" is false.

Other review findings to fix on resume (any path):
1. smoother widths bracket the truth (w2 biased one way, w20 the other): middle widths 5 / 10 / 40 days run as
   controls (k0b, lanes started 2026-11-09; results in k0b/lane_results.txt, tags smoother_w5/w10/w40).
2. README claims resting on unshipped records (frozen-truth 10-17 %, 5-day-bound 0.22, 7 of 3,117, "a third of the
   first day after an M 6"): ship as .txt or delete; remove development history from the README.
3. Guard description: calibration ran with ETAS_GUARD=3000; live exact_variant was cut by the 540-s guard; the live
   independent alpha error 0.0686 gives 1.25 x 0.0686 -> 0.090 under the rule (include live fits or say why not).
4. Report max per-file oracle wall time in the verifier (guard margin on slower hardware).
5. Physical premise: catalog rate justified by the whole southern California network vs "one compact region".
6. Triggered fraction: correct methods differ by 0.099 on hidden_2 (> TOL_F): identifiability statement needed.
7. instruction.md:27 first sentence is padding (restated by the next).
8. Single-valued generator facts not stated (level floor b0 >= 0.45 structure, N_TARGET = 28000).
9. README mentions "#393474" and "GPT-6's estimator on a sibling task" (similarity pointers); README 300 lines vs
   budget 40-90; stale numbers (1.8 % -> 1.9 %, 2.1 % -> 2.2 %, generator docstring D 30-50 vs 35-50).

**Author's decision (2026-11-09): pause the task.** Options offered: (a) redesign with stronger masking (10-25 %
missed) so the hidden triggering is first order for the main quantities (new data, recalibration, all Docker runs:
~10-12 h); (b) ship with the weakness disclosed (~1-2 h, higher pass5 risk). Probe queued for option (a): the
thinned control on edge_B (27 % missed) and edge_A (k0b tags thinned_edge_B / thinned_edge_A).
State: nothing committed; uploads/task-404510.zip exists but is NOT to be uploaded (marked not uploaded).
Probe result for option (a), 2026-11-09 (thinned control, 200 sweeps, k0b): edge_A (281 missed, 1.3 %) thinned
passes everything (alpha +0.000, h -0.0029); edge_B (6,685 missed, 27.6 %) thinned fails alpha by +0.108 (TOL 0.085;
reference +0.024) and h by -0.037. Stronger masking makes the hidden triggering first order for alpha, but at 27 %
missed the margin is only 1.27 x TOL_ALPHA: a redesign needs every hidden file in that regime or stronger, and the
thinned + simulated-h shortcut must be re-tested there.
Smoother widths (review finding 1), 2026-11-09, 100 sweeps, shipped hidden files (files passing all five bounds):
w2 2/6, **w5 6/6, w10 6/6**, w20 4/6, w40 2/6. A generic kernel smoother of the background at 5-10 days, inside the
reference's own hidden-cascade machinery, passes the task: the level crux does not survive a generic estimator at a
middle width. Together with the thinned + simulated-h result the current design has no surviving crux; option (b)
"ship with disclosure" is therefore not viable as is. A redesign must make (i) the level structure matter at every
smoother width (faster or sharper transients within the stated persistence bound, or a bound that a smoother cannot
exploit) and (ii) the hidden triggering first order (stronger masking on every file), and re-test both shortcuts
plus their combination before any build.

## 15. Uploaded copy passed the platform (2026-11-09)

The author reports that the uploaded zip (sha256 b90702610dda..., built 2026-11-08) passes every platform check and
that both roster models failed pass5. Recorded with `make_upload.py --mark-uploaded 404510 --on 2026-11-09`.
Open risk for a later L2 / Auto Review: the uploaded README claims what section 14 contradicts. Line 28 says "only
the hidden cascades themselves give the share", but thinned + simulated h passes 6/6. Line 42 says an agent's own
checks cannot see the errors. The controls table reports the smoother only at 2 and 20 days, which fail; at 5 and
10 days it passes 6/6. The author decides whether to correct the README and ask for a rework.
