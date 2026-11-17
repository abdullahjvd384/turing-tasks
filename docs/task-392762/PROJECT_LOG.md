# Task #392762 — anticipated-block-reflexivity (PROJECT_LOG)

The slot's earlier task (#392762, deleted in commit 5289cebb with its folder, dev evidence and log) is not reused: a
new task under the cleared ID. Nothing of it was read or restored beyond the deletion commit message.

## 1. Brief (2026-11-11)

Author's brief: study #393492 (trade-burst-reflexivity) and build a new, highly challenging task strongly similar in
mathematical structure with a genuine new mathematical bottleneck ("closely related variant"), as #404460 and #392708
were built (approved). No model evaluations, no benchmark credits. Pull main first; maximum parallelism (12 cores
free); stale jobs of other sessions may be cleared (none were running at session start: no python process, Docker
Desktop was stopped and was started by this session). instruction.md: Claude drafts it (memory
`claude-drafts-instructions`), every sentence listed for disclosure (section 6).

Session start: `git fetch` (up to date, e76f8384); uncommitted edits of other sessions (CLAUDE.md, LESSONS_LEARNED,
REVIEW_CHECKS, make_upload.py, register.txt, dev/shared/*.py) left untouched.

## 2. Ideas (Phase 1)

Excluded as already used in this family (sibling READMEs / PROJECT_LOGs, memory `solved-crux-families`): bursts with
cause inheritance (#393492), cause-dependent response (#382876), role-dependent response (#392869), impact-weighted
marks (#392708), fast hedges inside the burst window (#393445), split orders (#394683), heritable burst propensity
(#404460); killed in #404460 / #392869 / #382876: size or generation productivity, publication batching, coarse
timestamps, inhibition, Neyman-Scott centres, duplicates, common / factor levels, per-decision responsiveness
(frailty), per-decision timing, heritable speed, cross-venue latency, level-modulated response (#404444).

Considered (argued, not built): thinned (unreported odd-lot) trades (q not identified); an unrecorded fourth venue
(latent-node Hawkes: weak identification, birth-death sampler too slow); state-dependent branching (level-modulated:
#404444); clock offsets between instruments (visible in a lag histogram).

**Chosen: anticipatory trades (a non-adapted cluster process).** An exogenous decision executed as a burst (a block:
a large outside order) is telegraphed before its first trade, and parties who see it trade ahead of it, 2 to 60 s
before (pre-hedging by dealers asked for a quote: ESMA 2022 / 2023, FX Global Code Principle 11; order anticipation
by fast traders: Hirschey 2021). Each anticipatory decision is one trade; its cause is a LATER decision; it evokes
reactions like every trade. Evoked decisions are never anticipated. Scored: the trade-level branching matrix
A = (I + M) B of #393492, its spectral radius, the endogenous fractions and (new) the anticipatory fractions.
Why it is a bottleneck: the process is not adapted to its own past, so no conditional intensity exists and the
intensity-based Hawkes likelihood every package uses does not apply; only the Poisson-cluster (branching)
representation gives a likelihood. Default attractor: a causal model explains a block as evoked by its anticipatory
trade (A cross-entries and the endogenous share inflated, the block's legs moved to "endogenous"), and cannot produce
an anticipatory fraction at all. Long diagnostic: separation rests on stated facts only (evoked decisions are never
anticipated; one burst law for exogenous and evoked decisions, so an excess of bursts right after a trade beyond the
burst probability is anticipation), and the sampler needs non-local factors (a single exogenous decision that gains its
first leg becomes a block and pays r_0, the probability of no anticipation; a block's exogenous/evoked choice carries
r_m of its anticipatory trades).

## 3. Kill-fast bench (`dev/task-392762/proto/`, 2026-11-11)

`gen.py` (four bench specs b1-b4: #393492-type model + anticipation, seeds 7101-7104, 34-60k trades), `ref.py` (new
stochastic EM over four roles with the anticipation factors; control modes `--antic none|bursts|exo`, `--nocomp`,
`--nolevel`), `v393492.py` (#393492's estimate.py unchanged), `evalb.py`, `runjobs.sh`; 28 fits, 12 at once,
110-230 s per fit. Worst |error| per file (A entry / spectral radius / endogenous / anticipatory fraction):

| method | b1 | b2 | b3 | b4 |
|---|---|---|---|---|
| reference | .012 / -.012 / .008 / .002 | .030 / +.016 / .012 / .006 | .013 / -.000 / .004 / .002 | .020 / -.010 / .013 / .004 |
| none (no anticipation) | .058 / +.144 / .166 / .121 | .071 / +.119 / .141 / .111 | .088 / +.129 / .151 / .114 | .062 / +.113 / .120 / .099 |
| v393492 (#393492's reference) | .058 / +.131 / .153 / .121 | | .086 / +.128 / .150 / .114 | .062 / +.115 / .122 / .099 |
| bursts (evoked bursts anticipated too) | .056 / +.094 / .106 / .040 | .046 / +.041 / .044 / .053 | .093 / +.102 / .133 / .043 | .046 / +.077 / .084 / .032 |
| nocomp (no r_0 factor) | .152 / -.221 / .215 / .024 | .088 / -.138 / .151 / .020 | .131 / -.191 / .204 / .016 | .092 / -.142 / .141 / .017 |
| nolevel | .018 / +.012 / .026 / .003 | .041 / +.030 / .027 / .008 | .030 / +.032 / .034 / .004 | .019 / +.021 / .026 / .002 |
| exo (every exogenous decision anticipated) | .011 / -.001 / .013 / .010 | .028 / +.024 / .022 / .001 | .013 / +.006 / .006 / .010 | .025 / -.013 / .016 / .009 |

## 4. Go/no-go (2026-11-11): GO

Information wall passed (reference within .030 / .016 / .013 / .006). The causal model (and #393492's own reference)
misses the spectral radius by +0.11 to +0.14, f by 0.12 to 0.17 and a by 0.10 to 0.12 on every file; anticipating
evoked bursts too misses f by 0.04 to 0.13; dropping the no-anticipation factor r_0 (a natural sampler mistake)
misses f by 0.14 to 0.22. Two honest negatives: anticipating every exogenous decision (singles too) is accurate, so the
"blocks only" clause is not needed for the scored quantities (the identifying clause is "evoked decisions are never
anticipated"); and the level is a nuisance, as in #392708 (no level: f off 0.026-0.034). Neither is claimed as a crux.

## 5. Build (2026-11-11)

- `tests/generate_data.py` (new code on #393492's model + anticipation): 3 development specs (seeds 61-63), 6 hidden
  (6201-6206), pre-registered before any fit on them; level forms jump / logou / semimarkov; burst laws poisson / geom /
  fixed with delay shapes exp / unif / beta; anticipation count laws poisson / geom / zero-inflated (means 1.5-2.2,
  variance <= 7.04), lead shapes unif / beta / truncated exponential on [2, 60] s; leg and anticipation instrument
  matrices with unequal off-diagonals (no unstated symmetry). Exogenous decisions simulated to end + 60 s (blocks just
  after the record leave anticipatory trades inside it; stated). One rescale before any fit: hidden_3 base rates x 0.88
  (45.8k -> 39.6k trades). Hidden files 31,243-42,611 trades (ratio 1.115 to the largest development file, 38,237);
  anticipatory shares 7.3-19.2 %, endogenous 0.23-0.66, spectral radius 0.30-0.63.
- `solution/estimate.py` (new code): the bench reference cleaned, pluggable level model, 400 sweeps, seed 0.
- `solution/evidence/alternatives.py`: alt_ar (log-AR(1) level, full 41-point transition, 320 sweeps, seed 23) and
  alt_mmpp (free 8-state MMPP, counted fractions, 360 sweeps, seed 11), both on the reference's role sampler.
- Verifier: `dev/shared/verifier_template/` copied (Dockerfile, test.sh, isolate_packages.py verbatim); test_state.py
  adapted in the task-specific parts only by `dev/task-392762/port_verifier.py` (3-key contract with the
  endogenous + anticipatory <= 1 rule, four accuracy checks per dataset, data files trades.csv / record.csv).

## 6. instruction.md: drafted by Claude (author's standing choice) — disclose every sentence

Written fresh for this task (not an edit of #393492's text; the burst and level paragraphs follow the repository's
current stated-class wording of #392869, adapted). The execution, sandbox, package, pass/fail (variant 15) and closing
sentences are the repository's required wording. Paragraphs, in order:
1. Title "Reflexivity with Anticipated Blocks".
2. Objective first: estimate the trade-level branching matrix of trading that reacts to earlier trades, the
   endogenous share and the share of trades that anticipate a later block; development paths; no true values.
3. Files: trades.csv (time, instrument; seconds after midnight of day 1, ms, non-decreasing; labels 0-2), record.csv
   (start / end = 0 / 2592000); complete record; no trade before start; trading continues after end.
4. Decisions: one per trade, unmarked; primary trade = first trade; three kinds (exogenous, evoked by one earlier
   trade = parent of every trade of the decision, anticipatory); kind of each trade = kind of its decision.
5. Bursts: exogenous or evoked decisions; further trades on any instrument 0.01-2 s after the primary (true clock, ms
   clause); further trades never have further trades; one count law for every primary instrument and both kinds,
   variance <= 10 (generated <= 4.26); instruments and delays independent given the number, instrument law may depend
   on the primary's instrument, one delay law.
6. Blocks and anticipation (new): block = exogenous burst; a random number of single-trade anticipatory decisions
   2-60 s before its primary (true clock, ms rounding), any instrument; block = cause; no other decision anticipated
   (evoked decisions, exogenous singles), anticipatory decisions never bursts; one count law whatever the block's
   instrument and number of further trades, variance <= 10 (generated <= 7.04); instruments and leads independent
   given the number, instrument law may depend on the block's primary instrument, one lead law; blocks after end can
   leave anticipatory trades inside the record.
7. Laws not given, may change between datasets, independent of time and level; decisions independent.
8. Exogenous rate L_i(t) s_i(t): shape identical every day, max / min <= 1.8 within an hour (generated 1.704) and
   <= 1.12 within 10 minutes (generated 1.094); level form withheld, exogenous, one law for three independent levels,
   log-normal at every t, SD <= 0.9 x mean, corr >= 1 - u/1200 for u >= 30 s.
9. Evocation: every trade of any kind and place evokes the same way; summed rate increments B[i][j] g_j; kernel family
   and ranges; A[i][j] = expected endogenous i trades whose parent is one given j trade, every trade of evoked
   decisions counted.
10. Deliverable: estimate.py, helper files, command, three keys ("entry j of inner list i"), fractions sum <= 1.
11. Additional datasets: 29,000-44,000 trades (generated 29,315-43,409), at most 1.15 x the largest development file
    (1.146); limits, sandbox, reset, exit status, read-only (required wording).
12. Packages incl. the permitted dependencies (required wording).
13. Accuracy paragraph: errors against true A, its spectral radius recomputed from the submitted matrix, realised
    shares; the four bounds (from calibration); variant-15 sentence; closing line.

## 7. Physical-premise review (read-only subagent, strict check 10) and respecification (2026-11-11)

Run on the generator and `dev/task-392762/premise_draft.txt` after the first shipped files (seeds 61-63 / 6201-6206)
were generated. Verdict FAIL, one BLOCKING issue: the anticipation-instrument matrices put 45-80 % of anticipatory
trades on another instrument (same-instrument probability 0.20-0.55), while pre-hedging and order anticipation act
mainly in the block's own instrument. Fix (data): same-instrument probability 0.50-0.80 in all nine specifications,
unequal off-diagonals kept; the instruments told as one token against three quote assets. Because reference results
on the first shipped files had already been read (calibration fits running), the respecified sets got NEW
pre-registered seeds (development 64-66, hidden 6211-6216); every fit on the old data is superseded
(`dev/task-392762/superseded/cal_v0_oldseeds/`, not used for any number). New shipped files: hidden 29,315-43,409
trades (1.146 x the largest development file, 37,884), anticipatory shares 7.6-18.1 %, endogenous 0.23-0.65,
spectral radius 0.299-0.625; no rescale. Old numbers in section 5 (31,243-42,611 trades, 1.115) describe the
superseded first generation.
WORDING fixes taken into the README premise paragraph and table (data unchanged): the story is pre-hedging by the
dealers asked to quote (RFQ), with the 2-s floor as the request-to-print round trip and the 60-s cap as the request's
time-to-live (both labelled assumptions, with the shares near each edge); Hirschey 2021 cited for the tens-of-seconds
horizon only (verified: 30 s); count tails stated (at least 6 in up to 10.6 % of blocks; a pre-hedger may split its
hedge into several single trades); single-trade anticipatory decisions justified by proportionate, top-of-book sizing
(ESMA 2023); "every quote request ends in a block" stated as an idealisation (the false fallback "or such trades
count as exogenous" deleted); a block defined as any exogenous burst (2+ trades within 2 s) printed through the RFQ
facility, anticipation independent of its size; leg-count quantiles instead of "1-8 legs"; dev ranges bracketed;
anticipatory trades per block trade 0.36-0.58; spectral radius 0.299-0.625; record edges stated.

Also: `alt_ar` stalled under 12 parallel fits (cache thrashing of the 41 x 41 dense filter); the transition is now
banded (entries below 1e-17 of the column maximum skipped, exact to double precision): 0.12 s per level update.

## 8. Class-edge attack: a mixing trap in the reference, and the blocked pair move (2026-11-11)

Calibration batch on the respecified data (99 fits + 4 edge fits, `superseded/cal_v1_nopair/`): every hidden / dev fit
of the three correct methods within A .029, rho .022, f .029, a .013. The edge specifications
(`solution/evidence/edge_specs.py`: edge_1 = all c = 2 s, gamma at both bounds, the least bursty law, the heaviest
anticipation count the variance bound allows (geometric mean 2.7, variance 9.99) with leads piled at the 2-s floor
(beta(1, 6)), level at both bounds; edge_2 = leads piled at the 60-s cap, large bursts) showed edge_2 fine but
edge_1 FAILED for the reference: A .064, rho +.050, f +.063, a -.052 (both realisations). Diagnosis: a mixing trap of
the single-site sampler, not an identifiability gap: 'block z evoked by its anticipatory trade x' and 'exogenous
block z anticipated by x' are both likely, but the only single-site path between them goes through 'z exogenous and
not anticipated' (weight r_0 ~ 0.27 against B g(lead) with g large near 2 s when c = 2 s). Fix (method defect, not
tuning): `pair_pass`, after every sweep an exact blocked Gibbs update of (role of z, role of x) for every burst
primary z and every single trade x 2-60 s before it (z's role with x's summed out, then x's given z's). A first
version chose the pairs from the CURRENT roles of z and x (z evoked by x, or z with exactly one anticipatory trade x):
that is not a valid block update (the block selection depended on the values updated) and made edge_1 worse
(a -0.16); the shipped version selects pairs from times and other trades' legs / anticipatory trades only. edge_1 k0
with the fixed reference: A .021, rho +.006, f +.013, a -.014 (78 s). Every fit that uses estimate.py was re-run with
the fixed code (`jobs_v2.txt`, 79 fits); none (mode 0, no pair pass, identical RNG stream), v393492 and the smoothers
were kept. Tolerances come only from the re-run fits, with the rule fixed before any result.

## 9. Calibration v2, pre-upload review (read-only subagent) and fixes (2026-11-11)

v2 calibration (with pair_pass; `superseded/cal_v2_linbins/`): 48 correct-method fits worst A .028 / rho .024 /
f .018 / a .0078 -> tolerances by the pre-registered rule TOL_A 0.035, TOL_RHO 0.030, TOL_F 0.025, TOL_AF 0.010
(filled into tests/test_state.py and instruction.md; the tests did not change after this point). All controls failed
6 of 6 files (none / v393492 10-18x, bursts 3.9-10.6, nocomp 4.2-7.1, nolevel 1.21-1.47, noinherit 5.9-13,
smoothers >= 10). Docker streams started (stream P: fault probes, read-only probe, exit-path isolation incl. limit
paths ALL PASS; tests/ unchanged since, so it stands); streams A / B stopped after the reference changed (below).

Pre-upload review (REVIEW_CHECKS item by item, CLAUDE.md rules): 5 BLOCKING, 8 MINOR. Sampler (sweep, pair_pass,
M-step) checked correct. Fixes:
1. BLOCKING, reference outside the anticipatory bound at the class edge (edge_1 a .012-.014 > TOL_AF). Factorial
   (`dev/task-392762/edge_factorial.py`, one edge property relaxed at a time): relaxing the lead shape or the kernel
   scale brought a to .007-.010, relaxing the level did not. Cause: the 12 uniform lead bins (4.8 s) were too coarse
   where the lead density and the kernel (c = 2 s) are steep near the 2-s floor. Fix (method): 16 log-spaced lead
   bins (0.47 s wide at the floor). Raising the count caps 15 -> 30 was tried first and made edge_1 worse (reverted;
   the cap was not the cause). With the log bins edge_1 a .010 / .0098, but with the level off its bounds still .014 /
   .015. The instruction now states the anticipation mean bound (at most 2.5; generated 1.50-2.20; the old edge_1 had
   2.7) and the edges moved to it: edge_1 = mean 2.5 (variance 8.75), edge_3 = edge_1 with the level off its bounds,
   edge_2 regenerated inside the stated trade range (base rate 0.00085; 40,554 / 43,038 trades). At that boundary the
   anticipatory error still varies between realisations (lin bins: .006-.016): disclosed in the README Identifiability
   paragraph; no tolerance was changed.
2. BLOCKING, no structurally independent comparator: both alternatives share the reference's role sampler. NOT
   built (time); the README states exactly what they share, as #392869 does; listed as an open risk (section 11).
3. BLOCKING, unstated ordering: the own-instrument entry is the largest in every row of both instrument matrices.
   Stated: further trades on the primary's instrument with probability at least 0.6, anticipatory trades on the
   block's instrument with probability at least 0.5 (ledger items 5, 9).
4. BLOCKING, README claims without shipped evidence: `exo` added as a replayed control (expected 0); control_margins.py
   prints the margins without the anticipatory check; the "reproduces every rate" sentence deleted.
5. BLOCKING, plot ratio range corrected (1.3 to 1.9 inside 2-60 s).
6-9. Instruction: independence conditional on the primary's / block's instrument and of the block's further trades;
   "decisions executed independently" replaced by the legs of different decisions and the anticipatory trades of
   different blocks drawn independently; spectral radius of A below 0.7 stated (generated <= 0.635 incl. edges);
   "computed here" replaced by an explicit comparison sentence.
10. Similarity: level, burst, file-format, deliverable and opening sentences reworded: word-sequence ratio 0.57 vs
   #392869 (0.52 between #392869 and #382876), 0.47 vs #393492, 0.44 vs #404460.
13. answer(): f rounded before a = min(a, 1 - f), so f + a <= 1 holds for the written values.
Every estimate.py-based fit re-run with the log-binned reference (`jobs_v3.txt`, 87 fits incl. the edges).

## 10. Calibration v3 and final validation (final version, real images, 2026-11-11)

v3 (log-binned reference, `jobs_v3.txt`, 87 fits, 0 failures): 48 correct-method fits worst A .0276 (alt_mmpp
hidden_2) / rho .0231 (alt_mmpp hidden_5 k1) / f .0189 (alt_ar hidden_6) / a .0076 (alt_ar hidden_2): the rule gives
the same constants 0.035 / 0.030 / 0.025 / 0.010 (only the docstring of test_state.py was updated). Edges
(`edge_stress.txt`): A <= .019, rho <= .012, f <= .026 (1.04 x TOL_F, one realisation), a up to .016 (1.55 x TOL_AF)
on edge_1 k0 and .010-.014 on edge_3: disclosed in the README Identifiability paragraph.
Docker (`dev/task-392762/evidence/run_final.sh all`, images built 11:39; `solution/evidence/final_validation.txt`):
offline oracle exit 0, 292 s, artifact sha256 = solution/estimate.py; five verifier runs reward 1, 34/34, sessions
593-680 s, byte-identical diagnostics.json (sha256 4a4835b0be567fd4...); in-image worst errors .025 / .011 / .016 /
.0069 (0.71 of the tolerances). alt_ar live reward 1 (800 s, six files), alt_mmpp live reward 1 (515 s); 40 controls,
0 not as expected (exo replayed, fails 3 of 34 checks); fault probes (collection error, 20-s backstop, SIGTERM,
SIGKILL) reward 0; read-only probe PASS; isolation ALL PASS (incl. CPU / memory / disk / late_exit / late_disk);
regeneration byte-identical incl. ground_truth.json. Raw per-control logs moved to
`dev/task-392762/evidence/shipped_raw/` (not uploaded). `make_upload.py --check 392762`: OK.
Instruction note for section 6: after the review (section 9) paragraphs 3, 5, 9 (bursts), 11 (anticipation, now with
the mean bound 2.5 and the own-instrument probabilities 0.6 / 0.5), 13 (independence), 15 (level), 17 (spectral
radius below 0.7), 19 (deliverable) and 25 (comparison sentence) were reworded by Claude; disclose them with the rest.
Not run (author's decision): blind / model trials. Not run (time): local Harbor runs, profile scans.

## 11. Author actions and open risks

1. Review instruction.md (drafted by Claude, sections 6, 9, 10) and disclose it.
2. Upload uploads/task-392762.zip (built and registered by Claude after the fresh-build check, section 12).
3. Open risks: (a) no structurally independent comparator: both correct alternatives share the reference's role
   sampler and pair move (stated in the README); (b) at the joint class edge the anticipatory error reaches 1.55 x
   TOL_AF (disclosed); (c) no model trials, so pass5 robustness is unproven; (d) the narrowest control margin is
   nolevel (1.18 on hidden_2); every anticipation and burst control fails by >= 3.9.

## 12. Fresh build, zip and registration (2026-11-11)

`dev/task-392762/evidence/fresh_build_check.sh` (`--no-cache --pull`): agent image 6789 and verifier image 7259
installed files and every distribution identical to the validated images; offline oracle on the fresh agent image
exit 0, 271 s, outputs identical; one verifier run on the fresh verifier image reward 1 (34/34); package controls 8/8
as expected. v1.0.0 zip built with `python tools/make_upload.py 392762` (59 files, 1.54 MB) and registered with
`--mark-uploaded 392762 --on 2026-11-11` (memory `author-uploads-every-zip`); `--check 392762` afterwards: OK. Zip sha256 3e97c55128b4...
Nothing committed (the author asks for commits).

## 13. Auto Review FAIL (Evaluation framing) and v1.0.1 (2026-11-11)

Task Data Validation AR of v1.0.0 (zip 3e97c55128b4): score 4.7, FAILED only "instruction.md - Evaluation framing"
(every other dimension PASS: Writing quality, Author-chosen items, Output contract, Execution contract, Scientific
validity, Security, Similarity, Genuine solution, Reference-Object Anti-Cheat, Correctness / Coverage / Determinism,
Environment). Grading mechanics FAIL on instruction.md:25, the lead-in sentence added during the pre-upload review
(section 9, finding 9): "The entries of the submitted `branching_matrix` are compared with those of $ A $, its
spectral radius with the spectral radius of $ A $, and the two fractions with the true realised shares in each
additional dataset" ("describes comparison used to judge the work rather than a requirement on the deliverable").
Fix: the judge's own rewrite, verbatim (backticks kept): "The submitted `branching_matrix` entries must approximate
those of $ A $, its spectral radius must approximate the spectral radius of $ A $, and the two fractions must
approximate the true realised shares in each additional dataset." The absolute-error bounds and the variant-15
sentence passed and are unchanged. A scan of the instruction for compare / check / grade / score / judge / measure /
evaluate / verify / hidden / tolerance / pass / fail found only the required sandbox sentence ("fails with the
permission error").
Rule recorded in tools/make_upload.py (next to the v15 ledger): refuse "is / are compared | checked | matched |
measured with | against | to" in instruction.md, with the judge's rewrite as the fix. Audit (`--check all`): no other
task carries the pattern; #392869's "Errors are taken against the true P, F and R" is the same kind of sentence (it
passed framing there; reported to the author, not touched).
Only instruction.md and task.toml (version 1.0.1) changed: tests/, solution/ and the data are byte-identical, so the
validation of sections 10 and 12 stands. Old platform copy moved to
`dev/task-392762/superseded/platform_copy_v1.0.0_3e97c551.zip`; v1.0.1 zip built and registered (sha256
bd152c8961fb...); `--check 392762`: OK.

## 14. L2 review REJECTED (4.67): Physical premise (independent levels) + pass5 bundle mismatch (2026-11-14)

Review of v1.0.1 (zip bd152c8961fb). Two findings:
1. **Scientific validity, check 10 Physical premise FAIL**: "three pairs of the same thin token on one venue are
   assigned mutually independent activity levels. Shared token news and venue-wide liquidity normally induce
   positively correlated activity; the task supplies no mechanism removing that common driver. Treating it as
   cross-excitation instead can change the graded branching matrix." Every other premise row PASS (trade / exogenous
   rates, daily cycle, kernel and reflexivity, bursts and blocks timing ("RFQ frequency unverified"), anticipation).
2. **Validation script, Post Evaluation pass5Eval FAIL**: harbor_trial_2 (anthropic/claude-opus-5-5): the eval output
   records trial 7117906_28874071__task__MwiQcNp (valid, reward 0) but the bundle holds __kUJUyoG, another attempt of
   the same evaluation graded reward 1 (re-running overwrote the bundle). Fix (platform): re-run that evaluation so
   result and bundle come from one execution; do not edit trial_name. Not fixable in the task folder. Consequence
   that matters: claude-opus-5-5 SOLVED v1.0.1 in at least one attempt, so a re-run can fail pass5. The author
   should download the kUJUyoG rollout (its /root/estimator) if the platform still offers it: a model's own code is
   the best negative control (#393448 lesson).

Session-start `--check 392762`: REFUSED by two rules newer than v1.0.1 (CPU watchdog charged CPU time against
wall-clock; `offline_oracle.py` `shutil.rmtree(ART)` of a caller path). Both ported: `cpu_watchdog_fix.py` on
tests/test_state.py and isolation_check.py (template diff afterwards: task-specific parts only); offline_oracle.py
replaced by #381730's refusing version (exists and non-empty -> refuse; empty -> os.rmdir). The remaining rmtree calls
(run_controls.py, verifier_runs.py) delete only their own `tempfile.mkdtemp` directories.

### Premise fix (v1.1.0): a stated common activity factor

Model: `L_i(t) = C(t) D_i(t)`, a common factor `C` (token news, venue-wide liquidity) times an instrument factor
`D_i` (pair liquidity); four mutually independent exogenous paths, the `D_i` one law; each factor log-normal and
stationary with corr(X(t), X(t+u)) >= 1 - u/1200 from 30 s; CV of `L_i` <= 0.9. Generator: each factor its own form
(jump / logou / semimarkov), log-sd and tau per dataset. Reference: FactorLevel (Gibbs within the sweep: FFBS of the
three D_i given C from each instrument's exogenous counts, then of C given the D_i from the summed counts; refresh
prior per factor). Alternatives: the same structure with log-AR(1) (ar) and free 8-state MMPP (mmpp) factors.
Controls added: `indep` (the v1.0 reference: three independent levels) and `common` (one shared level).
New pre-registered seeds BEFORE any fit on the new specification: development 67-69, hidden 6221-6226 (the old 64-66 /
6211-6216 data are superseded); bench realisations at seed offset 9 (seed + 9000), never shipped, never calibration.

### Bench (seed offset 9, not shipped; `dev/task-392762/bench_v2`, `bench_v2b`)

Worst check / v1.0 tolerance (0.035 / 0.030 / 0.025 / 0.010) per file, 9 specifications:
- v2 (common log-sd 0.40-0.55, instrument 0.30-0.50, cross corr of log levels 0.39-0.74): ref 0.28-0.86; indep
  0.48-1.02 (1 of 9 over 1); common (one shared level) 0.37-0.91; nolevel 1.50-2.34 (v1.0 data: 1.2-1.6).
- v2b (common 0.55-0.65, instrument 0.30-0.40, total 0.68-0.74 (CV <= 0.85), cross corr 0.65-0.82): ref 0.35-0.69;
  indep 0.60-1.45 (6 of 9 over 1; hidden specs 4 of 6), biased the way the reviewer predicted (spectral radius
  +0.007 to +0.024, endogenous fraction +0.015 to +0.036 on every file: slow co-movement read as cross-excitation);
  nolevel 1.60-3.73 (9 of 9).
Decision (before any fit on the shipped seeds): v2b. It is the reviewer's mechanism at a physically plausible strength
(same-token pairs, one venue), and modelling the common factor becomes part of the level crux. A single shared level
(`common`) stays within the bounds on v2 (the instrument factor is the smaller part): an approximation, not a
crux-free shortcut, measured on the shipped files and reported, not shipped as a negative control.
Shipped files generated with the pre-registered seeds 67-69 / 6221-6226 and the v2b levels: hidden 29,138-41,863
trades (1.1175 x the largest development file, 37,462; inside the stated 29,000-44,000 and 1.15), no rescale.
`facts.py`: ALL OK (every factor's correlation margin positive from 30 s; CV of L_i 0.767-0.851 <= 0.9).
Old v3 calibration, dev truth and oracle artifact: `dev/task-392762/superseded/v1.0_indeplevel/`.
Calibration v4 (`jobs_v4.txt`, 117 fits) started 2026-11-14 with the tolerance rule of section 9 unchanged.

### instruction.md v1.1.0 (drafted by Claude, author's standing choice): disclose these sentences

Only the level paragraph changed. Replaced (v1.0.1): "The level is random, its form is not given and may differ between
datasets, and its path is exogenous: no trade or decision influences it. The three instruments' levels are mutually
independent and share one law, under which $ L_i(t) $ is log-normal with the same distribution at every time $ t $, its
standard deviation is at most 0.9 times its mean, and corr(...) >= 1 - u/1200 whenever u >= 30 seconds."
New (Claude, v1.1.0), four sentences:
1. "The level is random and is the product $ L_i(t) = C(t) \, D_i(t) $ of a common factor $ C $, shared by the three
   instruments, and an instrument factor $ D_i $."
2. "The four factor paths $ C $, $ D_0 $, $ D_1 $ and $ D_2 $ are mutually independent and exogenous: no trade or decision
   influences them."
3. "Their forms are not given and may differ between datasets and between $ C $ and the instrument factors, which share
   one law. Each factor $ X $ is log-normal with the same distribution at every time $ t $ and
   $ \operatorname{corr}(X(t), X(t+u)) \ge 1 - u/1200 $ whenever $ u \ge 30 $ seconds, and the standard deviation of
   $ L_i(t) $ is at most 0.9 times its mean."
Every other sentence is unchanged from v1.0.1 (disclosed in sections 6, 9, 10, 13). Tolerance numbers: see calibration v4.

### alt_ar defect found in calibration v4, fixed (method defect, not tuning)

On every shipped hidden file the alt_ar instrument factor collapsed (log-sd at the 0.02 floor, AR coefficient at the
0.5 floor), so alt_ar ran as a single shared level and overstated the spectral radius on every file (+0.005 to
+0.020; worst matrix entry 0.036, endogenous fraction 0.025). Cause: the fixed 41-point grid (step 0.135 in log units)
was coarser than the 60-s innovation of a factor of log-sd 0.35 (0.35 sqrt(1 - a^2) = 0.08 at tau 2400 s), so the
sampled path could not move, the estimated spread shrank and the state was absorbing (v1.0 levels, log-sd 0.55-0.70
and one factor, were not affected). Fix: the grid spans +-3.5 times the factor's current log-sd (41 points, rescaled
every sweep; the innovation spans about 1.3 grid steps); 40-sweep check on hidden_1: instrument log-sd 0.352 (truth
0.35). Every alt_ar fit is re-run with the fixed code; the collapsed fits are not used for any number.
Infrastructure note (no effect on any number): calibration v4 was spread over the host and containers of the agent
image (`dev/task-392762/docker_cal.sh`). The first container's copy-out used a POSIX path that docker read as
C:\c\..., so its 26 finished fits were lost with the container; the script now copies to the Windows path and keeps the
container when a copy fails. The 25 lost fits not covered by another queue were re-run (jobs_v4_lost*.txt).

### Calibration v4 on the v2b data, and the re-specification (author's decision)

v4 (v2b data, seeds 67-69 / 6221-6226; `superseded/v1.1_v2b/cal_v4`): correct methods worst A 0.0352 (alt_ar
hidden_1 k0), rho 0.0297 (ref hidden_1 k2), f 0.0315 (ref hidden_5 k2), a 0.0073 -> the rule gave 0.045 / 0.040 /
0.040 / 0.010, wider than v1.0 (0.035 / 0.030 / 0.025 / 0.010). The reference is unbiased (signed errors scatter
around 0 over k = 0-3); the strong level (total log-sd 0.68-0.74) adds realisation noise to every method. indep was
biased upward on every shipped file (rho +0.011 to +0.027, f +0.014 to +0.035) but inside those bounds (0.38-0.90);
exo failed 1 of 6. So with v2b the task became EASIER than v1.0, which a Claude rollout solved once.
Author's decision (2026-11-14, asked with the trade-off): switch to the milder v2 levels (bench v2: ref <= 0.86 of the
v1.0 tolerances; total log-sd 0.57-0.68, inside the 0.55-0.70 range the reviewer marked PASS) with NEW pre-registered
seeds 70-72 / 6221 -> 6231-6236, regenerate and re-calibrate. One rescale before any fit: hidden_6 base rates 0.00090 ->
0.00087 (44,044 trades, above the stated 44,000; now 43,655). Shipped hidden 30,049-43,655 trades, 1.1374 x the largest
development file (38,381). The common factor is the premise fix (realism), not claimed as a crux: an independent-level
fit is biased but its margin is reported as measured. Calibration v5 = the 117 jobs of jobs_v4.txt on the new data.

### Calibration v5 (final data, seeds 70-72 / 6231-6236; 117 fits, host + agent-image containers)

Correct methods, 48 fits (ref k0-3, alt_ar / alt_mmpp k0-1): worst A 0.0325 (alt_ar hidden_6 k1), rho 0.0155 (ref
hidden_1 k3), f 0.0238 (ref hidden_4 k0), a 0.0079 (alt_mmpp hidden_2 k0) -> rule (unchanged): TOL_A 0.045, TOL_RHO
0.020, TOL_F 0.030, TOL_AF 0.010 (written by dev/task-392762/apply_tol.py into tests/test_state.py and instruction.md).
Worst ratio over the 48 fits 0.79 (ref hidden_4 k0). Development files (ref): at most 0.018 / 0.013 / 0.013 / 0.004.
Controls on the shipped files (worst check / tolerance, control_margins.txt): none and v393492 9.1-18.1 (2.9-10.5
without the anticipatory check; rho +0.06 to +0.21), bursts 4.2-11.1, nocomp 6.8-11.9, noinherit 7.1-16.1, smoothers
10.6-19.5, nolevel 1.38-2.97 (6/6), indep 0.49-1.18 (fails 4/6; rho high on 5/6, up to +0.024), exo 0.61-1.86
(fails 4/6), common (laptop measurement, not graded) 0.50-1.11 (fails 1/6). Correct methods on the shipped files
0.51-0.79. So with the milder level and the tighter TOL_RHO, the common factor is a weak crux after all (indep fails
4 of 6), stated as such in the README.
Class edges (edge_stress.txt): A <= 0.023, rho up to 0.022 (1.12 x TOL_RHO, edge_3 k0), f up to 0.030 (0.99 x TOL_F),
a up to 0.020 (1.99 x TOL_AF, edge_3 k0) and 0.016-0.017 on two more: the known corner (kernels at 2 s, leads at the
2-s floor, anticipatory shares near 0.19), disclosed in the README Identifiability paragraph.

### Final validation v1.1.0 (real images, 2026-11-14/15; solution/evidence/final_validation.txt, fault_probes.txt)

Offline oracle (agent image, --network none): exit 0, 1121 s under full calibration load, artifact sha256 = solution/
estimate.py. Five verifier runs on that artifact: reward 1 each, 34/34, sessions 563-581 s (idle) and 898-1941 s
(first two, loaded), byte-identical diagnostics.json (691f3bf112caf66a...); in-image worst errors 0.016 / 0.014 /
0.024 / 0.0070 (<= 0.79 of the tolerances). Live alternatives: alt_mmpp reward 1 (1657 s), alt_ar reward 1 (1688 s),
both under load, every run inside the 600-s gate. 34 controls, 34 as expected (replayed: none, bursts, nocomp,
nolevel, indep, noinherit, v393492, smoothers, exo; the rest live). Stream P: fault probes reward 0 (collection error,
backstop, SIGTERM, SIGKILL), read-only probe PASS, regeneration byte-identical, isolation ALL PASS incl.
cpu_pinned_long / cpu_thread_widen / late_exit / late_disk. Fresh build (--no-cache --pull): agent 6789 and verifier
7259 installed files identical to the validated images; offline oracle on the fresh agent image exit 0 with identical
outputs; fresh verifier run reward 1 with identical diagnostics.json; package controls 8/8.
Infrastructure note: two chained waits matched their own command lines and never fired (killed, run by hand); no effect.
make_upload --check 392762: OK. Raw logs: dev/task-392762/evidence/shipped_raw/ (not uploaded).
v1.1.0 zip built and registered 2026-11-15 (sha256 7eb5c49bdeb3; 59 files, 1.56 MB); old platform copy moved to
dev/task-392762/superseded/platform_copy_v1.0.1_bd152c89.zip. Not run (author's decision): blind / model trials.
Nothing committed (the author asks for commits).

### Author actions

1. Upload uploads/task-392762.zip (v1.1.0) as the rework of the rejected L2 review.
2. Ask the platform to re-run the anthropic/claude-opus-5-5 pass5 evaluation (harbor_trial_2) so result and bundle
   come from one execution (Validation script finding; nothing in the folder can fix it).
3. If the platform still offers it, download the reward-1 rollout 7117906_28874071__task__kUJUyoG (its
   /root/estimator) and give it to Claude: grade it on the v1.1.0 data as a negative control.
4. Disclose the instruction changes (section 14: the level paragraph, four sentences; the tolerance numbers 0.045 /
   0.020 / 0.030 / 0.010, by the calibration rule).
5. The same independent-level wording sits in 18 other folders (make_upload now refuses it): 381730, 381774, 381775,
   382876, 390027, 392708, 392739, 392869, 393445, 393474, 393492, 393534, 394683, 404404, 404444, 404460, 404488,
   404499. Ten of them have platform copies; each needs its own rework session.

### Commit (2026-11-15)

Committed and pushed at the author's request by the #380007 session (this task's session had been idle since
00:42): the v1.1.0 folder (identical to the registered zip 7eb5c49bdeb3, make_upload --check OK), dev/ fit outputs,
logs and evidence, this log, and the 392762 register line. Not committed (regenerable, now in .gitignore): every
trades.csv / record.csv / hidden_*.csv under dev/task-392762 (superseded v1.0 / v1.1 realisations, bench_v2 /
bench_v2b data, the stage_v110 copy of the shipped files), the leftover staging directory .dstage_X6Zw, and the
image file listings fresh_build/*_new.txt / *_old.txt of the superseded evidence.

## 17. L2 review 2026-11-17: REJECTED 4.67, Threshold rationale FAIL -> v1.1.1 (whole-class tolerance rule)

Feedback (tests, Correctness/Coverage/Determinism): "README.md:239-253 also reports a correct reference on conforming
class-edge realisations missing the spectral-radius bound by reaching 0.022 and the anticipatory-share bound by
reaching 0.020, twice its 0.010 allowance. The cited 48-fit calibration does not establish that those important
bounds cover legitimate variation at these documented inputs." The rest of the item (resource limits, probe limits,
CPU backstop) was accepted. Same finding as #404499 (2026-11-11), whose fix never reached CLAUDE.md.

Diagnosis (dev/task-392762/bias/, not uploaded). On edge_1 / edge_3 the reference's error is ONE-SIGNED: spectral
radius high on 7 of 8 fits, anticipatory share low on 23 of 24 instrument values (all methods: 15 of 16 / 47 of 48).
- diag_bias.py (generator re-run with parents, byte-identical to cal/data/edge_3_k0): the diagnostic copy of fit
  reproduces the reference exactly (rho +0.0224, a -0.0199). 1200 sweeps: rho +0.021 / a -0.014; started at the
  TRUE roles, 800 sweeps: rho +0.017 / a -0.013 (role counts leave the truth within 10 sweeps, c_0 2.24 -> 2.6-3.1).
  Not burn-in, not mixing: a fixed point of the stochastic EM.
- fixed_truth.py: the Gibbs kernel at ALL true parameters (exact per-trade exogenous rate), started at the true
  roles: stationary (anticipatory 6357-6574 vs 6529 true; RB share -0.004 / -0.004 / 0.000). Conditionals correct.
- freeze_test.py (edge_3_k0, 100 sweeps from the truth): only kernel (B, c, gamma) at the truth -> no drift
  (-0.001 / -0.001 / +0.005); everything but the kernel at the truth -> drift (-0.005 to -0.008, c_0 -> 2.8). Rate,
  burst and anticipation M-steps are not the cause.
- Hypotheses tested and REJECTED: (a) SEM noise of the kernel step: kernel and B fitted on lags pooled over the last
  20 sweeps (est_pool.py): edge_3_k0 rho +0.027 / a -0.022, no better; (b) constrained-MLE corner effect (truth at
  c = 2 = C_LO, gamma at both bounds): kernel box relaxed to c >= 0.5, 0.1 <= gamma <= 2 (est_free.py): rho +0.015 /
  +0.005 / +0.024 / +0.014 on the four corner fits, still one-signed.
- Shipped version of the evidence: solution/evidence/edge_bias.py (consolidated) + edge_bias.txt (8 runs, edge_3_k0
  and edge_1_k0). edge_1 is noisier than edge_3: at the true parameters instrument 2 already sits at -0.008 (posterior
  spread), so the README claims only what both realisations show: at the true parameters within 0.008 of the truth;
  re-estimating B and the kernel moves the share lower on every instrument of both; holding them at the truth does not.
Conclusion: the joint estimation of the kernel and the anticipation is weakly identified at that corner (every
c_j = 2 s, leads piled near the 2-s floor, the heaviest anticipation count); this is precision of the stated class,
not a reference defect, so the bounds must cover it. No stated restriction can remove the corner with margin to the
shipped data (hidden_3: P(lead < 5 s) 0.26 vs edge_1 0.27; hidden kernels down to c = 2.2; anticipation mean up to
2.2 vs the stated 2.5), and regenerating the hidden data now would re-specify graded instances after estimator
results. Fix = #404499's: the tolerance rule over the whole stated class.

Rule (written into calibrate_table.py before the new fits ran): 1.25 x the worst error of the correct methods over
the hidden calibration fits AND the class-edge fits, the reference on four realisations of each edge specification
(k = 2, 3 new: 31,405-42,751 trades, inside the stated range) and both alternatives on two (12 new fits;
jobs_v6_edge.txt, run_v6_edge.sh). 72 fits. Worst: A 0.0383, rho 0.0307, f 0.0400 (alt_ar edge_1), a 0.0200 (alt_ar
edge_3) -> TOL_A 0.050, TOL_RHO 0.040, TOL_F 0.050, TOL_AF 0.025 (were 0.045 / 0.020 / 0.030 / 0.010). Worst ratio
over the 72 fits 0.80; reference at most 0.48 on the shipped files; the reference alone at the edges 0.024 / 0.022 /
0.030 / 0.020.
alt_ar check (author's choice, 2026-11-17, "check alt_ar first"): alt_ar's instrument factor fits AR coefficients
0.77-0.94 per 60-s step on 14 of 18 fits, below the stated class's minimum exp(-60/1200) = 0.951 (the reference's
refresh dwell is also below 1200 s on 9 of 42 fits, mildly: 942-1199 s). Restricting alt_ar to a >= 0.951 did NOT
help (edge_1_k0 rho +0.031 -> +0.027; edge_3_k0 a 0.020 -> 0.030): its instrument log-sd stays near 0.20 against
0.41 true at the spread-bound corner. Not a fixable defect; change reverted, no alt_ar fit uses it
(bias/out/altar_fix_*).
Controls at the new bounds (control_margins.txt): none / v393492 3.6-7.2 (1.7-5.8 without the anticipatory
check), bursts 2.5-5.6, nocomp 3.4-6.0, noinherit 3.6-8.1, smoothers 5.3-10.2: all 6/6. nolevel 3/6 (0.83-1.57):
reward 0 but a thin margin; the level is now called a weak crux. exo (0.37-0.76) and indep (0.25-0.69) pass every
file: moved out of the negative controls into approximation_answers.json, reported in control_margins.txt and the
README as approximations (common, laptop, 0.22-0.67). The common factor stays the physical premise, not a crux.
Difficulty is lower than v1.1.0 (TOL_RHO doubled, TOL_AF 2.5x): disclosed to the author before the change.

Files changed: tests/test_state.py (TOL_* and the rule docstring; via apply_tol.py, whose regex now tolerates the
'(hidden specifications alone ...)' suffix), instruction.md (tolerance sentence only, see below), README.md
(Difficulty items 1-3 and the 'Not cruxes' paragraph, Tolerances, Identifiability, controls table without exo / indep,
control summary, oracle ratio), task.toml 1.1.1, solution/evidence: calibrate_table.py (+ edges), calibration_table.txt,
edge_stress.txt (30 fits, signed anticipatory errors), edge_bias.py / edge_bias.txt (new), collect_answers.py,
run_controls.py, control_margins.py / .txt, approximation_answers.json (new), replay_answers.json.
Data, solution/estimate.py, alternatives.py, generate_data.py and the invariant ledger are unchanged.

### instruction.md v1.1.1: disclose this change
Only the numbers of one sentence, written by apply_tol.py from the calibration table (rule above):
"Absolute error must not exceed 0.050 for each entry of `branching_matrix`, 0.040 for the spectral radius, 0.050 for
each endogenous fraction and 0.025 for each anticipatory fraction." (v1.1.0: 0.045 / 0.020 / 0.030 / 0.010.)

### Repository-wide (same session)
- CLAUDE.md Science design: new rule "Bounds cover the whole stated class". tools/make_upload.py: new refusal (a
  README sentence near a class edge reporting a correct method at >= 1.0 of a bound, or 'exceeds' / 'less precise
  than the bound'); tested on every task folder: flags only #392762 (old text) and #392870.
- Audit: #392870's README reports its reference and alt_ar above TOL_F at its edge_1 (1.08 / 1.15): same defect,
  left to that task's session. Every other task's class-edge errors are inside its bounds.
- Pre-existing, not touched: tools/make_upload.py line ~965 has a literal backspace (0x08) where `\b` was meant in
  the parametrize check (`pytest_generate_tests`), so that sub-pattern never matches.

### Final validation of v1.1.1 (real images, 2026-11-17/18; solution/evidence/final_validation.txt)
Docker VM raised from 6 to 10 CPUs (C:\Users\...\.wslconfig, author asked for maximum parallelism) and the validation
run as five pinned 2-CPU lanes (dev/task-392762/evidence/run_par_v111.sh; same scripts as run_final.sh). The first
run_final.sh attempt was stopped: its offline oracle refused the existing oracle_artifact dir (no-overwrite rule) and
the streams ran on 6 CPUs; new artifact dir oracle_artifact_v111. Stream P of that attempt ran on the v1.1.1 tests
and passed (fault probes reward 0, read-only probe PASS, regeneration byte-identical, isolation ALL PASS incl.
cpu_pinned_long / cpu_thread_widen / late_exit / late_disk): fault_probes.txt kept.
Offline oracle exit 0, 541 s, artifact sha256 = solution/estimate.py. Five verifier runs: reward 1, 34/34, sessions
740-1000 s (five containers at once), byte-identical diagnostics.json (691f3bf112caf66a, unchanged from v1.1.0:
same estimator, same data). alt_mmpp live reward 1 (1012 s), alt_ar live reward 1 (1528 s). 32 controls, 0 not as
expected (exo / indep no longer controls). Oracle worst errors 0.016 / 0.014 / 0.024 / 0.0070 (<= 0.48 of the bounds).
Fresh build (--no-cache --pull; old results in superseded/fresh_build_v110): agent 6789 / verifier 7259 files and
every distribution identical to the validated images; offline oracle on the fresh agent image exit 0 (390 s),
outputs identical; fresh verifier run reward 1 (725 s), diagnostics identical; package controls 8/8.
README validation numbers and the controls-table counts written from final_validation.txt / control_results.json.
Old platform copy moved to dev/task-392762/superseded/platform_copy_v1.1.0_7eb5c49b.zip; a first v1.1.1 zip (dc7f879ac5df,
189 files) still held the raw run logs (solution/evidence/logs, determinism): never uploaded, kept as
superseded/zip_v1.1.1_with_raw_logs_dc7f879a_not_for_upload.zip and its register line removed. Raw logs moved to
dev/task-392762/evidence/shipped_raw/ (the v1.1.0 set to superseded/shipped_raw_v110/), as in v1.1.0. Final v1.1.1 zip:
62 files (the v1.1.0 file set + approximation_answers.json, edge_bias.py, edge_bias.txt), 1.57 MB, sha256
eb495c580eca, registered with --mark-uploaded 392762 --on 2026-11-18; --check: OK.
Not run (author's decision): blind / model trials.

### Author actions (v1.1.1)
1. Upload uploads/task-392762.zip (v1.1.1) as the rework of the 2026-11-17 L2 review.
2. Disclose the instruction change (tolerance numbers only; section 17).
3. #392870 has the same defect (README: reference / alt_ar above TOL_F at its edge_1): needs its own rework session.
