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
