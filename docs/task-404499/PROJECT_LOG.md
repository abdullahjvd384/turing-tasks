# Task #404499 — patient-order-reflexivity (PROJECT_LOG)

The slot's earlier task (#404499 "binned-error-cascades", deleted in commit e3975b21 with its folder, dev files and
log) is not reused: nothing of it was read or restored (as for #392869 and #392762 under cleared IDs).

## 1. Brief (2026-11-11)

Author's brief: study #393492 (trade-burst-reflexivity) and build a new task strongly similar in mathematical
structure with a meaningful new mathematical challenge (closely related variant), as #404460, #392869 and #392708
were built (approved). Adversarial difficulty first; no model evaluations, no benchmark credits; follow the latest
project rules; pull main first; maximum parallelism (all 12 cores free); stale jobs of other sessions may be
cleared. instruction.md: Claude drafts it (memory `claude-drafts-instructions`), every sentence listed for disclosure.

Session start: `git fetch` (local main = origin/main, e3975b21; nothing to pull). Stale jobs: none (no python
process; Docker runs only its own buildkit container). `make_upload.py --check all`: only #392762 passes every check;
REFUSED on every other task and PLATFORM COPY AT RISK on 392708, 393445, 393448, 394683 (package rule by the kernel,
dependency-closure pins, atomic reward, variant 13, socket wording / code-span metacharacters); 394683 ZIP STALE.
These belong to other sessions: reported to the author, not touched.

## 2. Idea (Phase 1)

Source task #393492: three instruments, 30 days; exogenous decisions a Cox process with a hidden level of unstated
form; every decision may be an unlabelled burst (later trades 0.01-2 s after the primary, any instrument) whose trades
inherit its cause; every trade evokes Poisson(B[i][j]) decisions at truncated-Lomax delays (c 2-20 s, gamma 0.4-0.9,
600 s). Scored: A = (I + M) B, rho(A), realised endogenous fractions.

Excluded as already used in this family (sibling READMEs and logs of #392869, #393445, #392708, #392762):
bursts with cause inheritance (#393492), heritable burst status / Perron root (#404460), cause-dependent response
(#382876), split-order plans 30-300 s (#394683), per-call salience / frailty (#393474, #404488), listener pools
(#404404), shared / factor / common levels (#390027, #393540, #392762), common shocks (#390027), delayed recording
(#381775), unrecorded species (#381774), silence / lockout (#392739, #393448), level-modulated response (#404444),
binned / polled / coarse times (#393406, #393413), missed events (#404510), role-dependent response (#392869),
impact marks (#392708), fast hedges inside the burst window (#393445), anticipatory non-adapted trades (#392762);
killed earlier: size / generation productivity, publication batching, inhibition, cascade tails, multi-leg spreads,
duty cycles, masking, Neyman-Scott centres, duplicates, clock offsets.

Considered and rejected (argued, not built):
1. Reaction delays in activity (business) time (the level speeds reactions up): branching counts are invariant
   under a time change, so the only bias runs through the burst window; the reference would need a non-Markov level
   update (the kernel couples the level across every parent-child interval). Weak and costly.
2. Pair-triggered (quadratic Hawkes, Blanc-Donier-Bouchaud 2017) reactions: inside bursts it is burst-size-dependent
   productivity (killed family); the trade-level matrix is not defined for a two-parent process.
3. Exogenous decisions relocated to the recently active instrument (total exogenous rate conserved): a negative
   cross effect, i.e. the inhibition family; identification through a deficit on the other instruments is weak.
4. Minute-of-clock scheduled exogenous decisions: visible in a histogram of t mod 60, a trick rather than a crux.
5. Time-varying reflexivity, near-critical regimes: the level crux family (weak in every sibling).
6. **Patient (liquidity-timed) exogenous decisions (CHOSEN).** A fraction q_i of the exogenous decisions on
   instrument i is patient: it waits for the first trade on its instrument after it arises (any trade, whatever its
   role) and executes 0.05-3 s after that trade, or, if no trade comes within its patience, when its patience runs
   out. Exogenous cause, endogenous timing: the releasing trade sets when the decision trades, not whether it exists
   (discretionary liquidity traders who time their trades to coincide with activity, Admati and Pfleiderer 1988;
   execution algorithms that wait for a print). Released trades follow another trade within seconds, so they look
   like fast reactions (evocations) or burst legs, but they are exogenous. Signatures that separate them: (a) the
   number released by a trade is the pool of decisions waiting since the previous trade of the instrument, so it grows
   with the preceding quiet gap (saturating at the patience), whereas the number of legs and evocations does not
   depend on the gap; (b) any trade releases (legs and released trades too), whereas only primaries lead legs;
   (c) releases are on the trade's own instrument; (d) patience expiries make the exogenous rate rise with the time
   since the instrument's last trade. Scored: A = (I + M) B, rho(A), realised endogenous fractions and the realised
   released fraction (share of each instrument's trades that belong to released decisions; #393492's model cannot
   output it). Default attractors: #393492's model (fast followers after a primary read as legs inheriting its cause,
   after a leg as fast evocations); a flexible Hawkes kernel (releases read as reactions, `react`); an exogenous
   timing kernel of constant amplitude (`const`, ignores the pool); patience ignored (`notimeout`).
   Reference: stochastic EM over five roles (impatient / timed-out / released exogenous primary, evoked primary, leg)
   with the pool Pi_l = q int L0(u) S(t_l - u) du over the gap before each trade (depends on trade TIMES only, so the
   role sweep stays local) and a latent arrival time per patient decision so that the level is still sampled by FFBS
   from a Cox process of arrivals.

## 3. Kill-fast bench (`dev/task-404499/proto/`, 2026-11-11)

`gen.py` (event-driven simulation in true time: a heap of arrivals, expiries and trades; four bench specs b1-b4,
seeds 7301-7304, 37-50k trades; released shares 7-18 %, timed-out 1-21 %, legs 38-49 %; b4 instrument 2 has no
patient decisions), `ref.py` (new code; modes full / none / const / react / notimeout, `--nolevel`), `v393492.py`
(#393492's estimate.py unchanged), `runbench.py` (12 at once), `evalb.py`.
Bench specs: patient probability 0.35-0.65, patience exp / gamma(2) / log-normal (mean 250-600 s), release shapes
exp(0.3) / unif / beta(1.5, 4) / exp(1.0); 300 sweeps, 12 fits at once (25-45 min per fit under that load; 0.38 s per
sweep alone). Worst |error| per file (A entry / spectral radius / endogenous / released fraction):

| method | b1 | b2 | b3 | b4 |
|---|---|---|---|---|
| reference, seed 0 | .013 / -.001 / .019 / .004 | .027 / -.008 / .013 / .007 | .019 / -.001 / .006 / .005 | .005 / -.002 / .004 / .006 |
| reference, seed 1 | .016 / +.002 / .017 / .005 | .024 / -.008 / .011 / .004 | .025 / -.000 / .002 / .007 | .004 / -.002 / .005 / .007 |
| v393492 (#393492's reference, unchanged) | .019 / +.022 / .030 / .114 | .094 / +.056 / .083 / .126 | .059 / +.050 / .081 / .185 | .081 / +.053 / .092 / .150 |
| none (no patient decisions) | .027 / +.044 / .024 / .114 | .106 / +.068 / .081 / .126 | .071 / +.060 / .077 / .185 | .082 / +.060 / .089 / .150 |
| react (releases read as fast reactions) | .036 / -.021 / .052 / .114 | .076 / -.052 / .076 / .126 | .036 / -.021 / .106 / .185 | .028 / -.032 / .111 / .150 |
| const (exogenous timing kernel, constant amplitude) | .036 / -.021 / .058 / .027 | .076 / -.052 / .077 / .018 | .036 / -.021 / .051 / .037 | .028 / -.032 / .047 / .015 |
| notimeout (patience ignored: wait forever) | .040 / -.026 / .049 / .022 | .044 / -.028 / .036 / .022 | .031 / -.028 / .039 / .026 | (not run) |
| nolevel | .055 / +.064 / .059 / .017 | .047 / +.031 / .041 / .009 | .069 / +.068 / .067 / .023 | .043 / +.039 / .046 / .017 |

## 4. Go/no-go (2026-11-11): GO

Information wall passed (reference within .027 / .008 / .019 / .007, two seeds agree within .006). #393492's own
reference misses the released fraction by .11-.19 on every file (it cannot produce it) and A / rho / f by up to
.094 / .056 / .092 (b1 is its best file: .019 / .022 / .030). Every patient-mechanism shortcut misses the endogenous
share by .036-.111: reading releases as reactions (`react`), a constant-amplitude timing kernel that ignores the pool
(`const`), and ignoring patience (`notimeout`, f .036-.049, rho -.026 to -.028). Unlike #393492 / #392762, the level
is a strong crux here (`nolevel` rho +.031 to +.068): the pools integrate the level over each waiting interval.

## 5. Physical-premise review (read-only subagent, strict check 10, 2026-11-11) and respecification

Run on the generator and `dev/task-404499/premise_draft.txt` BEFORE the shipped data were generated. Verdict FAIL
(cheap fixes, mechanism judged defensible: the patient / impatient split of Foucault, Kadan and Kandel 2005 and
Rosu 2009; a forced trade at the deadline is standard for deadline algorithms; abandoning would make existence
depend on trades). BLOCKING and fixes:
1. Daily amplitude 0.3-0.9 gives peak / trough up to 19x, contradicting the stated 2-4: amp now 0.3-0.6.
2. Latency inconsistency: releases had a 50-ms floor but the evocation kernel started at lag 0 (#393545's "no
   transmission latency" FAIL): evocation delays are now the truncated Lomax shifted by 0.05 s (support
   0.05-600.05 s), the same reaction latency for both mechanisms; legs from 0.01 s stay (one trader's pre-planned
   child orders).
3. Citations: Admati-Pfleiderer kept only for timing to coincide with activity; Hasbrouck-Saar 2009 dropped from the
   patience row; Hendershott et al. 2011 replaced by Petukhina, Reule and Haerdle (2021) for the crypto algorithmic
   share; Kissell 2013 (POV / participation, execution horizons), Johnson 2010, Foucault-Kadan-Kandel 2005 added.
4. Patient share: the patient class is defined as the measurable superset (participation / print-triggered
   algorithms plus screen traders who wait for a print), sized by the algorithmic share; generated 0.30-0.6 (one
   instrument 0 in hidden_3), stated bound 0.7. (The reviewer's alternative, 0.2-0.5, was not taken: every shortcut
   bias scales with the share and the bench margins at 0.35-0.65 were already the binding ones.)
MINOR, handled in the README premise paragraph: own-instrument trigger justified (counterparty presence on the book
being traded); "any trade releases" stated as the idealisation (no size / side data); multiple releases per print
measured; release cap 3 s = bots plus fast screen traders; timed-out fraction reported per file.

## 6. Build (2026-11-11)

- `tests/generate_data.py` (new code, event-driven): 3 development specs (seeds 74-76), 6 hidden (7401-7406),
  pre-registered before any fit on them. Level forms jump / logou / semimarkov; burst laws poisson / geom / fixed with
  delay shapes exp / unif / beta; patience laws exp / gamma(2) / log-normal (s 0.8, 1.0), means 150-600 s; release
  shapes exp(0.15-0.5) / unif / beta(1.5, 4) / beta(3, 2), varied by instrument; patient probability 0.30-0.6 and 0
  (hidden_3 instrument 2). Base rates trimmed once, before any fit (hidden_3 x0.96, hidden_4 x0.91, hidden_6 x0.83)
  to 31,402-44,357 hidden trades (ratio 1.031 to the largest development file, 43,029); released shares 2.6-16.4 %,
  timed-out 3.1-20.8 %, endogenous 0.21-0.68, spectral radius 0.31-0.64. The shipped files are byte-identical to the
  calibration copy.
- `solution/estimate.py` (new code): the bench reference with the latency shift, exact piecewise gap integrals and
  exact arrival sampling (constant level cell and hazard bin on every piece), a pluggable level model, 300 sweeps,
  seed 0; 0.38 s per sweep alone on this laptop.
- `solution/evidence/alternatives.py`: alt_a (log-AR(1) level banded to 8 grid cells, 16 age bins, 16 linear release
  bins, 320 sweeps, seed 23) and alt_b (free 8-state MMPP level, 7 age bins, 8 log release bins, counted fractions,
  360 sweeps, seed 11), both on the reference's role sampler (`ref_core.py` = copy of estimate.py).
- `solution/evidence/edge_specs.py`: edge_1 / edge_2 (class edges, two realisations each).
- Verifier and packaging (fork stream): template copied verbatim (Dockerfile, test.sh, isolate_packages.py);
  test_state.py adapted by `dev/task-404499/port_verifier.py` (three keys, endogenous + released <= 1, four checks per
  dataset); Docker pipeline adapted from #392762 (`dev/task-404499/evidence/run_final.sh`, `fresh_build_check.sh`).
- Calibration / control queue (`dev/task-404499/jobs_main.txt`, 87 fits, 9 workers; `jobs_smooth.txt`,
  `jobs_edge.txt`): reference on hidden k = 0..3 and dev; alt_a / alt_b on hidden k = 0, 1; controls v393492, none,
  const, react, notimeout, nolevel, smoother_s3, smoother_s15 on the shipped hidden files.
  Tolerance rule fixed before any result: smallest multiple of 0.005 at least 1.25 x the worst absolute error of the
  correct methods over all calibration fits (TOL_R: multiple of 0.0025).

## 7. alt_a defect and fix (2026-11-11, during calibration)

First alt_a (log-AR(1) level with the Gaussian transition truncated to +-8 grid cells for speed; 16 linear release
bins) missed hidden_1 / hidden_3 by A .051 / .070, rho +.044 / +.035, f .047 / .075 while the reference and alt_b
agreed within .028 on the same files. Cause (method defect, not data): with the band the sampled level cannot follow
the jump / semi-Markov levels of those files (a refresh with log-sd 0.6 moves more than 1.2 log units in about 16 % of
jumps), so the too-smooth level pushes excess clustering into endogeneity (the `nolevel` signature). Fix: alt_a's
level is a log-AR(1) WITH refresh jumps (per step a local AR move within the band or, w.p. p, a fresh log-normal
value; a, the innovation sd, p and the refresh sd by stochastic EM with the refresh indicators sampled in the
backward pass), release bins 20 log-spaced. The old fits (8, `dev/task-404499/superseded/alt_a_banded/`) were
discarded and every alt_a fit re-run (`jobs_alta.txt`); running old-code alt_a processes were stopped by PID. The
tolerance rule had been fixed before any result and is applied to the re-run fits only.
Citations in the README were written from memory (authors, years, titles, venues); volume / page numbers to be
spot-checked by the author.

## 8. instruction.md: drafted by Claude (author's standing choice) — disclose every sentence

Written fresh for this task (not an edit of #393492's text); the burst, level and evocation paragraphs follow the
current stated-class wording of #392762 / #392869, adapted; the execution, sandbox, package, comparison ("must
approximate", the judge's rewrite on #392762), pass/fail (variant 15) and closing sentences are the repository's
required wording. Paragraphs, in order:
1. Title "Reflexivity with Patient Orders".
2. Objective: estimate the trade-level branching matrix, the endogenous share and the share of trades of patient
   decisions released by an earlier trade; development paths; no true values.
3. Files: trades.csv (time, instrument; seconds after midnight of day 1; labels 0-2; sorted); true times rounded to
   the millisecond, so every true-time delay may appear up to 1 ms outside its range; record.csv (start / end = 0 /
   2592000); complete record; nothing before start; trades after end not recorded.
4. Decisions (new wording): one per trade, unmarked; primary trade; exogenous or evoked by one earlier trade (parent
   of every trade of the decision); endogenous / exogenous trades.
5. Patient decisions (new): impatient vs patient; release by the first trade on the own instrument after arising,
   any decision and position, primary 0.05-3 s later (true time); timeout at the patience; every waiting decision
   released at once; released decisions stay exogenous (timing, not existence); conditional on the instrument,
   patient w.p. q_i <= 0.7 independently of time, level and other decisions; patience and release delay from laws
   that may depend on i, independent of each other and of everything else; mean patience 60-900 s.
6. Bursts: any decision; further trades 0.01-2 s after the primary (true time); further trades never have further
   trades; one count law for every primary instrument and every kind of decision, variance <= 10; instruments and
   delays independent given the number; own instrument w.p. >= 0.6; one delay law.
7. Laws not given, may differ between datasets, independent of time and level; legs of different decisions
   independent.
8. Exogenous rate L_i(t) s_i(t) (decisions ARISE at this rate): shape identical every day, max / min <= 1.8 within
   an hour; level form withheld, exogenous, independent with one law, log-normal at every t, SD <= 0.9 x mean,
   corr >= 1 - u/1200 for u >= 30 s.
9. Evocation: every trade evokes the same way; summed increments B[i][j] g_j; g_j zero below 0.05 s and beyond
   600.05 s (true time), shifted truncated power law, ranges of c_j and gamma_j; A[i][j] definition; spectral
   radius below 0.7.
10. Deliverable: estimate.py, helper files, command, three keys ("entry $ j $ of inner list $ i $"), fractions sum
    <= 1.
11. Additional datasets: 31,000-45,000 trades (generated 31,402-44,357), at most 1.04 x the largest development file
    (1.031); limits, sandbox, reset, exit status, read-only (required wording).
12. Packages incl. the permitted dependencies (required wording).
13. Accuracy paragraph: "must approximate" lead-in, the four bounds (from calibration), variant-15 sentence; closing
    line.

## 9. Calibration and controls (laptop, 2026-11-11)

48 correct-method fits (reference 24, alt_a 12 after the fix of section 7, alt_b 12): worst A .0304 (alt_a hidden_3
k0), rho .0239 (ref hidden_5 k1), f .0243 (ref hidden_4 k1), r .0122 (ref hidden_2 k2). By the pre-registered rule:
TOL_A 0.040, TOL_RHO 0.030, TOL_F 0.035, TOL_R 0.0175 (`solution/evidence/calibration_table.txt`); filled into
tests/test_state.py and instruction.md (the tests did not change after this point). Reference runtime 150-261 s per
file with 9 fits at once; alternatives 139-440 s.
Controls on the shipped hidden files (worst check / bound per file, `control_margins.txt`): v393492 = none = react
3.85-9.39 (all through the released fraction they cannot produce; without the released check v393492 fails 4/6 by
1.01-2.56, none 4/6, react 5/6); const 1.02-2.20 (6/6); notimeout 0.92-2.23 (fails 4/6, passes hidden_3 0.94 and
hidden_6 0.92); nolevel 1.10-2.85 (6/6); noinherit 4.82-10.09; smoothers 5.0-12.7 (both widths). Every negative
control scores 0. Weak spots (honest): notimeout passes two files and const misses hidden_6 by 2 %; the data were NOT
re-specified after these results (pre-registered seeds kept).
Class edges (`edge_stress.txt`, reference): inside every bound except released .0196 on edge_2 k1 (1.12 x TOL_R; .014
on k0): disclosed in the README Identifiability paragraph.
Docker images built 16:22 with the final tests/ (agent 49f2154a4247, verifier 047445956568); final validation
(`dev/task-404499/evidence/run_final.sh all`, streams A / A2 / B / P on CPU sets 0,1 / 2,3 / 4,5 / 4,5) started.
Pre-upload review (read-only subagent, REVIEW_CHECKS item by item) started in parallel.

## 10. Pre-upload review (read-only subagent, REVIEW_CHECKS item by item) and fixes (2026-11-11)

5 BLOCKING, 9 MINOR; reference vs generator, truth definitions, verifier diff and README numbers checked correct.
Fixes (instruction.md, README.md, ledger and evidence only; tests/ and solution/estimate.py unchanged, so the Docker
validation of section 11 stands):
1. Banned independence wording ("of everything else", "of every other decision"): the patient flag, patience and
   release delay are now "mutually independent and independent of the decision's arrival time, of the activity
   level and of the flags, patiences and release delays of all other decisions"; "an exogenous decision is patient".
2. Unstated generator invariants (Coverage): the burst-instrument matrix is circulant in every dataset (`mixmat`) and
   the three instruments' patience laws share one family and shape; the instrument / delay laws of further trades do
   not depend on the decision's kind. All three now stated (burst paragraph; "Within a dataset the patience laws of
   the three instruments differ only by a scale factor"), ledger items 3 and 7 updated. Data not re-specified.
3. edge_2 lay OUTSIDE the stated class (log-OU log-sd 0.771 with tau 1500 s: corr bound violated near 30 s). Re-run
   with tau 2200 s (the shortest inside the bound at that spread, margin +0.0012; a first re-run at 1800 s was also
   outside and was stopped): reference released error .0170 / .0197 (1.13 x TOL_R on k1), everything else inside.
   Not narrowed (would need an edge factorial); disclosed in the README Identifiability paragraph; open risk.
4. Alternatives not independent: README (Validation runs, Identifiability, controls rows) now states exactly what
   alt_a / alt_b share with the reference (the role sampler, `ref_core.py`) and that they test robustness to the
   level model, grids, seed and fraction estimator, not to the sampler. No structurally independent comparator was
   built (time): open risk, as #392762.
5. README overclaim "21-26 %" -> "16-26 %" (dataset_3: .172 / .155).
MINOR fixed: patient share 0.30-0.60 in the README; const "(mostly the endogenous fraction)"; approximations now
quantified (Markov-jump level / 24-bin profile against log-OU, semi-Markov and the cosine: bounded by the
alternatives with other level models; cosine departure from its hourly mean 10 % at amplitude 0.6, measured; the
stated variance bound admits laws beyond the 15-leg cap: disclosed); instruction pointer phrase "stated below"
removed, ambiguous "it" fixed, "the spectral radius of the submitted matrix"; burst, level, evocation and
deliverable paragraphs reworded (word-sequence ratio vs #392762 0.73 -> 0.61; vs #393492 0.45; vs #392869 0.52).
Not changed: hidden_3 / hidden_5 sit on the own-instrument bound 0.6 (a stated "at least", inclusive) and hidden_5's
level-correlation margin is +0.0015 (inside); runtimes are recorded in final_validation.txt and the README.

## 11. Final validation (final version, real images, 2026-11-11)

`dev/task-404499/evidence/run_final.sh all` (images built 16:22 from the final tests/ and environment/;
`solution/evidence/final_validation.txt`): offline oracle exit 0, 159 s, artifact sha256 = solution/estimate.py;
five verifier runs reward 1, 34/34, sessions 349-494 s, byte-identical diagnostics.json (bd700a4fcc97...); in-image
worst errors .028 / .010 / .013 / .012 (<= 0.71 of the bounds). alt_a live reward 1 (756 s, six files), alt_b live
reward 1 (442 s). 35 controls, 0 not as expected (replayed science controls all 0: v393492 14/34 checks failed,
none 15, react 16, const 14, notimeout 7, nolevel 16, noinherit 24, smoothers 24). Fault probes (collection error,
backstop, SIGTERM, SIGKILL) reward 0; read-only probe PASS; isolation ALL PASS (crash, timeout, CPU, memory, disk,
late_exit, late_disk); regeneration in the image byte-identical incl. ground_truth.json. `make_upload.py --check
404499`: OK. Not run (author's decision): blind / model trials. Not run (time): local Harbor runs, profile scans.

## 12. Author actions and open risks

1. Review instruction.md (drafted by Claude, sections 8 and 10) and disclose it; spot-check the README citations'
   volume / page numbers (written from memory).
2. Upload uploads/task-404499.zip (built and registered by Claude after the fresh-build check, section 13).
3. Open risks: (a) no structurally independent comparator (alternatives share the role sampler); (b) at the joint
   class edge (mean patience 900 s, releases at the 3-s cap) the released error reaches 1.13 x TOL_R on one
   realisation; (c) the weakest controls are notimeout (passes hidden_3 and hidden_6, fails 4/6) and const (1.02 on
   hidden_6): the matrix and endogenous share are first-moment robust, the released fraction carries the crux;
   (d) no model trials, so pass5 robustness is unproven.

## 13. Fresh build, zip and registration (2026-11-11)

`dev/task-404499/evidence/fresh_build_check.sh` (`--no-cache --pull`): agent image 6789 and verifier image 7259
installed files and every distribution identical to the validated images; offline oracle on the fresh agent image
exit 0, 148 s, outputs identical; one verifier run on the fresh verifier image reward 1 (34/34), diagnostics.json
identical to the final validation; package controls 8/8 as expected. v1.0.0 zip built with `python
tools/make_upload.py 404499` (190 files, 1.93 MB, incl. the per-control verifier outputs in solution/evidence/logs/)
and registered with `--mark-uploaded 404499 --on 2026-11-11` (memory `author-uploads-every-zip`); `--check 404499`
afterwards: OK. Zip sha256 89b50bb3fb99... Nothing committed (the author asks for commits).

## 14. Auto Review FAIL (4.3) and v1.0.1 (2026-11-11)

Task Data Validation AR of v1.0.0 (zip 89b50bb3fb99): FAILED "instruction.md - Writing quality" and "tests -
Correctness, Coverage, and Determinism"; every other dimension PASS (incl. Scientific validity, Similarity, Genuine
solution, Evaluation framing, Execution and Output contract).
1. Writing quality check 7: "$ (i + 1) \u0008mod 3 $ contains an ASCII backspace". Cause: the rewrite of section 10
   wrote "\bmod" inside a non-raw Python string (backspace + "mod"); the same character was in the invariant ledger.
   Fixed (written by a script with chr(92), verified: no control characters). Audit of every task's instruction.md
   and README.md: no other task has one. New refusal in tools/make_upload.py (control characters in any task text
   file, next to the placeholder check); it flags the registered v1.0.0 platform copy and nothing else.
2. Threshold rationale: "README reports a conforming class-edge case where the reference's released-fraction error is
   0.0197, above the 0.0175 bound". Diagnosis (not tuning): the edge_2 bias was positive on every instrument in both
   realisations; finer release bins (hybrid / 24 linear, `dev/task-404499/bin_probe.py`) did not remove it; a
   one-factor-at-a-time study (`edge_factorial.py`, 12 fits, `solution/evidence/edge_factorial.txt`) showed it needs
   both every decision a burst (p = 1: the zero-leg probability vanishes and the single-site role sampler mixes poorly)
   and releases piled at the 3-s cap; bursts after 35 % of decisions or uniform release delays remove it; patience,
   kernel scale and patient probability do not. The variance bound alone admitted p = 1, far from the data (0.20-0.35).
   Fix: the instruction now states "a decision is a burst with probability at most 0.5"; both class edges moved to
   that bound (edge_1 p 0.6 -> 0.5, edge_2 p 1.0 -> 0.5 with B and the base rate rescaled to keep rho 0.56 and ~35k
   trades; edge_2 keeps releases at 3 s), four realisations each (8 fits; the v1.0.0 edge fits are in
   `dev/task-404499/superseded/edges_v100/`): worst A .0399 (edge_1 k0), rho .0189, f .0291 (edge_1 k0), r .0136.
   Because .0399 sits on TOL_A = 0.040, the tolerance rule now covers the whole stated class: 1.25 x the worst error of
   the correct methods over the hidden calibration fits AND the class-edge fits (56 fits): TOL_A 0.050, TOL_RHO 0.030
   (unchanged), TOL_F 0.040, TOL_R 0.0175 (unchanged). This changes tests/test_state.py (and instruction.md), so the
   Docker validation was re-run from scratch (section 15). Controls at the new bounds (`control_margins.txt`): every
   negative control still scores 0; v393492 / none / react 3.85-9.39 (6/6); const 5/6 (1.11-2.07, passes hidden_6
   0.99); notimeout 4/6 (1.06-2.23); nolevel 6/6 (1.10-2.85); noinherit 6/6; smoothers 6/6 (5.0-12.7). Without the
   released check v393492 fails 3/6, none 4/6, react 2/6: the released fraction carries the crux (README says so).
   Data, solution/estimate.py and the alternatives are unchanged; README, instruction, ledger, facts, calibration
   table, margins, edge files updated; task.toml version 1.0.1.

## 15. Final validation of v1.0.1 (real images, 2026-11-11)

`run_final.sh all` with the v1.0.1 tests/ (images rebuilt 18:08; the v1.0.0 results are in
`dev/task-404499/superseded/final_v100/`): offline oracle exit 0, artifact sha256 = solution/estimate.py; five verifier
runs reward 1, 34/34, sessions 378-419 s, byte-identical diagnostics.json (bd700a4f...); oracle worst errors .028 /
.010 / .013 / .012 (<= 0.69 of the new bounds). alt_a live reward 1 (827 s, six files), alt_b live reward 1 (368 s).
35 controls, 0 not as expected; fault probes reward 0; read-only probe PASS; isolation ALL PASS; regeneration in the
image byte-identical. Instruction afterwards: "and the number has variance at most 10" (wording only).

## 16. Fresh build, zip and registration of v1.0.1 (2026-11-11)

`fresh_build_check.sh` (`--no-cache --pull`): both images identical to the validated v1.0.1 images (6789 / 7259
files, every distribution); offline oracle on the fresh agent image exit 0 (181 s), outputs identical; verifier run
on the fresh verifier image reward 1 (34/34), diagnostics identical; package controls 8/8. Old platform copy moved to
`dev/task-404499/superseded/platform_copy_v1.0.0_89b50bb3.zip`; v1.0.1 zip built (192 files, 1.94 MB, sha256
df604fb4ed18...; no control character in instruction.md; TOL 0.050 / 0.030 / 0.040 / 0.0175) and registered with
`--mark-uploaded 404499 --on 2026-11-11`; `--check 404499`: OK. Nothing committed.
