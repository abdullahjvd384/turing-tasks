# Task #382876 — informed-trade-cascades (PROJECT_LOG)

The slot's earlier task (#382876, deleted in commit d96f1da8 with its folder, dev evidence and log) is not reused
(memory `task-id-reuse`: a new task under a cleared ID is expected).

**ID mix-up, renamed (2026-11-10).** The author's brief named both 382876 (first line) and 392708 (body); the task
was built, validated and first committed locally as #392708, but 392708 is in use on the author's other machine (not
yet pushed). At the author's request the two unpushed local commits were undone and everything was moved to
task-382876 (tasks/, dev/, docs/, zip, scripts; no change to the data, tests/, solution/estimate.py or
alternatives.py). The author had uploaded the zip to the 382876 slot on the platform. Logs and validation.txt keep
the old folder name of the runs. Any "392708" left below refers to that build name, or (sections 1 and 2) to the
other machine's slot.

## 1. Brief (2026-11-10)

Author's brief: study #393492 (trade-burst-reflexivity) and build a new task strongly similar in mathematical
structure with a meaningful new challenge, as #404460 was built (approved). Closely related variant. No model
evaluations, no benchmark credits. Pull main first; maximum parallelism; the author said all CPU cores are free and
stale jobs of other sessions may be cleared (none were running: no python / docker process at session start).
instruction.md: Claude drafts it (memory `claude-drafts-instructions`), every sentence listed for disclosure.

Session start: `git pull` (up to date, d96f1da8), `make_upload.py --check all` run. PLATFORM COPY AT RISK on other
tasks (392739, 392762, 392869, 393474, 393534, 393540, 394683, 404444, 404488, 404510 and others: socket wording,
code-span metacharacters, parametrize, atomic reward, synthetic plot, live alternatives) belong to other sessions:
reported to the author, not touched.

Similarity: the old #392708 (another slot, near-copy incident) was refused for 99 % instruction / 88 % solution-code similarity. This task's
instruction is written fresh (not an edit of #393492's), and `solution/estimate.py` is a new implementation (own
structure and names, vectorised kernel masses, the cause log-ratio bookkeeping); the verifier is the shared template.

## 2. Ideas (Phase 1), each killed or kept with numbers

1. **Nonlinear cascade-size tail** (score P(cascade of an exogenous decision >= K trades) by the exact multitype
   PGF with compound burst offspring; trap: plain-Hawkes Borel law / Poisson burst count). Analytic probe on
   #393492's nine specifications (`proto/pgf_probe.py`): Borel gap 0.002-0.096, mean-field 0.000-0.030; tails are
   dominated by the means. KILLED (no wide margin).
2. **Full-curve spillover with multi-leg spreads** (three delivery months; outright slices, calendar spreads,
   butterflies; score P(cascade trades all three months); trap: independent leg instruments with the same marginal
   matrix). Analytic probe (`proto/spill_probe.py`, four specs): true 0.113-0.141, iid-leg shortcut 0.084-0.119
   (gap 0.02-0.04). KILLED (first moments dominate again).
   Lesson (both): every first-moment target is robust to misspecified heterogeneity unless the target weights the
   types differently from the data (as #404460's heritable status does).
3. **Cause-dependent response (CHOSEN).** Trades of exogenous decisions evoke Poisson(B0[i][j]) decisions, trades of
   evoked decisions Poisson(B1[i][j]), B0 >= B1 entrywise (informed flow leaves a permanent footprint; reactions to
   reactions are weaker). The cause is inherited along bursts: the further trades of an exogenous burst evoke with
   B0. Scored: B0, B1, the reaction-only reflexivity R = rho((I + M) B1) (the growth factor per generation of every
   cascade from generation 1 on) and the realised endogenous fractions. Trap (default attractor): one pooled
   matrix, #393492's whole model, converges to the trade-weighted average Bbar of B0 and B1 and overstates R by
   construction (exact `reflexivity_pooled` in the truth). Long diagnostic: separating B0 from B1 needs the latent
   cause of every parent trade, which is confounded with the hidden activity level (level clustering looks like
   endogenous trading) and with the bursts (an exogenous burst's further trades are exogenous and strong).

## 3. Kill-fast bench (`dev/task-382876/proto/`, 2026-11-10)

`gen.py` (four bench specs p1-p4 on #393492's generator functions, seeds 71-74, 29-46k trades), `ref.py` (#393492's
SEM + the cause log-ratio per trade summed per decision, `--pooled` = #393492's model), 300 sweeps, 4 workers,
107-169 s per fit. Worst |error| per file (B0 / B1 / R / f):

| method | p1 | p2 | p3 | p4 |
|---|---|---|---|---|
| reference, start 0 | .060 / .017 / -.012 / .013 | .029 / .016 / +.003 / .012 | .019 / .022 / -.014 / .008 | .022 / .017 / +.010 / .004 |
| reference, start 1 | .047 / .018 / -.015 | .029 / .017 / +.000 | .010 / .022 / -.015 | .024 / .017 / +.009 |
| pooled (#393492) | .127 / .053 / +.161 / .045 | .141 / .050 / +.123 / .038 | .122 / .058 / +.183 / .043 | .087 / .047 / +.125 / .026 |

## 4. Go/no-go (2026-11-10): GO

Information wall passed (B1, R, f within 0.022; B0 within 0.06, the p1 entry B0[1][1] off by +0.06 / +0.047 in
both starts, a property of that realisation); two starts agree within 0.013. The pooled model misses R by 0.12-0.18
(9-13x the reference's worst R error) on every file, by construction. B0 needs a wider tolerance than B1.

## 5. Build (2026-11-10)

- `tests/generate_data.py` (new code): 3 development specs (seeds 81-83) and 6 hidden (7081-7086), pre-registered
  before any fit on them; level forms jump / logou / semimarkov, burst laws poisson / geom / fixed, delay shapes
  exp / unif / beta; hidden R 0.34-0.58, `reflexivity_pooled` 0.13-0.17 higher (exact). Base rates rescaled once
  (before any fit) to 32.9-37.0k trades per file.
- Physical-premise review (read-only subagent, check 10) on the first SPECS: FAIL as told, PASS likely after fixes.
  Changed before any fit on the shipped seeds: hidden_6 was a directed ring with self-excitation 0.04 (no
  mechanism): now a liquid-to-illiquid lead-lag hierarchy with dominant self-excitation (B1 diagonal 0.20-0.24),
  rates rescaled to 34k trades; output keys `*_impact` renamed `exogenous_response` / `endogenous_response`
  ("impact" means price impact); task name `turing/informed-trade-cascades`. Wording fixes for README and
  instruction: B0/B1 are effective average responses to the observable footprint of each cause; Kyle (1985) only for
  permanent vs transitory impact; measured ratio range (diagonal 1.50-2.38, 1.00 for hidden_3 instrument 2, cross
  1.5-3.0, entries with B1 = 0 < B0: spillover only from informed trades); hidden_3 instrument 2 named as an
  instrument whose exogenous flow is uninformed (rebalancing / payment flow); idealisations listed (response
  depends on the cause only; reactions never inherit information; one kernel for both causes; burst law
  independent of the cause; independent levels; complete record); R is the reaction-only growth factor, the
  literature's pooled branching ratio corresponds to `reflexivity_pooled`; rho((I + M) B0) up to 1.0 is harmless
  (one generation only).
- Verifier: `dev/shared/verifier_template/` adapted by a parallel stream (keys, contract, one class per dataset).
- Correct alternatives (`solution/evidence/alternatives.py`, run LIVE in the verifier as estimator directories
  built by `dev/task-382876/build_alts.sh`): `alt_mmpp` (free 8-state Markov-modulated level, R from the counted
  endogenous trade-level matrix, f from label counts, 340 sweeps, seed 11) and `alt_ar` (log-AR(1) level with the
  full discretised transition, 320 sweeps, seed 23). Both share the reference's role sampler and kernel code.
- Controls: switches in `solution/estimate.py` (`--pooled`, `--nolevel`, `--noburst`, `--noinherit`, combinable);
  GPT-6's pooled smoother (`smoother_gpt.py`, copied from #404460's evidence) via `smoother_wrap.py`.
- Spec validation BEFORE shipping (reference and pooled on realisation k = 1 of every hidden spec,
  `dev/task-382876/val.log`): reference worst 0.039 (B0) / 0.023 (B1) / 0.024 (R, both signs) / 0.018 (f); pooled R
  +0.10 to +0.14 on every spec. No specification changed. Shipped files then generated from the pre-registered
  seeds (offset 0) and kept: dev 33,670-37,032 trades, hidden 32,924-35,939.
- Queue `dev/task-382876/jobs_main.txt` (87 fits, 4 workers, `run_q.sh`; the first launch failed in 12-18 s per
  job because the hidden files are named hidden_trades.csv: staged plain-named copies in `dev/task-382876/shipped/`,
  relaunched).

## 6. instruction.md: drafted by Claude (author's standing choice) — disclose every sentence

Written fresh for this task (not an edit of #393492's text); the execution, sandbox, package, pass/fail and closing
sentences are the repository's current required wording (from #404444 v1.2.1). Sentences, in order:
1. Title "Responses to Exogenous and Evoked Trading Decisions".
2. Objective-first opening: estimate how many decisions one trade evokes when it comes from outside trading activity
   and when it is itself a reaction, the reaction-only reflexivity and the endogenous share; development record
   paths; true values not provided; 30 days, one exchange trading around the clock.
3. Files: trades.csv (time, instrument; seconds since 00:00, sorted, ms; labels 0-2), record.csv (start/end 0 and
   2592000), complete record, nothing before start.
4. Decisions and exogenous arrivals: one decision per trade, primary trade, exogenous (not evoked by any recorded
   trade) or evoked by one parent; intensity L_i(t) s_i(t); shape repeats daily, max/min within any hour <= 1.8
   (generated <= 1.704); level form not given, independent of trades, instruments independent with a common law,
   same distribution at every t, SD <= 0.9 x mean (generated CV <= 0.795), corr >= 1 - u/1200 for u >= 30 s
   (tightest margin +0.0026, hidden_5).
5. Bursts: any decision; further trades on any instrument 0.01-2 s after the primary (true clock, ms clause); a
   further trade has no trades of its own; one count law for every primary instrument, variance <= 10 (generated
   <= 3.36 including zeros); instruments and delays independent given the number, instrument law may depend on the
   primary instrument, one delay law; laws not given, may differ between datasets, independent of time, level and
   cause; decisions independent; nothing marked.
6. Cause and response: cause inheritance (all trades of an evoked decision endogenous with the decision's parent);
   every trade evokes, strength depending on its cause; intensity contributions B0 g_j (exogenous trade) and
   B1 g_j (endogenous trade), additive; interpretation as expected numbers of evoked decisions; B0 >= B1 entrywise
   in every dataset (stated fact, input-domain rule); one kernel for both causes, family and ranges.
7. Reflexivity: A1 definition (endogenous i-trades whose parent is one endogenous j-trade, every trade of each
   evoked decision); R = spectral radius of A1, the growth factor per generation once a cascade's trades are
   reactions; R < 0.65 in every dataset (generated <= 0.560).
8. Deliverable: estimate.py, helper files, the run command, four keys and their shapes ("entry j of inner list i").
9. Additional datasets: 32,000-36,000 trades (generated 32,924-35,939), no more than the largest development
   dataset (35,939 <= 37,032); limits, sandbox, reset, exit status, read-only (current required wording).
10. Packages (required wording).
11. Accuracy paragraph with the four tolerances (from calibration) and the variant-13 sentence; closing line.

## 7. Calibration and controls (2026-11-10, laptop fits, 87 jobs, 4 workers)

- Tolerances (rule fixed before the results; 48 fits: reference k = 0-3, alt_mmpp / alt_ar k = 0, 1): worst 0.0480
  (B0, ref k3 hidden_6) / 0.0236 (B1, alt_ar k1 hidden_1) / 0.0268 (R, ref k2 hidden_6) / 0.0183 (f, ref k2
  hidden_4) -> TOL_B0 0.060, TOL_B1 0.030, TOL_R 0.035, TOL_F 0.025 (`solution/evidence/calibration_table.txt`).
  Reference on the shipped files: worst ratio 0.64; development files 0.029 / 0.012 / 0.011 / 0.015.
- Margins (worst check / tolerance per hidden file, `control_margins.txt`; every control fails 6 of 6): pooled
  2.90-3.97 (R), nolevel 1.35-2.75, noburst 9.2-13.3, noinherit 1.41-2.30 (R), pooled_nolevel 4.1-5.1, smoother_s3 /
  s15 9.3-15.0. OPEN RISKS: nolevel on hidden_6 (1.35, f) and noinherit on hidden_2 (1.41, R) are the narrowest.
  Laptop runtimes with four fits at once: reference 113-149 s, alt_mmpp 103-132 s, alt_ar 259-293 s per file.

## 8. Pre-upload review (read-only subagent, REVIEW_CHECKS + CLAUDE.md) and fixes (2026-11-10)

Instruction edits (Claude-written, for disclosure): "It is independent of the trades" -> "It is exogenous: its path
is not influenced by the trades, the bursts or the evocations" (A1.6 wording, joint law); "nothing before `start`
affects it" -> "no trade before `start` affects it" (the level starts before the record); "not evoked by any
recorded trade" -> "not evoked by any trade"; removed the consequence sentence "So B0[i][j] and B1[i][j] are the
expected numbers of ... decisions evoked by one exogenous and by one endogenous ... trade" (A1.1 restating); the
B0 >= B1 fact now closes the response sentence.
README fixes: alternatives paragraph stating exactly what both share with the reference (role sampler, kernel code,
burst laws) and what differs (level model; alt_mmpp also the R and f estimators; sweeps, seeds), "re-discretisation"
wording removed; attainability corrected to worst ratio 0.80 over 48 fits (0.76 on the shipped files); spacing
3.3-5.0 min per instrument; exogenous decisions 48-121 per day; premise rows added (burst legs 15-40 % cross-instrument,
delay shapes; rho((I + M) B0) sourced); B0/B1 ratio stated as a modelling assumption whose direction, not size, is
sourced; sibling task IDs removed from the README (similarity); log-normal level values argued in Identifiability
(alt_mmpp's free 8-point level passes). Evidence: parent-trade counts, trade spacing, rates and burst-leg shares
added to facts.txt; development-file errors to calibration_table.txt.
Similarity measured by the reviewer: instruction vs #393492 0.61 word-sequence ratio (about 330 of 757 shared words
are required boilerplate), vs #404460 0.57; estimate.py about 14 % identical lines with either. Accepted risk
(as in #404460): both alternatives share the reference's role sampler; README says so.

Second physical-premise review (read-only subagent) after the first fixes: FAIL on README wording only (no
regeneration). Fixed: rho((I + M) B0) given exactly (0.565-1.003, above 1 on hidden_6, never compounds); the
reaction-delay row now states that Hardiman et al. measure a shallower tail from sub-millisecond lags and that the
generated steeper, second-scale kernel is a thin-market assumption; burst rows cite sweep / slicing executions
(Chakravarty et al. 2012) instead of minutes-long metaorders (Toth et al. removed); cross-instrument rows cite
lead-lag work (Huth and Abergel 2014; Lo and MacKinlay 1990; Hasbrouck 1995 removed); base rate called an assumption;
venue type (crypto-asset venue) and peak hours given; idealisations extended (no weekly cycle, fixed parameters,
linear excitation, kernel by parent instrument only).

## 9. Final validation (final version, real images) and delivery (2026-11-10)

- Docker Desktop was not running at first (started it); `docker_precheck.ps1` READY after the laptop fits ended.
  `dev/task-382876/evidence/run_final.sh`: images built once, streams A and B in parallel (the 2-GB VM).
- Stream A: offline oracle (agent image, --network none, solve.sh) exit 0, 242 s, artifact sha256 =
  solution/estimate.py; five verifier runs on that artifact: reward 1 each, 34/34, pytest sessions 533-672 s,
  byte-identical diagnostics.json (sha256 fc31d381ce24a5ed...). In-image errors at most 0.038 / 0.019 / 0.011 / 0.017,
  added to the calibration as refimage (54 fits): tolerances unchanged.
- Stream B: every control as expected (control_results.json); alt_mmpp live reward 1 (514 s session), alt_ar live
  reward 1 but 3140 s for six files (about 520 s per file next to stream A): too close to the 600-s limit. Fix:
  alternatives.py's FFBS uses the band of the AR transition (entries >= 1e-17 of their row's largest), output
  byte-identical to the dense code on two files (10 and 30 sweeps), so its calibration fits stand; re-run live alone
  (`run_c.sh`): reward 1, 658 s for six files (about 110 s per file). Fault probes (collection error, 20-s backstop,
  SIGTERM, SIGKILL) leave reward.txt = 0; isolation ALL PASS (incl. CPU, memory, disk limit paths); regeneration
  byte-identical incl. ground_truth.json.
- README / instruction edits after the Docker images were built touch neither image (tests/ and solution/estimate.py
  unchanged since the build), so every Docker result holds for the final files.
- `make_upload.py --check 392708` (build name): OK. Zip (51 files, 1.50 MB).
- Not run (author's decision): blind / model trials. Not run (time): local Harbor runs, profile scans.
- Regenerable data (dev/task-382876/val, shipped, specs_check, proto/data, alt, alt_dense, out) are not committed.

## 10. Author actions

1. Review instruction.md (drafted by Claude; every sentence in section 6, edits in section 8) and disclose it.
2. Open risks: no trials (pass5 robustness unproven); narrowest control margins nolevel 1.35x (hidden_6, f) and
   noinherit 1.41x (hidden_2, R); both correct alternatives share the reference's role sampler (stated in README);
   README is longer than the 40-90-line guide (premise table and controls table required).

## 11. Upload (2026-11-10)

The author uploaded the v1.0.0 zip (built as uploads/task-392708.zip, sha256 3ba349f9c499) to the 382876 slot on
the platform. After the rename it was recorded with `make_upload.py --mark-uploaded 382876` (the copy actually
uploaded). The rebuilt zip of the renamed folder differs from it only in evidence-file paths and IDs (no change in
the data, tests/ or the solution code); re-uploading it is optional. Regenerable scratch (val, shipped, specs_check,
out, alt, alt_dense, proto/data, probe fit logs) was deleted from dev/task-382876 at the author's request.
