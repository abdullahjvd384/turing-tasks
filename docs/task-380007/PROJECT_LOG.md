# Task #380007 — informed-trade-reflexivity (PROJECT_LOG)

Platform slot #380007 held the upload of the folder task-381730 (hawkes-branching-inference; deleted from the repo 2026-11-16) until
2026-11-14. The author moved that task to a new platform id (to be reserved) and gave slot #380007 to this NEW task
(author, 2026-11-14: "This task id is for platform task id 380007 so do not worry for task 381730"). Nothing of
381730 is reused here.

## 1. Brief (2026-11-14)

Author's brief: study #393492 (trade-burst-reflexivity, accepted, both pass5 models failed) and build a closely
related variant with a meaningful new mathematical challenge (as #404460, #392869 and #392708 were built). No model
evaluations or benchmark credits. CPU constraint: every core is used by the #392762 session; heavy jobs must wait
until the author frees the cores ("stop and give me the note that I want to run the heavy jobs now").

Session start: `make_upload.py --check all` run. Open refusals of OTHER tasks (reported, not touched): PLATFORM
COPY AT RISK for 393448 (13 rules), 394683 (20), 404404 (2), 404488 (1), 404499 (3) and others above them in the
output (common-driver level rule, dependency pins, CPU watchdog, rmtree in offline_oracle.py).

## 2. Idea (Phase 1)

#393492 inspected in full (instruction, README, PROJECT_LOG, estimate.py, generate_data.py, verifier). Its crux:
bursts after every decision with cause inheritance, `A = (I + M) B`. Used variants of the same base (cannot be
reused): burst propensity by parent role (#404460), response by role in the decision (#392869), impact-weighted
response (#392708), signed flow (#404404), superseded reactions (#404488), anticipatory trades (#392762), fast hedges
(#393445), split orders (#394683), patient orders (#404499), common shocks (#390027), level-scaled response (#404444).

Candidates killed (argued or measured, 2026-11-14):
1. **Delayed publication of one venue** (off-exchange prints reported 0-10 s after execution; reactions start at
   publication, the trade's own timing is on execution). Killed on reasoning: a role swap inside one decision (the
   leg recorded before its primary) changes neither the decision's cause nor its parent, so the trade-level matrix
   and the fractions are invariant to it; the crux reduces to widening the leg window for pairs with the delayed
   venue (shallow). A large delay (MiFID 60 s) would leave the legs weakly identified. Also: modern tapes carry the
   execution time of reported trades (premise risk).
2. **Periodic call auctions / batched timestamps.** Killed: with no same-auction evocation, E[counts | observed
   past] is a linear filter of observed counts, so a first-moment regression recovers the trade-level matrix
   without separating bursts (the problem becomes easier, cf. HARDENING #392739 lesson 1). 1-s timestamp rounding:
   same invariance as 1.
3. **Cause-dependent burst law**: already the structure of #404460 (burst probability by the parent's role).
4. **Overdispersed / mark-heterogeneous fertility**: mean-preserving heterogeneity, weak bias (HARDENING #392739).
5. **Near-critical parameterisation alone**: no new reasoning, 99 % instruction similarity risk.

Chosen: **cause-dependent fertility.** A trade of an exogenous (information-driven) decision evokes `B_X`, a trade
of an evoked (reactive) decision evokes `kappa B_X`; legs inherit the decision's cause and so its fertility. Scored:
`A_X = (I + M) B_X`, `kappa`, the spectral radius of the feedback matrix `kappa A_X` and the endogenous fractions.
The standard model (one matrix) cannot produce two responses; its pooled matrix overstates the feedback radius
("apparent criticality" from the first-generation response to information). Inference needs the latent cause
jointly with the cascade: the conditional of a primary trade's role carries the fertility factors of every trade
of its decision (a flip re-prices all their children).

## 3. Kill-fast prototype (`dev/task-380007/proto/`, 2026-11-14)

`sim.py` (common-factor level, bursts with inheritance, fertility by cause), `sem.py` (SEM with modes `two` = free
B_X and B_N, `kappa` = B_N = kappa B_X, `one` = shared, the #393492 model). Errors (worst |dA_X| / worst |dA_N| /
d rho(A_N) / worst |df|), 200-300 sweeps:

| file | method | A_X | A_N | rho_N | f |
|---|---|---|---|---|---|
| p1 (28k trades, free B_N) | two | 0.073 | 0.055 | +0.021 | 0.010 |
| p1 | one | 0.154 | 0.166 | +0.247 | 0.013 |
| p2 (24k, free B_N) | two | 0.026 | 0.086 | +0.028 | 0.019 |
| k1 (kappa 0.35) | kappa | 0.044 | 0.016 | +0.015 | 0.019 |
| k1 | one | 0.175 | 0.146 | +0.222 | 0.018 |
| k2 (kappa 0.25) | kappa | 0.031 | 0.015 | +0.028 | 0.027 |

Decision: free `B_N` entries are too weakly identified (a child of an exogenous parent and a child of a nearby
endogenous parent are confounded under a broad kernel); the stated proportional form `B_N = kappa B_X` pools the
nine entries and recovers `kappa` within 0.025. GO with the proportional form. The fractions do not discriminate.

## 4. Build (2026-11-14)

- `tests/generate_data.py`: 9 specifications (dev seeds 801-803, hidden 8101-8106), kappa 0.22-0.50 (dev 0.25-0.45),
  common factor C and instrument factor D (jump / logou / semimarkov), bursts poisson / geom / unif, delay exp /
  unif / beta. Checked facts (all specs): shape max/min within one hour <= 1.519 (stated 1.6); SD/mean of L <=
  0.767 (stated 0.9); corr-bound slope <= 0.8 x 1/1200 (jump, tau 1500; logou <= 0.673, so the 10-s grid satisfies
  the bound from u = 21 s, stated 30 s); rho(A_X) <= 0.799 (stated 0.85); leg-count variance <= 4.63 (stated 10).
  Trade counts after the rate adjustment of hidden_2 / dev_2: to be re-measured at validation.
- `solution/estimate.py`: SEM over roles (exogenous primary / leg / evoked primary), cause-dependent fertility with
  decision flips, factor level (common + instrument refresh processes, FFBS), kernel M-step with BX profiled out
  over both parent causes, closed-form (BX, kappa) alternation; 300 sweeps, seed 0. Switches for controls:
  `fert` (damped / shared / firstgen), `bursts`, `inherit`, `level_model`.
  Smoke test on a fresh realisation of hidden_1 (seed offset 1, 86 s): A_X 0.047, kappa +0.001, rho_N -0.007,
  f 0.015; shared: 0.236 / +0.78 / +0.258 / 0.046; firstgen: 0.057 / -0.21 / -0.153 / 0.032.
- Verifier: `dev/shared/verifier_template/` copied 2026-11-14 (template HEAD 1cc2831a, CPU-watchdog and runtime
  gate included), adapted by `dev/task-380007/port_verifier.py` (contract keys, data file names, checks,
  diagnostics). Tolerances PROVISIONAL until calibration.

## 5. instruction.md: drafted by Claude — disclose every sentence (author to review / rewrite)

The whole of `tasks/task-380007/instruction.md` was written by Claude Code (author's standing choice, memory
`claude-drafts-instructions`). The contract paragraphs (additional datasets, limits, sandbox, reset, exit status,
read-only directories, packages, pass/fail sentence variant 15, closing line) follow #392762's current wording with
this task's names and numbers; the factor-level paragraph follows #392762's common-factor wording. Sentences:
1. Title "Cause-Dependent Trading Reflexivity".
2. Objective: program reads a 30-day record of three instruments (venue trading around the clock) and estimates the
   response to exogenous trades, the damping of the response to endogenous trades and the endogenous shares; dev
   records without truth at the three paths.
3. File paragraph: trades.csv rows (time in s since 00:00 day 1, ms rounding, non-decreasing; instrument 0-2),
   record.csv start/end (0 and 2592000); complete record, nothing before start, trades after end not recorded.
4. Decision paragraph: one decision per trade, unmarked; primary trade; exogenous or evoked by one earlier trade
   (parent of every trade of the decision); exogenous trades / endogenous trades.
5. Burst paragraph: any decision may be a burst; further trades 0.01-2 s after the primary (true time), ms clause;
   further trades never lead; one count law for every primary instrument and both causes, variance <= 10;
   instruments and delays independent given the count, instrument law may depend on the primary instrument, one
   delay law; laws not given, may differ between datasets, independent of time and level; decisions independent.
6. Level paragraph: rate L_i s_i; daily shape, may differ by instrument and dataset, max/min over any hour <= 1.6
   (1.25 after the premise fix of 5a; replaced 2026-11-15 by the stated cosine form, see section 7);
   L_i = C D_i; four paths independent and exogenous; forms not given, may differ; D_i one law; log-normal, same
   distribution at every t; corr bound for u >= 30 s; SD <= 0.9 mean.
7. Evocation paragraph (NEW): linear Hawkes with the trade's effect depending on its cause; w = 1 exogenous,
   w = kappa endogenous; for every trade of a decision; kappa one number per dataset, same for every pair,
   0.1 <= kappa <= 0.7; g_j depends only on j, not on the cause; truncated power law, ranges.
8. Definitions: A_X (counts every trade of the evoked decisions; per exogenous parent), kappa A_X for an endogenous
   parent (feedback matrix A_N); rho(A_X) < 0.85.
9. Deliverable paragraph: keys response_matrix (entry j of inner list i), damping in [0, 1], endogenous_fraction.
10. Additional datasets / limits / sandbox / reset / exit / read-only (#392762 wording); trade-count range and ratio
    TO BE FILLED after the shipped data exist.
11. Packages (#392762 wording).
12. Accuracy paragraph with TOL_A / TOL_K / TOL_RHO / TOL_F placeholders (filled after calibration) and the
    variant-15 sentence; closing line.
Filled 2026-11-15 (Claude, factual): sentence 10 now "Each additional dataset contains between 30,000 and
40,000 trades, no more than the largest development dataset." (shipped counts); sentence 12 now "Absolute error must
not exceed 0.095 for each entry of `response_matrix`, 0.080 for `damping`, 0.040 for the spectral radius and 0.030 for
each endogenous fraction." (calibrated TOL_* constants).

## 5a. Strict check-10 premise review (read-only subagent, 2026-11-14): FAIL, fixed before any data was shipped

Main defect: the README named price-impact persistence as the channel through which reacting traders tell the
cause, but pairs trade every 170-270 s and a quarter of the reactions come within 2 s, so persistence is not
observable when they react (the #404488 pattern). Fix A taken (contract unchanged): the channel is the clip size on
the public feed at print time (informed traders trade larger clips, Easley and O'Hara 1987); perfect recognition is a
stated idealisation, to be MEASURED by re-simulation with 10 / 20 / 30 % misclassified clips (heavy job, before
upload). Further fixes: "cross-pair arbitrage" removed from the evoked-decision story (c >= 2 s is too slow); kappa < 1
stated as assuming momentum-type reactions dominate; overclaimed citations removed or marked "to be checked"
(Makarov-Schoar, Lillo et al. 2005 / Bouchaud et al. 2009 for 2-s bursts, Hardiman / Bacry for c and gamma ranges,
pooled-ratio comparison); daily amplitude scaled by 0.6 (0.18-0.51, peak/trough <= 3.1; within-hour ratio now
<= 1.167, instruction states 1.25); hidden_6 cyclic structure justified as lead-lag of pairs sharing a base asset;
trade counts per day to be taken from the shipped files. Instruction also gained "on nothing else" and "nor on
whether the decision is exogenous or evoked" for the leg instrument / delay laws (invariant audit: the oracle uses
their cause-independence).

Light checks done: `alternatives.py --level mmpp` (Bayesian comparator) on h1_k1: A_X 0.054, kappa -0.001,
rho_N -0.012, f 0.022 (91 s). `make_upload.py --check 380007`: 9 refusals, all pending items (ledger item 12, TOL
placeholders in the instruction, README evidence sections: expert time, references, offline oracle, five verifier
runs, alternatives, independent comparator row, synthetic plot).

## 6. Heavy jobs (cores freed by the author's 392762 session; watcher `dev/task-380007/wait_for_cores.sh` reported FREE 2026-11-15 00:47)

1. **Spec validation** (00:47-00:53, `stage_validation.sh`, offset 1 of all 9 specifications, reference + `shared`):
   reference worst |dA| 0.055, |dkappa| 0.022, |drhoN| 0.020, |df| 0.020; `shared` kappa +0.50..+0.78, drhoN
   +0.15..+0.27 on every specification. Offset-1 trade counts 30,484-40,139. No specification changed afterwards.
2. **Shipped files** generated from the pre-registered seeds (801-803, 8101-8106) at 00:53 and kept: development
   31,747 / 31,120 / 41,387 trades, hidden 32,105 / 30,364 / 34,949 / 39,478 / 31,688 / 37,916. Instruction trade-count
   sentence filled ("between 30,000 and 40,000 trades, no more than the largest development dataset"); ledger item
   12 filled, `invariant_ledger.txt` ends ALL STATED.
3. **Calibration + controls** (99 fits, `stage_cal.py`, `jobs_cal.txt`, 00:53-01:24, all OK): reference on shipped
   hidden + offsets 1-3 (24 fits), `alt_ar` and `alt_mmpp` on shipped + offset 1 (24), every negative control on the
   shipped files (48), reference on the development files (3). Tolerance rule (README) -> TOL_A 0.095 (alt_ar
   hidden_2 k0 0.0747), TOL_K 0.080 (ref hidden_3 k2 0.0611), TOL_RHO 0.040 (alt_ar hidden_6 k0 0.0301), TOL_F 0.030
   (alt_mmpp hidden_1 k1 0.0230). Worst ratio of a correct fit 0.79. Controls (worst check / bound per file):
   shared 6.3-9.8, firstgen 3.8-9.6, nobursts 7.2-13.7, noinherit 6.1-9.4, nolevel 2.5-3.9, smoothers 10.1-14.0,
   all fail 6/6; `indep` fails 4/6 at 1.02-1.17 (fractions) and passes 2: a near miss, NOT claimed as a crux (README
   says so). Scheduled plan item "approximation-free variant" dropped: two alternatives as in 392762.
4. **Class-edge attack** (`edge_specs.py`, 30 fits): first rates gave edge_1 25k and edge_3 52k trades (outside the
   stated 30k-40k), base rates rescaled before any fit (first data in `dev/task-380007/superseded/edge_first_rates`).
   Reference <= 0.85 of every bound; alt_ar <= 0.97; alt_mmpp 1.07 (TOL_K, kappa 0.70 edge) and 1.10 (TOL_RHO, slow
   kernels) on two of six; shared 3.8-11.3, firstgen 1.8-14.0. Reported as is in the README.
5. **Misclassification study** (premise fix A of section 5a; `solution/evidence/misclassification.py`, 12 fits):
   hidden_1/3/6 at misperception 0 / 0.1 / 0.2 / 0.3. Against the generating kappa the reference moves by
   +0.05..+0.10 at 0.1 and +0.26..+0.38 at 0.3 (NOT negligible); against the effective model
   kappa_eff = ((1-e) kappa + e) / ((1-e) + e kappa), A_eff = ((1-e) + e kappa) A_X it is within -0.051..+0.070
   (kappa), 0.030 (rhoN), 0.034 (A). README Physical premise states this and reads kappa as the damping applied on
   average, recognition errors included.
6. **Synthetic plot section 3** (labels): naive conditioning on the true causes gives an excess-density ratio
   0.65-1.2, not kappa (cluster members react in the same bins); first wording "about kappa" corrected before
   shipping the text.
7. **Docker** (2026-11-15): both images built `--no-cache --pull` (agent 38a0ea7bdbb1, verifier d243c8d1fc21);
   offline oracle exit 0 in 163 s, artifact sha256 = solution/estimate.py; five verifier runs, live controls,
   isolation check, fault probes, regeneration: see `solution/evidence/final_validation.txt`.

Evidence scripts ported from 392762 (renamed images / containers `informed380007-*`, `infctl-`, `infprobe-`,
`infoorc-`; new contract keys): calibrate_table, collect_answers, compare_runs, control_margins, facts,
synthetic_plots, offline_oracle, verifier_runs, isolation_check, probes, probe_readonly; edge_specs and
misclassification are new.

## 7. Read-only REVIEW_CHECKS pass (subagent, 2026-11-15) and fixes

`make_upload --check 380007` was OK before the pass; the reviewer found 12 items the linter does not catch.

Fixed the same day (text only, no data change):
- Instruction (Claude, minimal factual / writing corrections, for disclosure): story residue "from a venue that
  trades around the clock" deleted (sentence 1); equal-time rows "in increasing label order" (sentence 2, generator
  lexsort); leg instrument "gives the primary trade's instrument a probability of at least 0.6" (sentence 5); the
  daily shape STATED as s_i(t) = m_i (1 + a_i cos(2 pi (h(t) - h_i) / 24)) with 0 <= a_i <= 0.65 (replaces the
  1.25-per-hour bound; sentence 6); "the standard deviation of log C(t) is at least that of log D_i(t)" (sentence 6);
  factor symbol X -> F and kernel lag s -> tau (clash with A_X and s_i); "different parameters" -> "other
  parameters"; the accuracy paragraph's restating first sentence folded into the bound sentence ("absolute error
  must not exceed 0.095 for each entry of `response_matrix` against A_X, ..."). Ledger item 13 lists the four
  relations.
- README: internal task ids removed; "in expectation" for the pooled model's counts; comparator margin 0.65 (live,
  in-image) instead of 0.61 (laptop); premise-table hidden / development ranges separated; "slower liquidity takers"
  -> "algorithmic liquidity takers"; `indep` wording harmonised; approximation sizes (24-bin profile about 8 %,
  60-s level grid at most 4 % of steps, 15-leg cap 1.7 % at edge_1); plot table labelled as laptop fits with the
  in-image reference values. task.toml: "heavy-tailed delay" -> "truncated power-law delay".
- facts.py checks the three newly stated facts (ALL OK).

OPEN (structural, need the author's decision; each needs heavy jobs):
1. Class-edge attack: comparator alt_mmpp exceeds a bound on 2 of 6 edge sets (1.07 TOL_K at kappa 0.70, 1.10
   TOL_RHO at c = 20 s); edge_2 is now outside the stated class (common log-sd 0.40 < instrument 0.65) and must be
   re-specified anyway.
2. Physical premise / observability: clip size cannot mark the legs (child clips are small); 10 % misperception
   moves kappa by up to +0.098 (> TOL_K) from the generating value; kernel mode at lag 0 vs a reaction latency.
3. hidden_6 one-way ring and hidden_3 uncoupled instrument 2 lack a cited mechanism (B1.9).
4. `indep` near miss (4 of 6 at 1.02-1.17) vs "models must fail by a wide margin".
5. Similarity to #392762 (instruction 0.72 by difflib, estimate.py 0.46): contract / level paragraphs reuse its
   wording; the author's rewrite of instruction.md would address the instruction part.

Not run (author's decision): blind / model trials.

## 8. v1.1 redesign (author's decisions 2026-11-15, after section 7) and full re-validation

Author's answers: premise -> "Model misreads" (misreading built into the stated model, kappa = effective damping);
re-spec -> replace the hidden_6 ring and the uncoupled hidden_3 instrument; later -> "Strengthen common factor"
(after the first v1.1 calibration showed `indep` failing only 1 of 6 at 1.04); cores free.

Model: each trade has a weight W (exogenous: 1 w.p. 1 - e, lambda otherwise; endogenous: lambda w.p. 1 - e, 1
otherwise), one draw per trade, independent given the cause; B_X = E[W | exogenous] B, kappa = E[W | endogenous] /
E[W | exogenous]. Instruction evocation paragraph rewritten by Claude (disclose): weight sentences, "Conditional on
whether a trade is exogenous, its weight is drawn independently of ...", 0 <= e <= 0.15, 0 <= lambda < 1, kappa
defined as the ratio of expected weights with 0.1 <= kappa <= 0.7. The reference is unchanged (mean-weight
approximation; measured size in the README). misclassification.py / .txt retired to
`dev/task-380007/superseded/v1_0_0_evidence/` (the effect is now in the model).

Specifications: e = .08/.12/.05 (dev), .10/.06/.14/.08/.12/.15 (hidden); hidden_3 instrument 2 coupled (B_X row /
column 0.04-0.06, self 0.12), hidden_6 a leader pair (pair 0 -> 1, 2 at 0.30; Makarov and Schoar 2020); common factor
log-sd 0.58-0.65, instrument 0.28-0.32 (share of log-variance 0.77-0.83). Edge sets: edge_1 / edge_3 e = 0.15,
edge_2 common 0.545 / instrument 0.54 (inside the new stated relation), base rate raised once (28,644 trades < 30k
before any fit; first data in superseded/edge2_low_rate).

Sequence (all fits OK): v1.1 weak-C validation (seeds 811-813 / 8111-8116) -> calibration (TOL 0.080 / 0.110 /
0.045 / 0.045) -> `indep` 1 of 6 at 1.04 -> author: strengthen C -> validation of the new specs on offset 1 (indep
fails 8 of 9 at 1.10-1.37, reference <= 0.90) -> shipped files from new pre-registered seeds 821-823 / 8121-8126 ->
129 fits (calibration 99 + edges 30). Superseded v1.1 weak-C fits: superseded/cal_v1_1_weakC, val_v1_1_weakC.
Shipped counts: dev 31,563 / 30,944 / 39,116, hidden 32,656 / 28,732 / 40,778 / 40,967 / 31,649 / 34,143; trade-count
sentence corrected to the shipped counts ("between 28,000 and 41,000 trades, at most 1.05 times ...").

Results: TOL_A 0.080, TOL_K 0.145, TOL_RHO 0.060, TOL_F 0.045 (worst ratio of a correct fit 0.77). Controls on the
shipped files: shared 3.5-5.4, firstgen 2.5-6.5, nobursts 6.5-9.6, noinherit 4.1-6.8, nolevel 2.4-3.7, smoothers
7.0-9.3 (all 6/6); indep 4 of 6 at 1.24-1.50 (weaker crux). Edge sets: every correct method passes (ref <= 0.46,
alt_ar <= 0.79, alt_mmpp <= 0.56): open item 1 of section 7 resolved. Docker (images rebuilt --no-cache --pull):
offline oracle exit 0 (291 s), five verifier runs reward 1 with byte-identical diagnostics, 35/35 controls as
expected (alternatives live: reward 1), fault probes / read-only / regeneration / isolation (all paths) PASS.
`make_upload --check 380007` OK. The previous session ended while the Docker runs were in flight; both finished
(logs complete) and were used as is.

Section 7 open items: 1 resolved (edges), 2 resolved by the weight model, 3 resolved (re-spec), 4 improved (indep
4/6 at 1.24-1.50, stated as the weaker crux), 5 (similarity) left to the author's instruction rewrite.

## 9. Final disclosure of instruction.md (v1.1, as shipped; for the author's declaration)

Every line of `tasks/task-380007/instruction.md` was written by Claude Code (Anthropic), at the author's request
(standing choice, memory `claude-drafts-instructions`); the author declares it at upload. Origin per paragraph (line
numbers of the shipped file):
- L1 title, L3 objective, L7 decisions, L13 weight / evocation model, L15 definitions of A_X, kappa, A_N: new text
  written for this task.
- L5 file format, L9 bursts, L11 exogenous rate and activity level: written for this task on the pattern of #392762
  (bursts and common-factor wording), with this task's facts (equal-time order, leg instrument probability >= 0.6,
  stated cosine daily shape with 0 <= a_i <= 0.65, common log-sd at least the instrument log-sd).
- L17 deliverable and output keys, L19 execution contract (datasets, trade-count range, limits, sandbox APIs, reset,
  exit status, read-only paths), L21 permitted packages, L23 bounds with the variant-15 pass/fail sentence, L25
  closing line: the repository's current contract wording (as in #392762), with this task's names and numbers.
Numbers filled from evidence: trade-count range (shipped files), the four bounds (calibration rule,
`solution/evidence/calibration_table.txt`). Change history: sections 5, 7 and 8. No sentence was written by the author.

## 10. Upload zip (2026-11-15)

`python tools/make_upload.py --check all` at the start of the build: 380007 OK (other tasks' refusals / platform-copy
warnings belong to their own sessions, not touched). Built `uploads/task-380007.zip` with
`python tools/make_upload.py 380007` (189 files, 1.78 MB, sha256 7e220a7882a6c3e2b33a697c4bb1f42daeb96eb1cd87aed835c57850d125749f);
registered at once (memory `author-uploads-every-zip`; no earlier platform copy existed):
`--mark-uploaded 380007 --on 2026-11-15` -> uploads/submitted/task-380007.zip, sha256 7e220a7882a6; `--check 380007`
OK. The author declares instruction.md as Claude-written (section 9) at upload. Pushed to origin/main as f0125a6c (task, dev, docs, .gitignore block for regenerable trade files) and 637703e4 (the 380007 register line only).
