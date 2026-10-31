# Task #393492 — trade-burst-reflexivity (PROJECT_LOG)

The platform id #393492 held an earlier task (swarm-catalogue-unrecorded-triggering, ETAS; removed as done in
commit e79b36a, 2026-10-30; before that patient-initiated-visit-multistate-progression, deleted 2026-10-25). Nothing
of the earlier designs (design, generator, estimator, instruction) is reused; the id is reused for a new task as the
author's brief names it.

## 1. Brief (2026-10-30)

Author's brief: study #393534 (vocal-response-cascades) and build a new task of strongly similar mathematical
structure with a meaningful new challenge (closely related variant or cross-domain adaptation). No model trials,
no benchmark credits. instruction.md: the brief asks for a complete task; Claude drafted it (as for #393534) and lists
every sentence below for disclosure; CLAUDE.md says the author writes it, so the author must review, rewrite or
disclose it before upload.

Session start: `make_upload.py --check all` run. Other tasks' open refusals (PLATFORM COPY AT RISK: 381774, 392739,
393448, 393474, 393540, 394683; 16 tasks UPLOAD STATUS UNKNOWN; several ZIP STALE) were reported, not touched.

## 2. Idea (Phase 1)

Kept from #393534: a three-type linear Hawkes process with a truncated power-law kernel (2 <= c <= 20 s,
0.4 <= gamma <= 0.9, support 600 s), scored on the branching matrix, its spectral radius and the realised endogenous
share, with a hidden persistent exogenous level of unstated form (the #381730 crux) and unlabelled fast clusters.

Candidates killed:
1. **Duty-cycled recording** (listening windows of 180-300 s every 480-600 s, shorter than the kernel support; calls in
   the gaps unrecorded but evoking recorded calls). Prototype `dev/task-393492/proto/` (sim.py, fit.py, naive mode:
   observed history, compensator over windows): matrix error only 0.015 / 0.015 / 0.032 and spectral radius
   -0.016..-0.022 on three files, so the matrix is nearly unbiased; only the label-based fraction was biased
   (-0.08..-0.11), and that is recoverable from the matrix and the observed rates (f_i = (A lambda)_i / lambda_i) and
   visible to a simulation self-check of the stated windows. Dead.
2. **Unlogged masking episodes** (rain masks all detection): argued, not built: the signature (simultaneous silence of
   independent types) is easy to threshold; a threshold rule's bias is about the boundary waiting time (a few per
   cent of A). Dead.
3. Song-bout renewal chains, latent-centre stimulus clusters (Neyman-Scott), classifier confusion: argued weak or
   unidentifiable (a Poisson self-bump approximates bouts; latent centres with spread delays leave A weakly
   identified; a linear correction undoes known confusion).

Chosen: **execution bursts with cause inheritance** (market microstructure). A trading decision is executed as a
burst of trades within 2 s (child orders, cross-instrument legs); bursts follow EVERY decision, exogenous or evoked,
and every trade of a decision inherits the decision's cause (an evoked decision's later trades are endogenous,
evoked by the decision's parent). Scored: the trade-level branching matrix A = (I + M) B (B decision-level, M burst
composition), its spectral radius (the reflexivity index of Filimonov and Sornette 2012) and the endogenous fraction.
This is the documented estimation artefact of Filimonov and Sornette (2015): order splitting inflates Hawkes
branching ratios. The new structural point against #393534: there, fast clusters followed only exogenous events and
were exogenous; here the same fast pattern after an evoked trade is endogenous and belongs to the parent, so
#393534's own reference is a wrong model, and the identification feature "fast excess after evoked events = fast
evocations" is gone (only followers are burst-free).

## 3. Kill-fast prototype (`dev/task-393492/proto2/`, 2026-10-30)

`sim_b.py` (3 types, bursts after every primary, cause inheritance), `sem_b.py` (#393534's reference with modes).
Three files, 300 sweeps, worst |dA| / drho / worst |df|:

| method | b1 | b2 | b3 |
|---|---|---|---|
| any (bursts after any primary, inheritance; reference) | 0.015 / +0.002 / 0.017 | 0.023 / +0.009 / 0.008 | 0.015 / +0.003 / 0.009 |
| exo (#393534 reference) | 0.103 / -0.182 / 0.197 | 0.111 / -0.138 / 0.153 | 0.141 / -0.244 / 0.254 |
| none (plain Hawkes + level) | 0.220 / +0.176 / 0.190 | 0.114 / +0.086 / 0.090 | 0.275 / +0.134 / 0.392 |
| mf (Poisson burst count, inheritance) | 0.059 / +0.040 / 0.046 | 0.080 / +0.048 / 0.061 | 0.024 / +0.016 / 0.023 |

Information wall passed; the mean-field (Poisson count) variant is the weakest shortcut and nearly passed on b3,
whose burst law (uniform 1..3) is close to Poisson. Decision: GO, with strongly non-Poisson burst laws on every
hidden specification (zero-inflated with mean burst size 2.5-3.5, geometric tails, uniform up to 5-6).

## 4. Build (2026-10-30)

- `tests/generate_data.py`: 9 specifications (dev seeds 41-43, hidden 4101-4106), level forms jump / logou /
  semimarkov (as #393534), burst laws poisson (1 + Poisson(1.5-2)), geom (mean 2.8-3.2), fixed (uniform 1..5, 1..6),
  burst probability 0.20-0.35, delay shapes exp / unif / beta. Truth: A = (I + M) B exactly, realised endogenous
  fraction from the cause labels.
- `solution/estimate.py`: #393534's stochastic EM with followers allowed after any primary trade (Janossy count
  law p_n, n <= 15, shared by exogenous and evoked decisions), followers never leading, the trade-level branching
  matrix counted with cause inheritance, Rao-Blackwellised endogenous probability.
- Controls (`dev/task-393492/evidence/science_controls.py`, `control_sem.py`): plain, v393534, meanfield, noinherit,
  aggregate2 (Filimonov-Sornette aggregation within 2 s, A = (I + M) B from the decisions), nolevel, hourblocks,
  GPT smoother at two widths.
- Correct alternatives ported from #393534: mmpp_comparator (12-state MMPP level), ar_level_variant, exact_variant.
- Spec validation BEFORE shipping (one fresh realisation, seed + 1000, of every specification; `evidence/val.jsonl`):
  reference worst 0.026 / 0.022 / 0.014 on the hidden specs; meanfield 0.07-0.19 except hidden_3 (0.030 / 0.025 /
  0.040: uniform 1..5 bursts with p = 0.30 are too close to Poisson). hidden_3's burst law was changed for all
  realisations to p = 0.20, uniform 1..8 (same p E[n] = 0.9, same A); re-validated (`evidence/val2.jsonl`): reference
  0.027 / 0.012 / 0.006, meanfield 0.21 / 0.06 / 0.22. Then the shipped files were generated from the pre-registered
  seeds (offset 0) and kept. dev_2's first realisation gave the reference 0.037 / 0.035 (diagonal low); dev files are
  not in the calibration rule, and hidden_2 (similar law) gave 0.011 / 0.003, so it was read as sampling noise.
- Queues (2026-10-30 evening): `jobs_main.txt` (reference, 9 science controls, 3 alternatives on the shipped files),
  `jobs_b.txt` (reference k = 2, 3; alternatives k = 1; four class-edge files). Queue b was restarted once with two
  workers (author asked for maximum parallelism); its finished results were kept, the interrupted job re-run.

## 6. instruction.md: drafted by Claude — disclose every sentence (author to review / rewrite)

The whole of `tasks/task-393492/instruction.md` was written by Claude Code, following #393534's accepted structure
(the paragraphs on execution limits, sandbox, packages, pass/fail sentence and the closing line are #393534's wording
with this task's names and numbers). Sentences, in order:
1. Title "Trading Reflexivity with Execution Bursts and an Activity Level".
2. Development data paragraph: dataset paths; trades of three instruments on one exchange trading around the clock,
   30 consecutive days; no ground truth.
3. File paragraph: `trades.csv` (time, instrument; seconds since 00:00, sorted, ms resolution; labels 0-2),
   `record.csv` (start, end); every trade between start and end recorded; no trade before start influences.
4. Decisions paragraph: every trade belongs to one decision; first trade = primary trade; a decision is exogenous or
   evoked by one earlier trade (its parent); exogenous primary trades with intensity L_i(t) s_i(t); shape same every
   day, may differ by instrument and dataset, max/min within any hour <= 1.8 (generated <= 1.703); level form
   unspecified, may differ between datasets, exogenous, instruments independent, stationary; SD <= 0.9 x mean
   (generated <= 0.795); corr bound 1 - u/1200 (generated slope <= 0.80 of the bound, facts.txt).
5. Burst paragraph: any decision may be a burst; later trades on any instrument 0.01-2 s after the primary trade on
   true times, ms rounding clause; law unspecified, may differ between datasets, may depend on the primary trade's
   instrument but not on time, level or the decision's cause; decisions independent; later trades do not start
   bursts; the record does not mark decisions, primary trades or causes.
6. Evocation paragraph: every trade can evoke decisions; linear Hawkes on primary trades with B[i][j] g_j; truncated
   power law on [0, 600] s, 2 <= c_j <= 20, 0.4 <= gamma_j <= 0.9; cause inheritance (all trades of an evoked
   decision endogenous with the decision's parent; exogenous decisions' trades exogenous); definition of A (trade
   level, counting every trade of each evoked decision; rows/columns).
7. Deliverable paragraph (#393534 wording, keys branching_matrix / endogenous_fraction).
8. Additional datasets: same format, instruments, burst window, 30-day record; 28,000 to 43,000 trades (generated
   28,093-42,965), at most 1.11 x the largest development dataset (42,965 / 38,802 = 1.107); limits, sandbox, reset,
   exit status, read-only directories (#393534 wording).
9. Packages (#393534 wording).
10. Accuracy paragraph with the tolerances and the variant-13 sentence; closing line.

## 7. Calibration, controls, final validation (2026-10-30)

- 60 fits (reference 24: shipped hidden 1-6 + k = 1, 2, 3; mmpp_comparator, ar_level_variant, exact_variant 12 each:
  shipped + k = 1). Worst: reference 0.038 / 0.023 / 0.020; all three tolerances are set by ar_level (0.0389 hidden_6,
  0.0292 and 0.0378 hidden_4): TOL_A = 0.050, TOL_RHO = 0.040, TOL_F = 0.050 (1.25 x worst, 0.005 grid). The rule
  and the four correct methods were fixed before the results; ar_level was kept although it widened the tolerances.
  Class edge (edge_specs.py, 4 fits): 0.033 / 0.024 / 0.012.
- Margins (worst check / tolerance per hidden file, control_margins.txt): plain 2.6-8.5, v393534 1.3-5.7,
  meanfield 1.6-4.4, noinherit 1.06-5.1, aggregate2 6.3-15.6, hourblocks 1.4-3.5, smoothers 2.8-8.7 (all 6/6 files);
  nolevel fails 4 of 6 (passes hidden_1 0.88, hidden_6 0.74). OPEN RISK: the level crux (as in #393534) and
  noinherit on hidden_4/5 (1.15 / 1.06) are narrow; the burst structure itself (plain, v393534, meanfield, aggregate2)
  fails by at least 1.3x on every file.
- Verifier image, first pass: all 31 controls as expected; offline oracle (agent image, --network none) exit 0,
  361 s, artifact sha256 = solution/estimate.py; fault probes leave reward 0; isolation ALL PASS. Regeneration found
  ground_truth.json differing in one spectral radius in the 16th digit (Windows vs Linux LAPACK); the data files were
  identical. Fix: the generator rounds the spectral radius to 12 decimals (as the matrix); ground_truth.json
  regenerated (data files unchanged, so every stored estimate keeps its SHA-256 key); the determinism runs (stream A2,
  on the same offline oracle artifact: the agent image does not contain tests/) and stream B were re-run on the final
  verifier image. Calibration records keep the unrounded truth (difference below 1e-12).
- Stray tests/__pycache__ (a local Python 3.12 import of generate_data.py) deleted before the final image build.

## 8. Pre-upload audit against REVIEW_CHECKS.md (2026-10-30) and fixes

A read-only reviewer pass (subagent) went through docs/REVIEW_CHECKS.md and CLAUDE.md. Findings fixed:
1. test_state.py docstring still carried #393534's tolerance arithmetic; replaced by this task's (0.0389 / 0.0292 /
   0.0378 -> 0.050 / 0.040 / 0.050); a comment quoted the instruction wrongly ("must run without network access").
2. Identifiability (D1.4): the burst-size law had no tail restriction although A = (I + M) B depends on E[n] (a rare
   huge burst would move A invisibly). Stated now: burst-size variance at most 10 (generated at most 7.04).
3. The log-OU level is piecewise constant on a fixed 10-s grid, so "corr >= 1 - u/1200 for any u >= 0" and "the
   statistical behaviour does not change" were false at lags below 10 s. Stated now: the distribution of L_i(t)
   is the same at every t, and the correlation bound holds for u >= 30 s (log-OU sets satisfy it from u = 25 s:
   corr >= 1 - s (u + 10) with 1200 s <= 0.714; jump / semi-Markov for every u). Generator docstring corrected.
   The same two defects exist in #393534 (identical generator); reported to the author, #393534 not edited.
4. C2.0b: every record.csv is (0, 2592000); stated now as a fact (also true of #393534; reported).
5. Padding in the definition of A ("counts trades:") removed.
6. control_sem.py docstring rewritten (it still described #393534's model); dead estimate() with old keys removed.
7. README numbers corrected (1.71 not 1.70; log-OU slope 0.714; reference times 114-160 s on the shipped files;
   "mostly 2 to 9" trades per burst); the alternatives' run times (216-603 s with four fits at once) stated.
After these tests/ edits the verifier image was rebuilt and the determinism runs (A2) and stream B re-run.

Instruction edits after the first draft (Claude-written, for disclosure): record.csv start 0 / end 2592000 clause;
"the distribution of L_i(t) is the same at every time t" (was "the statistical behaviour of each level does not
change over the record"); "u >= 30 seconds" (was u >= 0); "The number of further trades in a burst has a variance
of at most 10."; "In the branching matrix A, A[i][j] is ..." (was "The branching matrix A counts trades: ...");
tolerances 0.050 / 0.040 / 0.050 and trade counts 28,000-43,000 / 1.11 filled in.

## 9. Final validation (final version) and delivery (2026-10-30)

- Final verifier image (after the section 8 edits): all 31 controls as expected (`control_results.json`); five
  verifier runs on the offline oracle artifact: reward 1 each, 27/27, 364-645 s per run, byte-identical
  diagnostics.json (sha256 1c21170097f250c9...); in-image errors at most 0.038 / 0.023 / 0.019; fault probes (collection
  error, 20-s backstop, SIGTERM, SIGKILL) leave reward.txt = 0; isolation ALL PASS; regeneration byte-identical
  including ground_truth.json. Offline oracle (agent image, --network none): exit 0, 361 s (first pass; the agent
  image does not contain tests/).
- `make_upload.py --check 393492`: OK. Zip `uploads/task-393492.zip` (51 files, 1.46 MB), `--mark-not-uploaded`.
- Not run (author's decision): blind / model trials. Not run (time): local Harbor runs, profile scans.
- Regenerable data (dev/task-393492/val, shipped, edge, proto*/data) are not committed: `tests/generate_data.py
  --only NAME --seed-offset K` and `solution/evidence/edge_specs.py` rebuild them.

## 10. Author actions

1. Review instruction.md (drafted by Claude; every sentence in section 6, edits in section 8) and disclose it, or
   rewrite it (CLAUDE.md: the author writes instruction.md).
2. Upload `uploads/task-393492.zip`, then immediately `python tools/make_upload.py --mark-uploaded 393492`.
3. Open risks: the level crux is weak (`nolevel` passes hidden_1 and hidden_6, fails the other four);
   `noinherit` fails hidden_4 / hidden_5 by only 1.15x / 1.06x (fails the other four by 2.4-5.1x). If pass5 is solved,
   strengthen the level first (shorter correlation times, larger spread on more files).
4. #393534 (uploaded) shares two defects found here (log-OU level on a 10-s grid against "corr >= 1 - u/1200 for any
   u >= 0" and "statistical behaviour does not change"; record start/end fixed but unstated); decide on a rework.

## 11. Task Data Validation auto review (2026-10-30, score 4.7, FAIL) and fix

Failed: tests - Correctness, Coverage, and Determinism (input domain); every other dimension passed (Writing quality,
Author-chosen items, Output contract, Execution contract, Scientific validity, Security, Similarity, Genuine solution,
Reference-Object Anti-Cheat, Environment, Evaluation framing).

Finding: the instruction permitted the burst law to depend on the primary trade's instrument and left the three
levels' laws free across instruments, but every specification shares one burst-count law and one delay law
(generate_data.py add_burst: p, burst_size, burst_delays shared; only the instrument row mix[i] depends on the
primary instrument) and one level law for the three instruments (level_path(rng, spec["level"]) for every i), and the
oracle fits exactly these shared laws (shared p_n and delay histogram h, free q per primary instrument, shared level
sigma and p). A solver assuming the sharing scores 1 without handling permitted inputs.

Root cause: the stated class was wider than the generated class along the instrument axis. Fix (CLAUDE.md
"either varied in the hidden data or stated as a fact"): the shared structure is stated as a fact, exactly as
generated; no data, test, solution or image changed, so every verifier result in sections 7-9 still holds:
- levels: "within a dataset, the levels of the three instruments are mutually independent processes with the same
  law";
- bursts: "the number of further trades (zero if the decision is not a burst) has one law for every primary
  instrument; given that number, the instruments and delays of the further trades are mutually independent, each
  instrument drawn from a distribution that may depend on the instrument of the primary trade and each delay from
  one distribution on the window" (also closes the next gap of the same kind: the oracle's product q * h assumes
  instruments independent of delays, as generated).
Alternative rejected for time: per-instrument burst / level laws in the data with a per-instrument reference
(regeneration and full recalibration, about 4-5 h).
Remaining variability claims checked against the hidden specifications: time-of-day shape differs by instrument
(hidden 1, 2, 3, 5) and dataset; level form by dataset (jump / logou / semimarkov); burst law by dataset (poisson /
geom / fixed, exp / unif / beta); later-trade instruments by primary instrument (mix rows); c_j, gamma_j by
instrument. Same defect in #393534 (uploaded; co-evoked law "may depend on the species", generated shared; levels
shared): reported to the author, not edited. No other task's instruction has such a per-type claim.
Instruction edits (Claude-written, for disclosure): the two sentences above replace "the levels of the three
instruments are mutually independent" and "within a dataset this law may depend on the instrument of the primary
trade but not on its time, on the activity level, or on whether the decision is exogenous or evoked, and different
decisions are mutually independent" (the last clause is kept as "None of these laws depends on the time of the
primary trade, on the activity level, or on whether the decision is exogenous or evoked, and different decisions are
mutually independent."). README Identifiability sentence updated to match.

## 12. Platform result (2026-10-31)

Uploaded v1.1.0 (zip sha256 68133d5faa1a, recorded with `--mark-uploaded 393492`). Author report: every platform
check passed and neither model (`openai/gpt-6-sol`, `anthropic/claude-opus-5-5`) solved the task in pass5. No
further change planned. The instruction disclosures (sections 6, 8, 11) still apply.
