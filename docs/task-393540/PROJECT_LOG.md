# Project log — TB-Science task #393540 (`batch-pipeline-sampled-error-cascades`)

Built with Claude Code on 2026-10-20 at the author's request: "a new mathematics task (applied mathematics,
formal mathematics, operations research or statistics), exceptionally challenging and research-level,
original, rigorous and objectively verifiable; follow every project and AR requirement (qualityChecks,
pass5RewardValidation); **no blind trials or other model trials** (credit limit, time); essential static
review instead; do not claim checks that were not run; maximum speed and parallelism".

Metadata: `mathematical-sciences` / `statistics` / `point processes: self-exciting process inference from
independently thinned event logs with latent unlogged events`; schema 1.4 new structure
(`turing/batch-pipeline-sampled-error-cascades`).

## 1. Design choice

The difficulty core with the best pass5 record in this repo is kept unchanged from #393448: #381730's
hidden persistent activity level, shared by the three types (form not stated; both pass5 models failed
#381730 and #390027; #392739 D3 hardening after GPT-6's pooled smoother: log-sd 1.1, mean dwell 4.7-8.5
min), the heavy-tailed truncated power-law kernel shared by every pair of types, outages. The lockout of
#393448, the clock offsets of #393445 and the polling / lost codes of #393406 / #393413 are NOT reused.

**New layer: sampled logging (independent thinning) with latent parents.** Observability pipelines cut
ingestion volume by keeping each event with a fixed per-source probability (head sampling). Each error of
type i that occurs inside a batch window and outside every outage is logged with probability p_i
(`sampling.csv`, stated; hidden 0.35-0.70), independently given the error stream; errors that are not
logged (sampled out or in an outage) still trigger later errors. Hidden data: 1.21-1.32 unlogged errors
per logged error, 22-27 % of the logged errors have an unlogged parent.
- Fitting the logged errors alone measures the effective process A_eff = P A (I - (I - P) A)^-1 to first
  order: entries shrink with the logging probability of the child type, chains through unlogged
  intermediates are credited directly, and the children of unlogged errors look like background (dev_1:
  diagonal fitted 0.19 vs 0.34).
- Dividing row i by p_i (the obvious first-order correction) ignores the chains and over-corrects strong
  self-excitation.
- The reference treats every unlogged error as a latent event: each window is cut into blocks of at most
  20 s lying entirely inside or outside an outage, and each block's unlogged content (all three types) is
  re-drawn by an independence MH move whose proposal is Ogata thinning of (1 - p_i^block) lambda_i(t)
  given everything else and an FFBS level path. Acceptance ratio = product of the logged errors'
  intensity ratios inside the block, the intensity ratios of every later error (logged or imputed), and
  the compensator term sum_i A[i, j] (G(close - u) - (1 - p_i^block) G(b - u)) per point u (derived in
  the docstring of `gibbs_blocks`). Outages are p = 0 blocks, so the outage errors are imputed too
  (#393448 left them as an approximation).
- Start: 15 EM iterations on the logged errors (outages masked), then the first-order chain inversion
  A = (P + A_eff (I - P))^-1 A_eff, 4 imputation sweeps at the start values, 60 burn-in (2 EM updates per
  sweep) and 40 averaged stochastic-EM iterations.

First run (dev_1, 2026-10-20): maxA 0.036, rho -0.003, maxf 0.027, 94 s on this laptop; imputed unlogged
counts at the end 12,053 vs true 12,526 (10,985 sampled out + 1,541 in outages).

## 2. Files

- `tasks/task-393540/tests/generate_data.py`: generator (seeds 5401-5403 dev, 5411-5416 hidden; #393448's
  parameter structure, lockout replaced by thinning, background rates raised about 1.3x to keep 8.1-11.5k
  logged errors per hidden set).
- `tests/test_state.py`: #393448's verifier (passes `make_upload.py --check`), file names `errors.csv`,
  `nights.csv`, `outages.csv`, `sampling.csv`; tempdir prefixes `bperr_` / `bperrdata_`; env
  `BPERR_DATA_ROOT`.
- `solution/estimate.py`: reference (`lost=` "impute" | "ignore" | "rescale" for controls).
- `solution/evidence/mmpp_comparator.py`: finite-state MMPP comparator (#393448's, same block move).
- `dev/task-393540/evidence/`: calibrate.py, controls.py, run_controls.py, smoother_core.py (GPT-6's program
  from #392739, file names changed), isolation_check.py, facts.py, oracle_answers.py, harbor.sh,
  controls.sh, merge_controls.py, summarize_calibration.py, ship_evidence.py.

## 3. instruction.md provenance (DISCLOSE in the AI-assistance statement)

Derived from the author's #393448 instruction by substitution of domain terms (alarms -> errors, batch
plant's control system -> data platform's nightly batch pipeline, production shifts -> nights / batch
windows, process-disturbance level -> platform-load level, alarm-historian outages -> log-collector
outages, time-of-day -> time-of-night, file and column names `errors.csv`, `nights.csv` with `night`,
type labels). Sentences written or changed by Claude (minimal, factual; the author may reword them):
1. removed: the `lockouts.csv` sentence, its recording rule and "Alarms that are not recorded do not start
   or extend a lockout ...";
2. new: the `sampling.csv` sentence with the logging rule ("an error of type $ i $ that occurs inside a
   batch window and outside every outage is logged with probability $ p_i $, and an error that occurs
   during an outage is never logged") and "Given the error times and types, the logging decisions are
   independent of each other.";
3. changed: "Errors that are not logged still trigger later errors of every type." (was the outage/lockout
   sentence);
4. changed: the endogenous-fraction clause ("share of that type's logged errors ... whether that triggering
   error was logged or not");
5. changed numbers / hidden-set sentence: "logging rule", "Their logging probabilities are between 0.35 and
   0.70", "between 8,100 and 11,500 logged errors, at most 1.04 times as many as the largest development
   dataset"; the tolerance values (from this task's calibration).

## 4. Measured facts (`dev/.../logs/facts.txt`)

- Logged errors: hidden 8,126-11,463; dev 9,309-11,064; 11,463 / 11,064 = 1.036 (stated 1.04).
- Logging probabilities: hidden 0.35-0.70, dev 0.40-0.65.
- Shape: largest one-hour max/min 2.003 (stated 2.1). Level SD/mean 1.534 (bound 1.6), one-minute
  correlation >= 0.807 (bound 0.8). Kernel c 4-12 s, gamma 0.45-0.7. Spectral radius 0.42-0.53.
- Regeneration in the verifier image: byte-identical; sha256(ground_truth.json) = `491b77b3f39d…0048af26b4`.
- Exit-path isolation check in the verifier image: ALL PASS (ok, crash, no output, invalid JSON, timeout).

## 5. Results (2026-10-20)

- Calibration (3 replicates x 6 hidden sets): reference 18/18, 3/3 joint (0.091 / 0.062 / 0.081); MMPP 18/18,
  3/3 joint (0.098 / 0.085 / 0.107). Tolerances by rule: A 1.25 x 0.0980 -> 0.13, rho 1.25 x 0.0848 -> 0.11,
  f 1.25 x 0.1074 -> 0.14. Shortcuts 0/3 joint each: ignore 0/18 sets, rescale 0/18, session level 0/18,
  rescale + session 0/18, GPT-6 smoother 1 min 5/18 sets, 1.5 min 2/18 sets (biases partly cancel on hidden_1,
  _4, _6; always fail hidden_2, _3, _5).
- Reference on the shipped hidden sets: worst 0.078 / 0.055 / 0.066.
- Controls (final verifier): all 26 as expected; the first control pass ran with provisional tolerances and was
  discarded (`logs/controls_*_prelim_tolerances.log`).
- Harbor (final code): oracle 1.0, 0 exceptions, 15 min 7 s; nop 0.0. Isolation ALL PASS; regeneration
  byte-identical; determinism byte-identical.
- Zip: `uploads/task-393540.zip` (56 files), built by `tools/make_upload.py` (all checks pass).
- Not run (author's decision): blind / model trials. Open risk: pass5 unproven. Not run (time): the per-file
  profile-likelihood scan of the scored quantities (D3b); evidence for accuracy is the calibration of two
  independent full-likelihood estimators instead. The author decided (2026-10-20) not to disclose the shared
  base design with #393448 in the README.

## 6. Task Data Validation AR (2026-10-20): FAIL 4.6 -> fix IN PROGRESS (handoff)

Only "tests - Correctness, Coverage, and Determinism" failed (everything else passed, incl. writing quality,
execution contract, scientific validity, similarity, genuine solution, anti-cheat). Finding (Check 2, input
domain): "the instruction leaves the shared load level's form unspecified, but all six graded specifications
use the same lognormal jump-process form (generate_data.py level_paths) and the oracle models precisely that
form (LevelHMM); hard-coding that unstated form is sufficient". The same latent defect exists in EVERY sibling
task with a hidden level of "unspecified form" (#381730, #390027, #392739, #392762, #392869, #393406, #393413,
#393445, #393448): audit them before any re-upload (CLAUDE.md rule).

**Fix (code DONE, evidence NOT yet redone):**
1. `tests/generate_data.py`: `lev_form` per dataset, three members of the stated class (all satisfy SD/mean
   <= 1.6 and one-minute correlation >= 0.8 with margin, see `level_facts()`): "jump" (lognormal regimes, as
   before), "ou" (continuous log-OU diffusion, no jumps, 5-s evaluation), "semi" (semi-Markov on 3-4 discrete
   values, gamma dwell). Assignment: dev_1 jump, dev_2 ou, dev_3 semi; hidden_1 ou, hidden_2 jump, hidden_3 jump,
   hidden_4 semi, hidden_5 semi, hidden_6 ou. Data regenerated (logged 8,126-11,039 hidden, dev max 10,662,
   ratio 1.035: the instruction's "8,100 and 11,500" and "1.04" still hold). ground_truth now records
   `level_form`, `level_params`, `level_sd_over_mean_and_1min_corr`.
2. `solution/estimate.py`: `LevelHMM` generalised: 61-point log grid, per 30-s step either a jump (prob p) to a
   FREE learned distribution w (smoothed), or a local discretised AR(1) move (a, sl); p, a, sl, w by EM from
   expected transitions (`level_posterior` now returns xi). Contains pure regimes, discrete levels and log-
   Gaussian diffusion. `fixed_p` (session-level control) = no local moves. First check on the new hidden sets:
   v2 hidden_1 (ou) 0.037/+0.029/0.044, hidden_2 (jump) 0.035/+0.060/0.053; old v1 reference on the same new
   data: hidden_1 0.063/+0.071/0.084, hidden_2 0.048, hidden_3 0.033, hidden_4 (semi) 0.055/+0.054/0.082.
   Runtime v2 ~160-180 s per set with 4 processes on 4 cores (v1 ~95 s).
3. `instruction.md`: level sentence now "its form is unspecified and may differ between datasets" (DISCLOSE,
   item 6 of section 3).
4. All v1 evidence moved to `dev/task-393540/evidence/logs/v1_single_level_form/` (calibration, controls,
   oracle answers). `uploads/task-393540.zip` is STALE (v1, failed AR): never upload it.

**Still to do (in order):**
a. Calibration: `python dev/task-393540/evidence/calibrate.py tasks/task-393540 dev/task-393540/evidence/calibration_runs.jsonl 0 3 2`
   (resumes from finished rows), then `python dev/task-393540/evidence/summarize_calibration.py > dev/task-393540/evidence/calibration_table.md`.
   Check every shortcut is 0/3 joint; check the MMPP comparator copes with the OU sets (if it does badly,
   the tolerances inflate: then consider giving the comparator the same local moves or a different
   independent class).
b. New tolerances -> `tests/test_state.py` TOL_* + docstring rule lines, `instruction.md` tolerance sentence,
   README (Verification bullets, Calibration paragraph + table + shortcut bullets; currently v1 numbers 0.13/0.11/0.14).
c. `python dev/task-393540/evidence/oracle_answers.py tasks/task-393540` (oracle_answers.json, fixed_answer.json;
   prints the reference's errors on the shipped hidden sets -> README "at most ..." line and runs.md).
d. Update `facts.py` to print `G.level_facts(spec)` per dataset (level-form facts) -> logs/facts.txt; README
   Identifiability bullet for the level (forms differ; bounds hold for every form: SD/mean 0.885-1.534, one-
   minute corr 0.807-0.885) and Difficulty item 2 (the level is "a regime process" -> now three forms).
e. `docker build -t bperr-verifier:local tasks/task-393540/tests`; regeneration check in the image (new sha256 of
   ground_truth.json -> README + runs.md); isolation_check.py (ALL PASS expected).
f. Controls: `bash dev/task-393540/evidence/controls.sh` from WSL (paths in controls.sh, harbor.sh, run_controls.py
   are absolute for the office PC: adjust on another machine). Then `dev/task-393540/evidence/finalize.py` fills
   the README controls table (edit its hard-coded Harbor time first; the README placeholder it expects is
   `CONTROLS_AND_RUNS`, so restore that placeholder over the old Controls/Runs/Harbor paragraphs).
g. Harbor oracle + nop (`harbor.sh`), `python tools/make_upload.py 393540`, update this log, commit.

Update (office PC, after the push): step e is done for the regenerated data. Verifier image rebuilt; regeneration
in the image byte-identical, new sha256(ground_truth.json) = 6ebf807d4bc7b3d4248df6f083bbfe5631837e15e43c88a2e02c3443343c6160
(put it in README + runs.md); exit-path isolation check ALL PASS (logs/isolation_check.log). Re-run e only if
the generator changes again.
