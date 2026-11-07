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
6. changed (fix of the Task Data Validation AR, section 6): the level sentence now says "its form is
   unspecified and may differ between datasets"; the tolerance values again after the recalibration.
7. changed (fix of the Evaluation-framing AR, 2026-10-21): nine sentences reframed from evaluation mechanics to
   requirements on the program, mostly in the reviewer's suggested words; exact before/after list in section 8.
8. changed (fix of the Output-contract AR, 2026-10-21): binary-outcome clause added to the last sentence (section 9).
9. changed (third AR, 2026-10-21): that last sentence replaced by the framing judge's own rewrite (section 10).
10. changed (fourth AR, 2026-10-21): the socket/io_uring sentence names the exact APIs in backticks (section 11).
11. changed (L2 review 485068, 2026-10-22): binary sentence, variant 8, then 9 (section 12).
12. new (L2 review, 2026-11-07, section 13): "The six runs are made one after another, and no limit applies to their
    combined time beyond the 600 seconds of each run."
13. changed (2026-11-07): last sentence to variant 13, "The task is solved only if the deliverable meets every listed
    bound on each of the six additional datasets; meeting only some bounds does not satisfy the task."
14. changed (2026-11-07): "between 8,100 and 11,500 logged errors" to "between 8,100 and 11,050 logged errors", so
    that it agrees with "at most 1.04 times as many as the largest development dataset" (1.04 x 10,662 = 11,088).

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

**Still to do (in order):** (all done on 2026-10-20/21, see section 7)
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

## 7. Fix completed (laptop, 2026-10-20/21): steps a–g

Machine: home laptop (2 cores / 4 threads, Docker VM 3 GB). Dev scripts' office-PC paths (`TB-tasks`) changed to
`Turing-tasks` (controls.sh, harbor.sh, stop_controls.sh). OneDrive was stopped for the runs (it was the top CPU
consumer); the author then had its autostart disabled permanently (backup of the settings:
`C:\Users\abdul\onedrive_autostart_backup.txt`).

- **a. Calibration** (3 replicates x 6 hidden sets x 8 estimators, 144 fits, `calibration_runs.jsonl`). The first
  MMPP comparator (one switching probability + learned jump distribution, no gradual moves) was poor on the log-OU
  sets (hidden_1, hidden_6: rho up to 0.132, f up to 0.146 vs the reference's 0.071 / 0.095); through the 1.25x
  rule it would have set 0.12 / 0.17 / 0.19. As instructed, the COMPARATOR was fixed instead of the tolerances:
  `mmpp_comparator.py` now learns a free 14 x 14 transition matrix (Baum-Welch, Dirichlet prior 0.5 per row), which
  represents gradual drift between neighbouring states as well as jumps. Re-run (18 fits): worst 0.076 / 0.069 /
  0.081, 18/18, 3/3 joint. Old rows: `logs/calibration_mmpp_switching_only.jsonl` (not shipped).
  Reference 0.093 / 0.071 / 0.095, 18/18, 3/3 joint. Shortcuts, all 0/3 joint: ignore 0/18 sets, rescale 0/18, one
  level per night 0/18, rescale + one level 0/18, smoother 1 min 0/18, smoother 1.5 min 3/18 (hidden_5 only, the
  semi-Markov set with the smallest level spread, SD/mean 0.885).
- **b. Tolerances** (rule unchanged: smallest multiple of 0.01 >= 1.25 x worst correct-estimator error):
  A 1.25 x 0.0931 = 0.1163 -> 0.12; rho 1.25 x 0.0714 = 0.0892 -> 0.09; f 1.25 x 0.0947 = 0.1184 -> 0.12 (all three
  from the reference). Both correct estimators <= 0.79 of every gate. Set in `test_state.py` (constants + docstring),
  `instruction.md` (tolerance sentence: numbers only, DISCLOSE as section 3 item 6) and README.
- **c. Oracle answers**: reference on the shipped hidden sets worst 0.038 / 0.060 / 0.053 (runs.md has every set).
- **d. Facts**: `facts.py` prints `level_facts` per dataset; SD/mean 0.885-1.534, one-minute corr 0.807-0.885;
  unlogged per logged 1.21-1.39; 22-27 % with an unlogged parent; logged 8,126-11,039, ratio 1.035.
- **e. Image** rebuilt on this machine; regeneration byte-identical (24 hidden files + ground_truth.json + dev files;
  sha256 6ebf807d...6160, `logs/regen_check.log`, new script `image_checks.sh`); isolation ALL PASS.
- **f. Controls** (`controls.sh`, now 4 streams). First pass: 23 of 26 as expected; reference, MMPP and
  session_level failed by the 600-s limit because another session's verifier (#382876, `incubation-verifier`) ran
  at the same time (cheap controls took 10x longer); Harbor oracle in the same window also timed out (reward 0,
  `logs/harbor_overloaded_invalid.log`: "timed out after 600 s", contract test 3,321 s). Those runs are invalid, not
  task results. Re-run on the quiet machine: `rerun_controls.sh` -> control_results_e/f/g.json (merged last).
  Re-run results: reference reward 1 (0/27 failed, 1,599 s for six sets = 266 s per set while Harbor ran
  alongside), MMPP comparator reward 1 (0/27), session_level reward 0 (17 accuracy failures). Merged: **all 26
  controls as expected, no reward.json left**; every crux control fails through accuracy checks, none through
  the contract/timeout test (ignore 18, rescale 17, one level per night 17, rescale + one level 18, smoother 1 min
  11, 1.5 min 13 failed checks).
- **Determinism**: two reference runs on dev_1 byte-identical (sha256 1148c282...b594, `logs/determinism.log`).
- **Isolation + regeneration re-run on the final image** (tests/ with the new tolerances): ALL PASS; byte-identical.
- **g. Harbor** (final code and tolerances, `logs/harbor_final.log`): oracle reward 1.0, 0 exceptions, 28 min 22 s;
  nop 0.0. `finalize.py` filled the README controls/runs/Harbor text; `ship_evidence.py` shipped the evidence.
- **Zip**: `uploads/task-393540.zip` (56 files, 0.54 MB, 2026-10-21 06:40), built by `tools/make_upload.py 393540`:
  all checks pass. Contents verified: TOL 0.12 / 0.09 / 0.12 in tests and instruction, "may differ between
  datasets", free-transition MMPP, 6 level forms recorded in ground_truth.json, new sha256 in the README.
- Not run (author's decision): blind / model trials (standing rule since 2026-10-20, CLAUDE.md). pass5 robustness
  is unproven by trials; the evidence is the controls above. Not run (time): the per-file profile-likelihood scan
  (D3b), as in v1.
- **Before re-upload, disclose** in the AI-assistance statement: section 3 items 1-6 (item 6: the level-form
  sentence and the new tolerance numbers in instruction.md).
- Sibling tasks with the same latent defect (one level form in every hidden set): #381730, #390027, #392739,
  #392762, #392869, #393406, #393413, #393445, #393448: NOT yet fixed (out of this session's scope).

## 8. Task Data Validation AR (2026-10-21): FAIL 4.7, "instruction.md - Evaluation framing" -> fixed

Every other dimension passed (writing quality, author-chosen items, output contract, execution contract,
scientific validity, security, similarity, genuine solution, anti-cheat, correctness/coverage/determinism,
environment). The new dimension's sub-checks: Evaluator named, Grading mechanics, Grading-framed limits and
thresholds, all FAIL: the instruction described the evaluation instead of requirements on the program.

**instruction.md changes (by Claude at the author's request; DISCLOSE as section 3 item 7).** The reviewer's
suggested rewrites were used where it gave them; the author's wording was kept wherever it was not grading-framed:
1. "Evaluation uses six hidden datasets from the same family but with different parameters, with ..." ->
   "The program must handle six additional datasets from the same family, with different parameters, the same
   format, ..." (reviewer's text).
2. "Each hidden dataset contains" -> "Each additional dataset contains" (reviewer's text).
3. "Every run (one per hidden dataset) has a 600-second wall-clock limit, 2 CPUs, 4096 MB of memory and 10240 MB
   of disk storage." -> "Each run, one per additional dataset, must finish within 600 seconds wall-clock using at
   most 2 CPUs, 4096 MB of memory and 10240 MB of disk storage." (reviewer's text, "of memory"/"of disk" kept).
4. "During grading, creating any socket ..." -> "In every run, creating any socket ..." (rest unchanged; the
   reviewer's "must not create sockets" would add a requirement with no failing verifier path).
5. "After each run, all of its processes are stopped ..." -> "The program must not rely on processes or files
   persisting between runs: after each run, all of its processes are stopped ..." (prefix from the reviewer;
   the exact reset sentence is kept, A6.8).
6. "A run counts only if the program exits with status 0." -> "The program must exit with status 0 on each
   run." (reviewer's text).
7. "are read-only during grading;" -> "are read-only during each run;".
8. "Packages installed during development will not be available during grading." -> "... will not be available
   in these runs."
9. "Scoring compares every entry of `branching_matrix` with the true matrix, the spectral radius of the
   submitted matrix with that of the true matrix, and each `endogenous_fraction` with the true realised share in
   the hidden data, all by absolute error. The tolerances are 0.12 ... All checks must pass on every hidden
   dataset; there is no partial credit." -> "Each `branching_matrix` entry and the output matrix's spectral radius
   must be accurate relative to the true matrix, and each `endogenous_fraction` must be accurate relative to the
   true realised share in the additional data, all by absolute error. Absolute error must not exceed 0.12 for
   each matrix entry, 0.09 for the spectral radius, and 0.12 for each endogenous fraction. All of these bounds
   must hold on every additional dataset." (reviewer's text; "submitted" -> "output").
Nothing else changed: no data, tests, tolerances or solution, so calibration, controls, Harbor, isolation and
regeneration evidence (section 7) still describe the uploaded version.

- `tools/make_upload.py`: new Evaluation-framing check (refuses hidden / grading / scoring / evaluation /
  verifier / tolerance / partial credit / "counts only if" / "checks must pass" in instruction.md); exit-status
  message updated. `--check all` on 2026-10-21: 393540 OK; every other task now flagged (reframe each before its
  next upload). CLAUDE.md and docs/REVIEW_CHECKS.md (new A0) record the rule and the accepted phrasings.
- Zip rebuilt: `uploads/task-393540.zip` (56 files), `make_upload.py 393540` all checks pass, no ZIP STALE.

## 9. Task Data Validation AR (2026-10-21, second run): FAIL 4.7, "instruction.md - Output contract" -> fixed

Evaluation framing now PASSES; every other dimension passes. Output contract check 10 failed: "requires the
bounds on every additional dataset but does not state a binary outcome. The binary reward appears only in
task.toml and tests/test.sh". Cause: the framing fix (section 8, item 9) dropped "there is no partial credit",
the instruction's only statement of the binary outcome.

**instruction.md change (by Claude at the author's request; DISCLOSE as section 3 item 8):** "All of these bounds
must hold on every additional dataset." -> "All of these bounds must hold on every additional dataset, and the
outcome is binary: meeting only some of them is a failure." (no grading words, so A0 framing stays satisfied).

- `tools/make_upload.py`: refuses a `reward_type = "binary"` task whose instruction lacks "outcome is binary"
  (self-tested: the previous text is refused). CLAUDE.md and REVIEW_CHECKS (A0 note, A2.3, A5 list of the 11
  output-contract checks) record it, plus the rule to re-read every dimension after any rewrite.
- No data, tests, tolerances or solution changed: section 7 evidence still describes the uploaded version.
- Zip rebuilt: `uploads/task-393540.zip` (56 files), `make_upload.py 393540` all checks pass, no ZIP STALE.

## 10. Task Data Validation AR (2026-10-21, third run): FAIL 4.7, "instruction.md - Evaluation framing" -> fixed

Output contract now PASSES (check 10 included); every other dimension passes. Evaluation framing failed only
"Grading mechanics": "instruction.md:19 'the outcome is binary: meeting only some of them is a failure.' ->
'Every additional dataset must satisfy every listed bound; satisfying only some bounds is insufficient.'"
("frames the all-bounds requirement as a binary outcome"). Evaluator named and grading-framed limits PASS.

**instruction.md change (by Claude at the author's request; DISCLOSE as section 3 item 9):** "All of these bounds
must hold on every additional dataset, and the outcome is binary: meeting only some of them is a failure." ->
"Every additional dataset must satisfy every listed bound; satisfying only some bounds is insufficient." (the
framing judge's own rewrite, verbatim). It keeps the all-or-nothing statement that output-contract check 10
asked for (the run before this one passed check 10 with the "only some ... is a failure" clause), stated as a
requirement on the program instead of as an outcome.

The three failed phrasings and the accepted one (`make_upload.py` self-test, 2026-10-21, real tool on swapped
copies of the instruction): "...; there is no partial credit." refused (framing + all-or-nothing); "All of these
bounds must hold on every additional dataset." refused (all-or-nothing); "..., and the outcome is binary: ..."
refused (framing + all-or-nothing); the current text: OK.
- `tools/make_upload.py`: framing check also refuses "outcome is binary", "binary outcome", "is a failure",
  "pass or fail"; the check-10 rule now requires the "only some ... is insufficient" clause. CLAUDE.md and
  REVIEW_CHECKS (A0 interaction note, A2.3, A5.10) give the three failures and the one accepted sentence.
- No data, tests, tolerances or solution changed: section 7 evidence still describes the uploaded version.
- Zip rebuilt: `uploads/task-393540.zip` (56 files), `make_upload.py 393540` all checks pass, no ZIP STALE.

## 11. Task Data Validation AR (2026-10-21, fourth run): FAIL 4.7, "instruction.md - Writing quality and form" -> fixed

Evaluation framing and Output contract now PASS; every other dimension passes. Writing quality check 7 failed:
"Code-like identifiers lack backticks in 'a local AF_UNIX or AF_NETLINK socket fails with a permission error, and
so do io_uring and 32-bit system calls'". In the source (and the zip) `AF_UNIX`, `AF_NETLINK` and `io_uring` were
backticked; the judge quotes plain text (every quote in the report has its backticks stripped), and the same
sentence passed check 7 in the four earlier runs. A code-like scan of the whole instruction (snake_case,
ALLCAPS, call(), --flag, /path, $VAR, file names, camelCase outside backticks / math) found nothing. Since the
judge is noisy, the sentence now leaves no generic word standing for an API name.

**instruction.md change (by Claude at the author's request; DISCLOSE as section 3 item 10):** "In every run,
creating any socket other than a local `AF_UNIX` or `AF_NETLINK` socket fails with a permission error, and so do
`io_uring` and 32-bit system calls." -> "In every run, `socket()` fails with the permission error `EACCES`
(`PermissionError` in Python) for every address family other than the local `AF_UNIX` and `AF_NETLINK`, and so do
`io_uring_setup()` and every 32-bit system call (`i386`)." Same meaning, matching the seccomp filter in
`tests/test_state.py` exactly (socket() -> EACCES except AF_UNIX/AF_NETLINK; io_uring_setup -> EACCES; i386-arch
system calls -> EACCES).

- `tools/make_upload.py`: refuses code-like tokens outside backticks or $ ... $ and a socket rule that does not
  name `socket()` (self-tested: the failed sentence is refused, the new one passes). REVIEW_CHECKS A1.7(e) and
  CLAUDE.md record it. `--check`: no other task has loose code-like tokens, but every other task with a socket
  rule is flagged for the generic socket sentence (besides the framing and all-or-nothing rules).
- No data, tests, tolerances or solution changed: section 7 evidence still describes the uploaded version.
- Zip rebuilt: `uploads/task-393540.zip` (56 files), `make_upload.py 393540` all checks pass, no ZIP STALE.

## 12. L2 review 485068 (2026-10-22): REJECTED, score 2, Output contract check 10 -> fixed

Reviewer: "instruction.md:19 says every dataset must meet every bound, but agent-visible instructions do not state
that the overall outcome is binary". Graded copy: the zip uploaded 2026-10-21 08:12 (line 19 and `test.sh:21-23`
match it; sha256 b3e2b4ae... stored in `uploads/submitted/`).

**Root cause.** (1) Wording: line 19 carried variant 3, a requirement that never names the TASK's two end states.
It passed check 10 in AR #3 (section 10) by chance; the L2 review re-runs the QD judges and it failed there, as it
had on #392762. Every check-10 failure in the repo (v3 x2, v5, v7) lacks the two end states; every sentence naming
them passed check 10. (2) Process: the check-10 rule changed six hours after this upload (#393474, #393490, #393492),
and `make_upload.py --check` flagged this FOLDER among a dozen refused tasks, but nothing marked that the copy UNDER
REVIEW now failed a known rule. The platform copy also lacked `PYTHONPYCACHEPREFIX` and the root-only reward directory.

**instruction.md change (by Claude at the author's request; DISCLOSE as section 3 item 11)**, line 19, last sentence
only: "Every additional dataset must satisfy every listed bound; satisfying only some bounds is insufficient." ->
"Solving this task requires every listed bound to hold on each of the six additional datasets; satisfying only some
bounds, or satisfying them on only some of the datasets, is insufficient and leaves the task unsolved rather than
partly solved." (variant 8; same sentence as #393492.)

Other fixes ported to the folder (each flagged by `--check` since 2026-10-21): `tests/test.sh` and `_lock_reward_dir`
make `/logs/verifier` root-only (0700) before any submitted code runs (copied from #393490); README "Reward path"
paragraph updated to match; `environment/Dockerfile` already had `PYTHONPYCACHEPREFIX` (zip was stale).
No data, tolerances, scoring code or solution changed.

Prevention: `make_upload.py` now (a) accepts only variant 8 (v3-v7 refused; self-tested), with a verdict ledger in
the code; (b) `--mark-uploaded <id>` stores the exact uploaded zip in `uploads/submitted/`, and every `--check`
re-applies the current rules to it and ends with "PLATFORM COPY AT RISK". CLAUDE.md records both.

Re-verification: reward-channel controls on the real verifier image (`reward_dir_controls.sh`,
`control_results_rewarddir.json`) and the exit-path isolation probe; results below. Harbor oracle not re-run (scoring
unchanged; the identical reward-directory port scored oracle 1.0 / nop 0.0 on #393490).
Results (2026-10-22, real verifier image built from the fixed folder): nop 0, write_reward 0, reward_daemon 0,
read_truth 0, crash_after_output 0 (all as expected, no `reward.json` left); isolation probe ALL PASS.
Zip rebuilt with `make_upload.py 393540`. After re-uploading: `python tools/make_upload.py --mark-uploaded 393540`.

**Superseded the same day (variant 9).** Before the push, #393545's AR (2026-10-22) failed Writing quality check 1 on the restating clauses of variant 6 ("... not solved otherwise; satisfying only some bounds is insufficient"); v8 carries two such clauses, and the gate (CLAUDE.md item 9) now allows only the rubric example's own form. **DISCLOSE (section 3 item 11, final text):** line 19's last sentence "Every additional dataset must satisfy every listed bound; satisfying only some bounds is insufficient." -> "The task is solved only if every listed bound holds on each of the six additional datasets." No other change; zip rebuilt, `--check 393540` OK.

## 13. L2 review 2026-11-07: REJECTED, score 4.73, tests - Structure 1 -> fixed (v1.1.0)

**Review.** Everything scored 5 except tests - Structure (1). Demands: (a) `tests/test.sh` must initialise
`/logs/verifier/reward.txt` to 0 before pytest and keep it on abnormal termination (the old script left no reward for
exit statuses other than 0/1); (b) CTRF must record individual tests (27 collected cases collapsed into 7 records,
parametrized cases shown as retries); (c) a second correct alternative, repeated-verifier comparisons of intermediate
values, explicit offline-oracle evidence; (d) README: scientific references, a realistic expert-time estimate, and
corrected statements on long-lag Hawkes dependence and on the discretized OU process.

**Root causes.** The graded zip was built 2026-10-22, before the protected-zero rule (L2 of #393448) and without the
later README requirements. (b) is new: pytest-json-ctrf 0.3.5 `Report.process_retries` cuts node ids at "[" and merges
parametrized cases, so `@pytest.mark.parametrize` can never keep separate records. `uploads/submitted/register.txt`
pointed at the wrong copy; the graded zip (sha 03885f912db7) is now registered, the old copy kept as
`superseded-393540-v2-2026-10-21.zip.bak`.

**Changes.**
- `tests/test.sh`: template copy; the zero is written first, before anything can fail; `reward.txt` is overwritten in
  place and never deleted (found by the pre-upload read-only review after the first port; template too).
- `tests/test_state.py`: from the template (`_sandbox`, `_Limits`, `test_run_limits`, `diagnostics.json`, protected
  zero); one test class per dataset instead of parametrize, 28 checks = 28 CTRF records; `_expose_estimator` makes every
  entry of the deliverable root-owned, so "read-only" holds for a deliverable collected with the runner's uid (template
  too). Tolerances unchanged (0.12 / 0.09 / 0.12); data and ground truth byte-identical (regeneration).
- `tests/isolation_check.py` moved from evidence to tests/, with resource paths and this task's output format.
- `solution/estimate.py`: comments only, numerics unchanged (sha256 0e7d45b31915...). Calibration not re-run.
- `solution/evidence/finer_grid_variant.py`: second correct alternative (15-s level steps, 10-s blocks, 45 burn-in,
  other seed).
- README rewritten: expert time 20 h with a breakdown, Physical premise table, references, approximations with measured
  sizes (including `w` smoothing, bounds on a, s, p, grid range, INNER = 2), data generation, identifiability; long-lag
  statement corrected (multi-generation cascades also reach beyond 600 s); "discretized OU" stated exactly (sampled exactly
  on a 5-s grid, held constant between points).
- `task.toml`: `turing/sampled-error-cascades`, version 1.1.0, `[verifier] timeout_sec = 5400`.
- `instruction.md`: section 3 items 12-14 (DISCLOSE).
- `tools/make_upload.py`: refuses parametrize. `CLAUDE.md`, `docs/REVIEW_CHECKS.md` C4.3, `docs/LESSONS_LEARNED.md`: the CTRF
  rule. Similarity not considered (author's decision, 2026-11-07).

**First validation batch discarded (host load).** Run on the image before the review fixes, with another session's
#392708 probes (four workers) on the same 2-core laptop: verifier runs 3-5 hit the 600-s limit on three datasets each
and scored 0; finished datasets were byte-identical to run 1. `session_level` lost three datasets the same way. Records:
`dev/task-393540/evidence/logs/v11/loaded_first_batch/`; disclosed in the README and in
`solution/evidence/host_load_timeouts.txt`. All runs and controls were repeated on the final image once the author paused
that session (07:39). Final runs: 986-1253 s per verifier run with two verifiers side by side, about 160-205 s per estimator
run on average, so about 3 times below the limit on this laptop; only other CPU-heavy jobs on top of that broke it. A
per-dataset timing watcher recorded nothing (`docker top -eo` needs a pid column), so it was removed and only the totals are
reported.

**Pre-upload read-only review** (one subagent, code not conclusions; no solver role). Applied: items above, "credited
twice" science slip, semi-Markov "lower bound" wrong (correlation = P(no renewal) at a stationary time), 0.79 -> 0.80 of
the tolerances, realised outage range 25-62 min, development range of m, tolerance arithmetic to five digits.
Kept on purpose: the "Comparator revision" note in `runs.txt` (a true record already on the platform; the author may move
it here). Not changed: the two alternatives share kernel, excitation and imputation code with the reference (stated
in the README).

**Final results (2026-11-07, final image).** Five verifier runs on the oracle artifact: reward 1, 28/28 checks, 28 CTRF
records, byte-identical `diagnostics.json` (sha256 e18aef1f217dee56...), 986-1253 s. Reference's worst errors 0.042 / 0.053 /
0.048. Alternatives: `mmpp` and `finer_grid` reward 1. All 26 controls as expected, crux controls through accuracy with no
timed-out dataset. Fault probes: reward 0 at exit 2, 124, 143, 137. Read-only probe, isolation check, regeneration: pass.
Zip built 2026-11-07 09:19, sha256 be1553b32b04..., 85 files; `--check 393540` passes. NOT yet uploaded: after the upload run
`python tools/make_upload.py --mark-uploaded 393540`. Not committed.

Not run (author's decision): blind / model trials. Not run: a local Harbor run of this version.

**After the upload of 2026-11-07 (zip be1553b32b04, registered with `--mark-uploaded`):** the L2 review of #392762 added the rule "synthetic-data plot and comparison with the reference". The folder now has that README section and
`solution/evidence/synthetic_plots.{py,txt}`, and the zip is rebuilt; verifier, data and estimator unchanged, so no re-run. The copy on the platform lacks the section: ask for a rework or wait for the review (author's decision).
