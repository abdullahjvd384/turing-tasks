# Project log — TB-Science task #392762 (`production-line-stop-cascades`)

Built with Claude Code on 2026-10-17 at the author's request: "similar to #390027 but change the
problem statement (not recovering the matrix; something out of the box), more tough, keep the method
but advanced, a mathematics category". **No blind agent trials** (author's decision).

Metadata: `mathematical-sciences` / `applied-mathematics` / `reliability: cascading-stoppage
modelling`; schema 1.4 new structure (`turing/production-line-stop-cascades`).

## 1. Design

- **Base:** #390027's model and code (#381730 + one persistent level of unstated form **shared** by
  the three event types); both pass5 models failed on #390027 and it passed every review.
- **New problem statement (out of the box):** the deliverable is not the branching matrix but two
  counterfactual cascade quantities per station, defined by exact formulas in the instruction:
  - `cascade_size[j]` = sum_i [(I − A)^-1]_ij − 1 (expected stops caused, all generations, by one
    fresh stop on station j);
  - `load_reduction[j]` = 1 − 1ᵀ(I − A_(j))^-1 m / 1ᵀ(I − A)^-1 m, A_(j) = A with column j zeroed
    (fraction by which the long-run total stop rate falls if station j's stops caused no stops).
  Truth: analytic from the generating A and m (`generate_data.cascade_quantities`), never estimated.
- **Why tougher:** both pass through (I − A)^-1, so the biases that the per-station-level and block
  models put into A are amplified; the two cruxes of #390027 (persistence, sharing) are unchanged.
- **Domain mapping:** 3 stations of a production line; micro-stops cause follow-on stops (blocking /
  starving) with a truncated Lomax delay (600 s, c 1–10 s); 20 shifts of 6.5 h; shift profile;
  shared line-condition level (material batch, ambient, crew); data-logger outages.
  `stops.csv` (time, station), `shifts.csv` (shift, start, end), `outages.csv` (start, end).
- New parameter sets and seeds (dev 811–813, hidden 801–806), #390027's ranges.

## 2. Code changes from #390027

- `solution/estimate.py`: `estimate_A` (the #390027 fit), `empirical_rates` (recorded stops per
  second of recorded shift time), `derived(A, lam)` (the stated formulas with m = (I − A)·lam),
  output keys `cascade_size`, `load_reduction`.
- `tests/test_state.py`: contract on the two keys (JSON types before coercion, finite, κ ≥ 0,
  R ∈ [0, 1]); `test_cascade_size`, `test_load_reduction` (absolute tolerances TOL_K, TOL_R from the
  calibration); 20 checks in total. Isolation, purge, seccomp and offline test unchanged.
- `controls.py`: every control writes the scored quantities through the oracle's `derived()` with the
  recorded rates, so only the fitted A differs between controls. `calibrate.py`: errors on κ and R
  (and A), raw fitted matrices stored.

## 3. instruction.md (DISCLOSE)

Data and model paragraphs: #390027's final text with domain-term substitutions. **Output and
scoring paragraphs are new** (written by Claude as formula-exact definitions in the same style,
because the scored quantities changed); the author should reword them in their own voice keeping
the formulas (facts: `instruction-facts-checklist.md`). Event counts measured: 15,382–36,415
recorded stops, largest hidden / largest dev = 1.71 ("about 15,000–37,000 … 1.7 times").

## 4. Measured facts

- Shift profile: largest change within the first or last hour 1.89×. Kernel c 1–9 s, γ 0.4–0.9.
- Level CV at most 0.795 (bound 1); one-minute correlation at least 0.867 (bound 0.8).
- `sha256(tests/data/ground_truth.json)` = `08bcf9491a6c…a55bb65d`.

## 5. Results (2026-10-17/18)

- **Calibration** (24 fits per estimator): tolerance rule 1.25 × worst correct-estimator error over 72
  fits, rounded up → TOL_K = 0.40 (0.2951), TOL_R = 0.07 (0.0488). Reference / two variants 4/4 joint;
  per-station HMM, shared 15-min blocks, free 15-min levels (62% of sets), one level per shift: 0/4 joint.
- **Controls on the final verifier**: all 20 as expected, no `reward.json`; Harbor nop 0, no exception.
- **Isolation / network / offline / regeneration**: all PASS. **Identifiability**: 67 shifts of κ and R,
  min 0.2 nats free, 0.9 with the stated kernel ranges, none exact.
- Instruction: event counts stated as exact bounds ("between 15,000 and 37,000 … at most 1.75 times"),
  the new hedge rule of make_upload (**minimal AI edit, disclose**).
- **Open risk (2026-10-18):** GPT-6 solved the sibling task #392739 with a pooled, smoothed nonparametric
  shared level (`dev/task-392739/evidence/gpt_trial/`); the same approach may solve this task. Do not
  upload until GPT's program has been run on these hidden sets (`dev/task-392739/evidence/gpt_experiment/`).

## 6. Hardened design finished (2026-10-18)

- Data: D3 design from #392739 (lev_sd 1.1, dwell 280-510 s, c 3-27 s); 7,958-17,226 hidden stops.
- Added the #392739 MMPP comparator (structurally independent, learned jump distribution) as calibration
  estimator and control `mmpp`; shipped as `solution/evidence/mmpp_comparator.py`.
- Calibration 54 correct-estimator fits -> TOL_K 0.50, TOL_R 0.10 (rule 1.25 x worst, rounded up).
  Instruction placeholders filled with 0.50 / 0.10 (**minimal AI edit, disclose**), plus "temporary files
  can be written to" (disclose).
- Controls (machine shared with another session's jobs; trimmed to the essential set): reference 1,
  MMPP 1, smoother 1-min 0, exploits 0, isolation probes 1. Identifiability at the final shifts: min 0.2 nats.

## 7. L2 review rejected (2026-10-20, Saurabh, score 2): Security hard gate `no-opaque-executable`

- Finding: `task_data/task_eval/model_2/artifacts/root/estimator/__pycache__/estimate.cpython-311.pyc`, "a
  byte-compiled Python module, with no documented trusted source". Script validation passed.
- Root cause: `artifacts = ["/root/estimator"]`; model 2 imported its own `estimate.py` there and the agent image
  wrote bytecode (no `PYTHONDONTWRITEBYTECODE`). Reproduced: `dev/task-392762/evidence/logs/pyc_probe.txt`
  (old image writes exactly that file, plus Numba `.nbi`/`.nbc` from `cache=True`; new image writes none).
- Fix: `environment/Dockerfile` sets `ENV PYTHONDONTWRITEBYTECODE=1`, `ENV NUMBA_CACHE_DIR=/tmp/numba_cache`
  (all 18 tasks); `make_upload.py` refuses without them; README Verification documents it; REVIEW_CHECKS B2.7.
  The agent image changed only; the verifier image, data, tolerances and controls are unchanged.
- **Not re-uploadable yet:** `make_upload.py --check 392762` lists 7 refusals from rules added after this zip
  was built (2026-10-18): offline probe status/DNS, data dir inside the working directory, Decimal parsing,
  duplicate keys, package allowlist, profile-quantile evidence. Port them (references in each message) and
  re-run the controls before the next upload.

### 7a. Port status (2026-10-21)

- Items 1-6 ported: `tests/test_state.py` rebuilt from #393445's verifier (offline probe status 0 only and no
  DNS lookup; data dir outside the working directory; `parse_float=decimal.Decimal`; `_no_duplicate_keys`;
  `ALLOWLIST_GUARD` + `test_package_allowlist`). Old file: `dev/task-392762/provenance/test_state_v1.py.bak`.
  Controls `duplicate_key`, `negative_zero`, `unlisted_package`, `direct_dependency` (0) and `empty_workdir` (1)
  added; exploit controls use cached reference answers (`oracle_answers.py`). Docker smoke test: nop 0, both
  probes pass. README Verification updated (controls table and runs still to redo).
- Item 7: `dev/task-392762/evidence/profile_scored.py` (reference ECM + SQUAREM, each scored quantity pinned at
  truth +- tolerance; records `logs/profile_scored_{a,b}.jsonl`, summary `solution/evidence/profile_scored.txt`).
  **4 of 64 attainable boundaries fail the 3.0 threshold**: hidden_2 kappa[0]+ 1.44, kappa[1]+ 2.01 (kappa
  1.6/1.3/0.95 with only 7,958 stops: SE ~0.21, fails even at the expected estimate); hidden_6 kappa[1]+ 2.00,
  R[1]+ 1.58 (SE fine, the realisation's MLE is 1.7-2.8 SE above truth). Median delta 14.0. Calibration shows no
  bias in the reference (signed kappa error mean -0.015, sd 0.12). hidden_4's free fit did not converge (3008 maps,
  oscillating ~0.09); its quantities pass but the record must be redone.
- **Blocked on the author's decision**: the data of hidden_2 / hidden_6 must change (rule: change the data, not
  the tolerance), then recalibration, tolerance rule, profile, controls, Harbor. No zip until then.

### 7b. Re-upload on the v1 data (author's choice, 2026-10-21)

- The author chose the ~4-hour re-upload over the data redesign (16-18 h). The v2 hidden_2/hidden_6 work is parked:
  generator specs (seeds 822/826, A and m in the PROJECT_LOG §7a discussion), partial profile records
  `logs/profile_scored_v2new{1,2}.jsonl` (hidden_2: 10/11 attainable boundaries pass, smallest 3.85; hidden_6:
  2/12 done, both pass). Profile scan v1 records: `logs/profile_v1/`.
- Shipped data restored to v1 (`ground_truth.json` sha256 37a9ab29...cd44, regeneration byte for byte).
  `profile_scored.*` is not shipped (dev evidence only).
- `make_upload.py` keeps the profile check strict by default; the author builds with `--waive-profile` (an explicit,
  printed decision; a hard-coded per-task waiver was refused by the permission system as a self-granted bypass).
- Known open risk in this upload: post-eval Test Accuracy on hidden_2 (kappa 1.6, 7,958 stops) and hidden_6.
- Instruction change since the last upload (for the AI-assistance disclosure): commit 521770c deleted the sentence
  "The program must not depend on any file outside `/root/estimator/` and the supplied `--data-dir`." (unenforceable).

### 7c. PAUSED by the author (2026-10-21) — resume point

State: v1 data restored and verified; verifier items 1-6 ported (`tests/test_state.py`); controls ported;
`oracle_answers.json` built for the v1 files; README Verification mechanics updated. The full control run was
stopped cleanly before any control finished (no results files; old results archived in `control_results_v1/`).
On "resume", in order:
1. `wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/.../dev/task-392762/evidence/controls.sh` (all 22 controls, 2 workers,
   merges into `control_results.json`, prints ALL AS EXPECTED). Don't run it while another task's controls load the
   machine; re-run any 600-s timeout alone.
2. `dev/task-392762/evidence/verifier_checks.sh` (isolation, network block with internet, offline + regeneration).
3. `dev/task-392762/evidence/harbor.sh` (oracle x1 = 1, nop = 0).
4. Copy `control_results.json`, `isolation_check.txt`, `network_block_check.txt` to `solution/evidence/`; README:
   controls table (21 checks; new rows duplicate_key / negative_zero / unlisted_package / direct_dependency 0,
   empty_workdir 1), Runs paragraph, `runs.txt`, evidence `README.txt`.
5. Author builds: `python tools/make_upload.py 392762 --waive-profile`; then `--check 392762` (no REFUSED except the
   waived check, no ZIP STALE).

### 7d. Instruction reframing for the #393540 framing rules (minimal AI edit, DISCLOSE), 2026-10-21

Nine sentence-level replacements (before: `dev/task-392762/provenance/instruction_before_framing.md`); facts and
numbers unchanged: "Evaluation uses six hidden datasets ..." -> "The program must handle six additional datasets
..."; "Each hidden dataset" -> "Each additional dataset"; "Every run (one per hidden dataset) has a 600-second
wall-clock limit, ..." -> "Each run, one per additional dataset, must finish within 600 seconds wall-clock using at
most ..."; the socket sentence -> the #393540 wording naming `socket()`, `EACCES`, `io_uring_setup()`, `i386`;
"After each run, ..." prefixed with "The program must not rely on processes or files persisting between runs:";
"A run counts only if the program exits with status 0." -> "The program must exit with status 0 on each run.";
"read-only during grading" -> "during each run"; the package sentence -> "Use only Python 3.11's standard library
and ... Packages installed during development will not be available in these runs."; the scoring paragraph ->
"Each entry ... must be accurate relative to its true value ... Absolute error must not exceed 0.50 ... and 0.10
... Every additional dataset must satisfy every listed bound; satisfying only some bounds is insufficient."
Verifier behaviour is unchanged by these edits (controls and Harbor above stay valid).

### 7e. Task Data Validation AR (2026-10-21, FAIL 4.7): Output contract check 10

- Finding: "instruction.md:19 says every additional dataset must meet every bound, but the agent-visible
  instruction does not state that the outcome is binary" (all other dimensions passed, Evaluation framing too).
- Root cause: the #393540 framing judge's rewrite ("Every additional dataset must satisfy every listed bound;
  satisfying only some bounds is insufficient.") implies the all-or-nothing structure but never names it; check
  10 wants it named. Grading words ("outcome is binary", "partial credit", "is a failure") fail framing instead.
- Fix (minimal AI edit, DISCLOSE): last sentence of the accuracy paragraph -> "Every listed bound must hold on every
  additional dataset; this is an all-or-nothing requirement, and satisfying only some bounds is insufficient."
- Prevention: make_upload requires "all-or-nothing requirement" + the "only some ... insufficient" clause for
  binary tasks; CLAUDE.md / REVIEW_CHECKS A0 updated; `--check all` run to list the other exposed tasks.

### 7f. Task Data Validation AR (2026-10-21, FAIL 4.7): Evaluation framing, Grading mechanics

- Finding: "'all-or-nothing' frames the requirement as pass/fail mechanics"; suggested rewrite "Every listed bound
  must hold on every additional dataset; satisfying only some bounds is insufficient." = the wording that failed
  Output contract check 10 on the previous AR. All other dimensions passed, Output contract included.
- Partly agreed: "all-or-nothing" is scoring vocabulary; the suggested rewrite would re-open check 10.
- Fix (minimal AI edit, DISCLOSE): "Every listed bound must hold on every additional dataset; satisfying only some
  bounds is insufficient, and a single violated bound on any one dataset leaves the requirement unmet."
- Prevention: make_upload refuses "all-or-nothing" and requires both clauses; CLAUDE.md / REVIEW_CHECKS A0.
