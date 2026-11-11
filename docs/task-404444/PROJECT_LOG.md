# Task #404444 — PROJECT_LOG

## 1. Brief (2026-11-01)

Author's brief: study #393534 (vocal-response-cascades: three-species Hawkes call records, unlabelled co-evoked call
clusters, hidden activity level of unstated form; scored on the response matrix, its spectral radius and the response
fractions) and build a new task of strongly similar mathematical structure with a meaningful new challenge. No model
evaluations. The machine's four cores were busy with the #381774 session; the author frees them on request.

Session start: `make_upload.py --check all` run. Open refusals of other tasks (PLATFORM COPY AT RISK: 392708, 393448,
393474, 393492, 393534, 393540, 394683, mostly the new "per-run limits not enforced" rule) belong to other sessions;
reported to the author, not touched. No folder, log or git history exists for #404444.

## 2. Idea (Phase 1)

Cruxes already used on #393534's model (excluded): bursts with cause inheritance (#393492), storage selection
(#392708), an unrecorded species (#381774), per-call salience (#393474), post-alarm silence (#392739), lockout dead
time (#393448), trading plans (#394683). Solved families (memory `solved-crux-families`) excluded.

Candidates considered:
1. Hidden noise-driven detection loss (undetected calls still evoke responses): needs latent-call augmentation like
   #381774; heavy; overlaps it. Not pursued.
2. Missing species labels for overlapping calls: ignorable when missingness depends only on observed context; a
   careful agent imputes labels inside its EM. Weak. Not pursued.
3. Duplicate detections: rejected in #393534 as weakly identified. Not pursued.
4. Classifier confusion with unknown rates: identifiability doubtful (rotation of latent types). Not pursued.
5. **Level-modulated responsiveness (lead).** The hidden activity level L_i multiplies both spontaneous calling and
   the receiver's responsiveness: a call of species j adds L_i(t) A[i][j] g_j(t - t0) to species i (a motivated
   animal calls more and answers more readily; Markov-modulated Hawkes models in which a hidden regime scales both
   the background and the excitation). L_i has time average 1 over the record, so A is the level-mean response
   matrix. Default attractor: a Hawkes fit with an additive-only level (#393534's reference) estimates the
   call-weighted responsiveness E[L_i | parent] A_ii: parents of species i sit where L_i is high (size bias,
   about 1 + CV^2 plus cascade amplification), so diagonal entries are inflated; off-diagonal ones are not (levels
   independent between species). It also fixes the documented weak spot of the family: in #393534 and its siblings
   the level crux missed by only 1.1-1.6x tolerance; here a wrong level biases the score at first order, and a
   plug-in level (smoother) suffers both attenuation and self-inclusion of the cascade.
   Stability: L must be bounded (saturation) and rho(A) * max L < 1, or cascades explode in high-level periods.
   Prototype generator caps the raw level at 2.4 (about 2.1 after normalisation), rho(A) 0.22-0.34.

## 3. Kill-fast bench (`dev/task-404444/proto/`, 2026-11-01)

`gen.py` (6 bench specs b1-b6: three level forms, co-evoked laws as #393534; 34k-50k calls; response fractions
0.20-0.47; max local branching rho(diag(Lmax) A) 0.47-0.71), `ref.py` (#393534's SEM with level-modulated responses;
modes ffbs / plugin:<min> / one), `constA.py` (= #393534's reference, unchanged), `evalb.py`, `run_jobs.py`,
`jobs_bench.txt` (36 fits). Smoke test (6 sweeps on b1): runs, max |dA| 0.029 already.

Bench results (2026-11-01, one realisation per spec, worst |error| per file; max|dA| / drho / max|df|):

| method | b1 | b2 | b3 | b4 | b5 | b6 |
|---|---|---|---|---|---|---|
| reference (ffbs) | .010/-.006/.010 | .015/+.014/.010 | .010/-.009/.013 | .008/-.003/.011 | .011/-.004/.015 | .009/-.009/.010 |
| #393534 reference (constA) | .114/+.089 | .150/+.135 | .099/+.085 | .068/+.059 | .125/+.093 | .044/+.010/.027 |
| nolevel (L = 1) | .176/+.156 | .217/+.198 | .141/+.134 | .133/+.121 | .195/+.168 | .118/+.084 |
| plug-in smoother 10 min | .111 | .165 | .109 | .065 | .113 | .064 |
| plug-in 30 min | .043 | .075 | .023/-.024 | .005/-.006/.013 | .033/-.051 | .041/-.044 |
| plug-in 45 min | .013/-.018/.021 | .036 | .039 | .030 | .021/-.014/.026 | .033 |
| plug-in 60 min | .022 | .013/+.001/.006 | .061 | .052 | .039 | .029 |
| plug-in 90 min | .054 | .053 | .087 | .078 | .076 | .046 |
| exogenous leave-one-out smoother 5 min | .090 | .124 | .091 | .051 | .098 | .048/-.072 |
| exo LOO 15 min | .042 | .036 | .039/-.056 | .013 | .037 | .041/-.045 |
| exo LOO 30 min | .028 | .033 | .046 | .040 | .056 | .022 |

Reading: the reference is within 0.015 everywhere (information wall passed). #393534's reference (constant
responses, level on exogenous calls only) is biased up on the diagonal on every file (size bias), the no-level fit
by 0.12-0.22. Plug-in level smoothers in the modulated model are biased low at short widths (self-inclusion of
the cascade, noise) and high at long widths (over-smoothing removes the size bias correction); the zero crossing
lies at a different width for each file (plug-in: b4 ~30 min, b1/b5 ~45, b2 ~60; exo-LOO ~20-25 min), so a fixed
width passes at most one or two files. Open risk recorded: a smoother tuned per file could land inside on some files.

## 4. Go/no-go (2026-11-01): GO

New crux (level-modulated responsiveness) defeats #393534's method and the no-level fit by 3-10x any fair
tolerance; co-evoked crux kept from #393534; level smoothers fail overall (file-dependent zero crossing).
Specification changes made after the bench and BEFORE any shipped file was generated (to spread the smoothers'
zero-crossing widths and strengthen the weakest file): hidden_2 tau 3000 -> 4500 s, hidden_3 tau 1600 -> 1300 s,
hidden_6 tau 3600 -> 5400 s and diagonal 0.10 -> 0.15 (rho 0.35). dev_2's matrix lowered (rho 0.389 -> 0.344) to
respect the stated bound rho(A) < 0.36. Hidden seeds 4101-4106 pre-registered (bench seeds 41-46 were the
validation realisations); dev seeds 51-53. The changed specs are validated by the fresh realisations (k = 1) in the
calibration queue.

## 5. Build (2026-11-01)

- `tests/generate_data.py` (#393534's generator with the level capped at 2.4 before normalisation to average 1,
  responses thinned by L_i(t) / max L_i, `level_stats` in the truth). Shipped files generated: 31,594-50,372 calls.
- `solution/estimate.py` = `proto/ref.py` (mode ffbs) with the output wrapper. Correct alternatives ported:
  `mmpp_comparator.py` (12-state MMPP level; Baum-Welch emissions = exogenous + response calls), `ar_level_variant.py`,
  `exact_variant.py` (NMAX 40, 2.0015-s window, 30-s steps, 61-point grid, 500 sweeps).
- Controls: `science_controls.py` (v393534 = #393534's estimate.py unchanged; nococ; nolevel; plugin30/45/60 via
  `control_em.py` = proto/ref.py), `smoother_gpt.py` (s3, s15). Edge specs `edge_specs.py` (level at the 2.5 cap and
  CV 0.7, rho 0.35, c = 2 s, gamma at both bounds, correlation at the bound).
- Production queue `dev/task-404444/evidence/jobs_main.txt` (101 fits, 4 workers, run_queue.py -> main.jsonl).

## 6. instruction.md: drafted by Claude (author's standing choice, 2026-11-01) — disclose every sentence

The author chose "Claude drafts it, every sentence disclosed" (memory `claude-drafts-instructions`, all tasks). The
whole of `tasks/task-404444/instruction.md` was written by Claude Code, following #393534's accepted instruction
(the paragraphs on the development data, files, co-evoked calls, kernel, deliverable, execution limits, sandbox,
packages, pass/fail sentence and closing line are #393534's wording with this task's numbers). Sentences, in order:
1. Title "Vocal Response Cascades Scaled by an Activity Level" (first draft said "Driven by a Hidden Activity Level"; "Hidden" is refused by make_upload.py as evaluation framing).
2. Development data paragraph (#393534 wording): paths; three species, one recorder, classifier, 30 days; no truth.
3. File paragraph (#393534 wording): `calls.csv` (time, species; seconds since 00:00, sorted, ms; labels 0-2),
   `record.csv` (start, end); every call recorded; no call before start influences the recording.
4. NEW level paragraph: each species has an activity level L_i(t) changing randomly (weather, motivation), form
   unspecified, may differ between datasets; exogenous, mutually independent; scaled so that its average over the
   recording equals 1, otherwise stationary; never exceeds 2.5 (generated <= 2.20); SD <= 0.9 x mean (generated
   CV <= 0.59); corr >= 1 - u/1200 (checked numerically, facts.txt).
5. Exogenous calls: intensity L_i(t) s_i(t); daily shape, same every day, may differ by species and dataset, max/min
   within any hour <= 1.8 (generated <= 1.70).
6. Co-evoked paragraph (#393534 wording; "on the activity level" -> "on the activity levels").
7. NEW response paragraph: every call can evoke responses, scaled by the responder's level (merged into one sentence
   with the formula to avoid a restating clause, A1.1); a species-j call at t0 adds L_i(t) A[i][j] g_j(t - t0), contributions add up;
   kernel family and ranges (#393534 wording); meaning of A "while the level of species i equals 1"; spectral
   radius of A below 0.36 (generated <= 0.35); exogenous and co-evoked calls are not evoked by an earlier call.
8. Deliverable paragraph (#393534 wording).
9. Additional datasets: 33,900 to 50,400 calls, at most 1.02 x the largest development dataset (facts.txt:
   33,951-50,372, ratio 1.0109); limits, sandbox, reset, exit status, read-only directories (#393534 wording).
10. Packages (#393534 wording).
11. Accuracy paragraph with the tolerances (filled from calibration) and the variant-13 sentence; closing line.

## 7. Calibration, controls, validation (2026-11-01)

- Production queue (101 fits, main.jsonl): reference 12 calibration fits worst 0.0199 / 0.0197 / 0.0221; comparator
  0.0264 / 0.0194 / 0.0200; exact variant 0.0199 / 0.0175 / 0.0197. Tolerances by rule (1.25 x worst over 36 fits,
  0.005 grid): TOL_A 0.035, TOL_RHO 0.025, TOL_F 0.030. Edge specs (reference): 0.025 / 0.017 / 0.021.
- AR-level variant (#393534's ar_level_variant.py ported, 41-point grid): biased up on 10 of 12 fits (hidden_3
  0.047 / +0.040; hidden_5 +0.025 / +0.027). First classified as a control; then a diagnostic on an 81-point grid
  (ar_fine.py, arfine.jsonl) gave hidden_3 0.020 / +0.015 / 0.009 and hidden_5 0.012 / +0.007 / 0.007: the bias was
  grid coarseness (spacing 0.15 in log L ~ one step's innovation), which matters here because the level enters the
  scored matrix directly. The shipped variant uses 81 points (R.Q = 81) and is the third correct alternative; it was
  run on the six shipped files only (ar81.jsonl) and is not part of the tolerance rule.
- Science controls on the shipped files (worst-error / tolerance per file, control_margins.txt): v393534 1.8-5.7,
  nococ 6.1-13.3, nolevel 4.5-8.3, GPT smoothers 10.7-15.4 (all fail 6/6); plug-in smoothers 30/45/60 min fail 4/6
  each, pass 2/6 each (a different pair per width). OPEN RISK: a per-file width choice could pass.
- Docker (final_validation.sh): offline oracle exit 0, 440 s (3 dev files, loaded host); stream B: all 30 controls as
  expected; fault probes (collection error, time limit, SIGTERM, SIGKILL) leave reward 0; regeneration identical.
  Isolation check: every path PASS except cpu_widen, which was not stopped because the Docker VM was saturated (two
  determinism runs + stream B + two host fits): the probe never obtained more than 2 CPUs of time. Re-run alone.
- Final: AR-level variant on the 81-point grid graded in the verifier: reward 1 (0 of 28 failed). All 31 controls as
  expected (control_results.json; oracle row from the five determinism runs: reward 1, 28/28, byte-identical
  diagnostics.json, 916-1138 s per run of six datasets). Isolation re-run alone: ALL PASS. validation.txt assembled.
  `make_upload.py --check 404444`: OK.
- Not run (author's decision): blind / model trials. Not run (time): local Harbor runs, profile-likelihood scans.

## 8. Task Data Validation auto review (2026-11-01, score 4.7, FAIL) and v1.1.0

Failed only "tests - Correctness, Coverage, and Determinism", check 2 input domain: "The stated family permits the
co-evoked law to depend on the exogenous species (instruction.md), but every graded specification uses one count and
delay law for all three ... The oracle likewise fits one shared count distribution and delay histogram ... a solver that
assumes those laws are species-independent can score 1 without handling a permitted input." Everything else passed.

Root cause: #393534's co-evoked sentence (copied) states a wider class than the generator and the oracle: one
"unspecified law" for number, species and delays that "may depend on the species of the exogenous call". The generator
uses one count law (with P(cluster)) and one delay law per dataset, species i.i.d. from a mixing row that depends on the
exogenous species, delays i.i.d. and independent of species; the oracle fits exactly that (p_n, q[leader, follower],
delay histogram). Same audit found two more unexercised freedoms: the three levels could follow different laws (the
generator uses one law per dataset, independent copies; the oracle shares sigma and p), and `record.csv` is always
start 0 / end 2592000 (hard-codable, unstated).

Fix (no data, verifier or solution change; calibration and Docker validation stay valid): the instruction now states
exactly what varies (v1.1.0). Claude-written edits, for disclosure:
1. File paragraph: "; in every dataset `start` is 0 and `end` is 2592000 (30 days)".
2. Level paragraph: "the levels of the three species are mutually independent and, within a dataset, follow the same law".
3. Co-evoked paragraph: "The number of co-evoked calls per stimulus (possibly zero), their species, and their delays
   within that window follow unspecified laws that may differ between datasets. Within a dataset, the law of the number
   is the same for every species of the exogenous call; given the number, the species of the co-evoked calls are
   independent draws from a law that may depend on the species of the exogenous call, and their delays are independent
   draws from one law, independent of their species. None of these laws depends on the time of the exogenous call or on
   the activity levels, and different stimuli are mutually independent." (replaces the single "may depend" sentence)
README Identifiability: the same facts plus the list of freedoms the hidden files exercise; facts.txt now prints the
co-evoked law and level law per spec and the record start/end values. solution/evidence now ships run_queue.py,
calibrate_table.py, collect_answers.py, control_margins.py, summarize_final.py (listed in its README.txt but missing
from the first zip). task.toml version 1.1.0. Zip rebuilt, `--check 404444` OK, recorded as not uploaded.

Audit of every task (CLAUDE.md): the same sentence is in 381774, 392708, 392739, 393474, 393534 (generators identical:
one count and delay law per dataset); 393492 and 394683 already use the narrowed form. `make_upload.py` now refuses the
old sentence (REVIEW_CHECKS C2.0); those five show it (PLATFORM COPY AT RISK for the uploaded ones). Reported to the
author; not edited here (other sessions' tasks).

## 9. Platform result and cleanup (2026-11-02)

v1.1.0 uploaded 2026-11-02 (register: sha256 8094325fefdb, seeded by hand and confirmed with `--mark-uploaded`).
Author: every platform check passed and both models failed pass5. Task done.
Cleanup: the 52 untracked regenerable data files (dev/task-404444/cal/**/calls.csv, record.csv; proto/bench/**/*.csv,
*.npy; 19 MB) deleted; regenerate with tests/generate_data.py (--only / --seed-offset) and proto/gen.py. WSL
validation folders (~/motiv404444-final, ~/motiv404444-controls) and the images motiv404444-agent/-verifier removed.
Committed evidence (dev/task-404444/evidence, logs, stored estimates) kept.
Note: the re-skin gate added on 2026-11-02 (`make_upload.py`, after #392708's Run Checks refusal) now flags this task
against #393534 (instruction 95 %, code 89 %) and its siblings; the platform accepted it before the gate existed. A
rework would mean a new task written from scratch; author's decision.

## 10. L2 review REJECTED (2026-11-10, score 4.47) and v1.2.0

Reviewer: Kanchan Kushwaha. Every criterion 5 except "tests - Structure" (1) and "tests - Correctness, Coverage, and
Determinism" (1). Verbatim points: (1) "tests/test.sh, lines 49 and 75, deletes reward.txt before rewriting it, creating
a narrow interval in which abrupt termination can leave the authoritative reward missing"; (2) "the CTRF files contain
only eight test-function entries although pytest executes 28 parameterized checks"; (3) "the three positive
alternative-control rewards were obtained by replaying precomputed dataset-keyed answers ... Provide successful
end-to-end verifier runs for at least two distinct correct alternative implementations and validate the corrected
verifier version. The core scientific design does not require replacement." The line numbers match the folder at
v1.1.0 (= the registered platform copy). Points 2 and 3 were already known rules (#393540, #393474, 2026-11-07) that
`make_upload.py` flagged as PLATFORM COPY AT RISK; point 1 is new (the in-place overwrite of the 2026-11-07 template
is not atomic either).

Fixes (data, instruction, reference solution and tolerances unchanged; v1.2.0):
- Verifier = the current template (dev/shared/verifier_template, itself fixed today): every reward published by atomic
  replacement (`publish_reward`: reward.txt.new + `mv -f -T`; `os.replace` in `_lock_reward_dir`), reward.txt never
  deleted or truncated once written; one test class per dataset (`_DatasetChecks`, 28 CTRF records); watch-loop exit
  gate (exit after 600 s refused, final unthrottled limits check; memory `watch-loop-exit-gate`); the deliverable made
  root-owned before the runs. `make_upload.py` now refuses non-atomic reward writes (REVIEW_CHECKS C4).
- Correct alternatives run LIVE from their original files (`run_controls.py`, LIVE: thin entry point + `alt/estimate.py`
  + `alt/evidence/<file>`); removed from `controls.py` / `replay_answers.json` / `collect_answers.py`. Per-run seconds
  observed from outside the container (`docker top`, 5 s). The AR-level variant (1185-1527 s per file with its dense
  81 x 81 grid transition) now uses a band (transitions below 1e-17 of the largest from their state set to zero, matrix
  transposed): identical sampled paths to the dense kernel on the same draws (0 of 129,600 points in five settings,
  sufficient statistics bit-equal; scratch check), level step 1.92 -> 0.53 s, sweep 2.09 -> 0.71 s on hidden_4.
- isolation_check.py: late_exit / late_disk cases (from #404488). README synthetic-data text plots
  (`synthetic_plots.py`, `synthetic_plots.txt`). task.toml 1.2.0.
- Validation (final_validation.sh A and B side by side, each ONE verifier at a time; the old layout ran three at once):
  see section 11.
No instruction.md change (nothing to disclose for this version).

## 11. v1.2.0 final validation (2026-11-10) and zip

`final_validation.sh` A and B side by side, one verifier at a time per stream; isolation check alone afterwards
(`recheck.sh iso`). Everything in `solution/evidence/validation.txt` (summarize_final.py) and `control_results.json`
(B and A merged); old v1.1 logs kept in `dev/task-404444/evidence/logs/final_v1.1/`.
- Offline oracle (agent image, `--network none`, solve.sh): exit 0, 298 s, artifact sha256 = solution/estimate.py.
- Five verifier runs on that artifact: reward 1 each, 522-563 s, diagnostics.json byte-identical, pytest outcomes
  identical, ctrf.json 28 records / 28 names / 0 retries in every run, no reward.json. Errors at most 0.020 / 0.017 /
  0.014 (tolerances 0.035 / 0.025 / 0.030).
- Correct alternatives LIVE (each from its original file behind a thin entry point, never replayed):
  independent 197-259 s per run, worst 0.0288 / 0.0197 / 0.0200; ar_level (banded FFBS) 283-335 s, 0.0198 / 0.0154 /
  0.0148; exact_variant 182-219 s, 0.0202 / 0.0169 / 0.0149. All reward 1, 0 of 28 failed, 28 CTRF records.
- Numerical environment: the same seeded code differs slightly between the laptop .venv and the verifier image (the
  stochastic EM follows another Monte Carlo path when rounding changes): reference live vs stored fit up to 0.0021 per
  entry; comparator hidden_1 worst entry 0.0264 (calibration) -> 0.0288 live (0.82 of TOL_A, D3b margin 1/1.2 = 0.833
  still met). Tolerance rule kept on the 36 calibration fits; stated in the README Tolerances paragraph.
- All 26 other controls as expected (science controls by replay, 7-18 of 28 failed; baselines, exploits, contract,
  isolation probes live). Fault probes (collection error, 20-s backstop, SIGTERM, SIGKILL): reward.txt = 0 each.
  Regeneration byte-identical. Isolation check ALL PASS incl. late_exit / late_disk (zombie counts = exited processes
  not reaped by PID 1 of the check container; explained in validation.txt).
- tests/ in the validation image byte-identical to the folder (sha256 of Dockerfile, generate_data.py, test.sh,
  test_state.py). After the runs only docstrings changed (ar_level_variant.py band() wording and "Third" -> no
  ordinal; mmpp_comparator.py / exact_variant.py first sentence: run live, structurally independent level model /
  sensitivity check; comparator Baum-Welch fits "the calls of the current labelling" = lab != 1, as the code does).
- README: Verification (atomic publish, exit gate, 28 CTRF records, session bound 4320 s), synthetic-data plots
  section with two text plots (synthetic_plots.txt), Tolerances (banded AR, numerical environment), Validation runs,
  Controls header (alternatives live; negative science controls replayed), independence of each alternative.
- `make_upload.py --check 404444`: OK. Zip rebuilt (59 files, sha256 c34f6c000368...). NOT uploaded yet: the author
  uploads it as the rework, then `python tools/make_upload.py --mark-uploaded 404444`. No instruction.md change, so
  nothing new to disclose. No trials (author's decision).

## 12. Task Data Validation auto review FAIL (2026-11-10, score 4.7, Writing quality check 7) and v1.2.1

Every dimension PASS except "instruction.md - Writing quality and form", check 7: "The code identifiers 'socket()' and
'io_uring_setup()' appear outside backticks in the sentence beginning 'In every run, socket() fails'; in the
instruction, those two identifiers are actually unformatted." Both WERE backticked (folder, zip and every committed
version; the same sentence passed this check on v1.0/v1.1 and in 18 other tasks). Diagnosis: they were, with `$HOME`
and `response_matrix[i][j]`, the only code spans that a regex search for the span itself cannot find (`socket()` as
an extended regex matches "`socket`"), so a judge that verifies by pattern search concludes "unformatted". Fix: no
regex metacharacter inside any code span; `make_upload.py` now refuses them (REVIEW_CHECKS A1 (f), CLAUDE.md).

**instruction.md edits to disclose (minimal factual-form corrections by Claude, meaning unchanged):**
1. "In every run, `socket()` fails ... and so do `io_uring_setup()` and every 32-bit system call (`i386`)." ->
   "In every run, the `socket` system call fails ... and so do the `io_uring_setup` system call and every 32-bit
   system call (`i386`)."
2. "`response_matrix`, a 3×3 list of lists of non-negative numbers in which `response_matrix[i][j]` estimates
   $ A[i][j] $" -> "... in which entry $ j $ of inner list $ i $ (both counted from 0) estimates $ A[i][j] $".
3. "temporary files can be written to the working directory, which is also `$HOME`, or `/tmp`." -> "... the
   working directory, which the `HOME` environment variable also names, or `/tmp`." (`_runner_env` sets HOME to the
   working directory.)
tests/, solution/, data unchanged, so the v1.2.0 validation (section 11) stands. task.toml 1.2.1. Zip rebuilt
(sha256 3a8ef6e9d860...), `--check 404444` OK. Author: upload it, then `--mark-uploaded 404444`.

## 13. Pass@1 Reward Validation auto review FAIL (2026-11-10, score 4.5, Test Accuracy) and v1.2.2

Every dimension PASS except Test Accuracy: "submitted code can launch python3 -S, add the installed site-packages
path, and import an otherwise forbidden package ... tests/Dockerfile installs pytest and its dependencies in that
image ... a numerically passing submission can violate an explicit dependency requirement and still receive reward 1."
Correct. Reproduced on the v1.2.1 verifier (dev/task-404444/evidence/logs/bypass_check/old_verifier_v1.2.1.json):
`site_bypass` and `guard_strip` scored reward 1.

Fix (template first, then this task):
- tests/isolate_packages.py (new, run at image build by tests/Dockerfile): every distribution outside the
  Requires-Dist closure of numpy/scipy/pandas/numba (code and metadata) moves into root-only /opt/verifier-site;
  ensurepip's bundled pip/setuptools wheels become root-only. Build log: permitted llvmlite, numba, numpy, pandas,
  python-dateutil, pytz, scipy, six, tzdata; moved iniconfig, packaging, pip, pluggy, pygments, py.py, _pytest,
  pytest, ctrf (pytest-json-ctrf), _distutils_hack, distutils-precedence.pth, pkg_resources, setuptools, wheel (with
  dist-info). Root's pytest finds them through ENV PYTHONPATH (Dockerfile) and `export PYTHONPATH` (test.sh).
  Moving, not chmod: an untraversable directory still imports as an empty namespace package.
- test_state.py: ALLOWLIST_GUARD simplified (second layer; dependencies permitted); ALLOWLIST_PROBE now also checks
  that the runner sees exactly the permitted distributions, that /opt/verifier-site and the wheels can be neither
  listed, stat-ed nor opened, and that no hidden package imports by plain import, python3 -S / -I / -S -E -s with an
  extended sys.path, without the guard, by file path or by zipimport of a wheel.
- Controls: direct_dependency now expected 1; new site_bypass, isolated_bypass, guard_strip, ensurepip_wheel
  (expected 0). Smoke run on the new verifier: nop 0, unlisted_package 0, direct_dependency 1, site_bypass 0,
  isolated_bypass 0, guard_strip 0, ensurepip_wheel 0, empty_workdir 1 (28 CTRF records each).
- make_upload.py refuses the in-process-only layout and an instruction that does not name the dependencies.

**instruction.md edit to disclose (Claude, minimal):**
4. "Use only Python 3.11's standard library and `numpy==1.26.4`, `scipy==1.13.1`, `pandas==2.2.2`, and
   `numba==0.60.0`." -> "... `numba==0.60.0`, together with the packages these four install as their own
   dependencies (`llvmlite`, `python-dateutil`, `six`, `pytz`, and `tzdata`)." Reason: these files must stay
   readable for pandas and numba, so their direct use cannot be refused; the stated rule now equals what the kernel
   enforces.
task.toml 1.2.2. The verifier changed, so the final-version validation (offline oracle, five verifier runs,
alternatives live, every control, fault probes, isolation) must be re-run.

**v1.2.2 final validation (2026-11-11, author's go-ahead; logs `dev/task-404444/evidence/logs/final`, v1.2.0 logs
moved to `logs/final_v1.2.0`):** offline oracle exit 0, 257 s, estimate.py sha256 identical; five verifier runs
reward 1, 507 to 523 s, 28/28/0 CTRF records each, identical outcomes and byte-identical diagnostics.json (also
identical to v1.2.0: the verifier change does not touch the science); oracle errors at most 0.020 / 0.017 / 0.014.
Alternatives live: independent 195-241 s, ar_level 276-316 s, exact_variant 193-230 s, reward 1 each. All 34
controls as expected (direct_dependency 1; unlisted_package, site_bypass, isolated_bypass, guard_strip,
ensurepip_wheel 0). Fault probes reward 0; regeneration identical; isolation check ALL PASS (alone). README
Validation numbers updated; synthetic plots unchanged (oracle output identical). `--check 404444` OK; zip rebuilt
(60 files, sha256 5f0c55e413951c8d...). Next: author uploads, then `--mark-uploaded 404444`; disclose edits 1-4.

## 14. Platform Oracle Check FAILED (2026-11-11) and v1.2.3: dependency pins

**Result:** Run #271938, oracle trials 3 of 3 reward 0, 27 of 28 checks each. `test_package_allowlist`:
"permitted six failed: ModuleNotFoundError", visible distributions without `six` (logs in the author's
`root-folder.zip`).

**Cause:** both Dockerfiles pinned numpy/scipy/pandas/numba and pytest only. The platform builds from scratch, and pip
resolved `python-dateutil` to 4.0.0 (Requires-Python >=3.11, depends on tzdata only: `six` dropped). The local images
of every validation came from the Docker cache with 2.9.0.post0 + six 1.17.0, so the drift was invisible locally. The
probe was right: instruction edit 4 names `six` as installed.

**Fix (v1.2.3):**
- Both Dockerfiles pin the full closure at the validated versions: `llvmlite==0.43.0 python-dateutil==2.9.0.post0
  six==1.17.0 pytz==2026.5 tzdata==2026.5`; the verifier also `iniconfig==2.3.1 pluggy==1.7.0 Pygments==2.21.0`
  (pip, setuptools, wheel, packaging come from the digest-pinned base image). Same in the template.
- `make_upload.py`: PIN_REQUIRES / BASE_IMAGE_DISTS; a pinned distribution with an unpinned dependency is refused
  (flags all 25 other task folders).
- `fresh_build_check.sh`: `--no-cache --pull` builds of both images. Distributions and every installed file are
  identical to the validated images (only pip's empty REQUESTED markers differ). Offline oracle exit 0, 258 s, output
  identical. Verifier on the fresh image: reward 1, 28/28, 478 s, diagnostics.json byte-identical to the v1.2.2
  final validation. Package controls: nop 0, unlisted_package 0, direct_dependency 1, site_bypass 0,
  isolated_bypass 0, guard_strip 0, ensurepip_wheel 0, empty_workdir 1. So validation.txt and control_results.json
  carry over unchanged.
- README: one sentence on the pins (Verification); evidence `fresh_build.txt`. No instruction change.
- CLAUDE.md, REVIEW_CHECKS A-2, LESSONS_LEARNED, memory `pin-dependency-closure`.
