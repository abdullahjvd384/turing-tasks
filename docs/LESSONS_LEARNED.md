# Lessons learned: full history behind the CLAUDE.md rules

Verbatim copy of CLAUDE.md as of 2026-10-30, before it was condensed to the current rules only.
Read a section here when you need the reason, the review ID or the failed wording behind a rule.

---

# CLAUDE.md — Turing TB-Science tasks

Each task has its own log in `docs/task-<id>/PROJECT_LOG.md`: read the one of the task you work on; it records every decision, validator message and fix so far.
**Before calling any task ready to upload, go through `docs/REVIEW_CHECKS.md` item by item**: it lists
every check the platform's auto reviewers and the human reviewers run.

**REJECTED / OUTDATED TASKS — DO NOT FOLLOW (author, 2026-10-22):** tasks **#382828**, **#382838** and **#392871** were
never accepted by the platform, even after heavy hardening. Never port, copy or adapt their designs, generators,
estimators, READMEs or instructions for a new task, and never cite them as an example of what works. The review rules
learned from their failures (below) still apply to every task. For verifier code, copy from `tasks/task-393474`
(passed every platform check) or `tasks/task-393534`, not from these three.

## Evidence budget (audit of 2026-10-24, author's request: stop wasting time) — read `docs/EVIDENCE_BUDGET.md`

The 71 approved official tasks ship a ~36-line README (Difficulty / Reference solution / Verification) and a few
scripts + JSON; only 8 ship control files and 2 ship Harbor/trial records. Our Turing rubric (Data Quality v0.9)
removed the README dimensions but still requires an evidence record (controls with verifier output and reward,
calibration, >= 3 exploits), and our rejections add the crux/independent/isolation/identifiability items. So:
**README short (official style, ~40-90 lines); science controls computed once outside the verifier and graded in
the verifier image by replay; live verifier runs only for the oracle and the cheap probes; no local Harbor runs,
no trials; minimal control set (nop, constant, permuted, exploits, isolation probes, one per crux, generic
smoother at two widths, independent comparator).** Author's decision (same day): skip fresh-seed replicates and per-file profile scans by default
(risk noted in the doc).

## Repo convention

Each task lives at `tasks/task-<platform id>/` (e.g. `tasks/task-380007/`) and holds **exactly
the upload contents**: `environment/ tests/ solution/ task.toml instruction.md README.md`.
Generators, calibration, controls and other evidence live in **`dev/task-<id>/`** (provenance/,
evidence/), which is never uploaded. The descriptive slug lives only inside `task.toml`
(`name = "turing/<slug>"` for new tasks; older tasks use `terminal-bench-science/<slug>`).

## task.toml schema pattern (PM announcement, 2026-10-17)

- **New tasks must use the new structure**: copy `docs/TASK_TOML_TEMPLATE.toml`. Name is
  `turing/<kebab-case-name>`; `[metadata]` has `domain`, `category`, `subcategory`,
  `reward_type = "binary"`, `source`, `public_overlap`; `[task]` has `version`;
  `[verifier]` and `[agent]` set `network_mode`.
- **The old structure is REJECTED for every task, in-progress ones included** (script validation
  run #90721 on #382876, 2026-10-17: "this gate accepts only the new structure", despite the PM
  note saying in-progress tasks could keep it). Migrate every task before (re)upload: drop the
  `authors` key and every old `[metadata]` key (`author_*`, `research_advisor`, `referred_by`,
  `tags`, `expert_time_estimate_hours`, `relevant_experience`, `conflicts_of_interest`), rename
  `field → category`, `subfield → subcategory`, add `version`, `reward_type`, `source`,
  `public_overlap` and the four `network_mode`s (reference: `docs/TASK_TOML_TEMPLATE.toml`).
  **Never mix the two**. The common mix (a
  `turing/` name with `field`/`subfield`) is rejected with "task.toml does not match the schema 1.4
  structure: [metadata] category is missing, [metadata] subcategory is missing". Fix: rename
  `field → category` and `subfield → subcategory`, keeping the values.
- **Fixed domain → category values (2nd PM announcement, 2026-10-17; the AR blocks anything
  else).** `domain` is one of `life-sciences`, `physical-sciences`, `earth-sciences`,
  `mathematical-sciences`, `engineering-sciences`; `category` (old: `field`) is one of that
  domain's four categories, listed in `docs/TASK_TOML_TEMPLATE.toml` (ours: `mathematical-sciences`
  / `statistics`). `subcategory` (old: `subfield`) is free text.
- `tools/make_upload.py` refuses a mixed `task.toml` or a domain/category outside the list. The repo rules below (explicit
  `[verifier.environment]` resources, no personal information, timeout 18000) still apply on top
  of the PM's template.

## Platform pipeline (per upload)

upload zip → auto review `qualityChecks` (instruction / tests / environment / security dimensions)
→ oracle check → cheat trial → Pass@1 eval (GPT / Opus / Qwen) → `pass5RewardValidation` →
post-eval auto review (Task Clarity, Test Failure Attribution, Requirement Coverage, ...), which
only runs when both models failed.

## Reviewer rules learned on #381730 (apply to EVERY task)

- **No `authoring/` folder in the upload** (the validator flags it). Put evidence the reviewer
  needs (calibration summary, controls table, run records, blind trials) in the task README.
- **No personal information in `task.toml`**: `authors = []`, and empty `author_name`,
  `author_email`, `author_organization`, `author_profile`, `relevant_experience`.
- **No `__pycache__`/`.pyc`** in the task folder (they embed local paths). Run local Python with
  `PYTHONDONTWRITEBYTECODE=1` and build uploads with a script that excludes caches.
- **Reward path:** Harbor makes `/logs/verifier` world-writable and reads `reward.json` before
  `reward.txt`. Any verifier that runs submitted code must lock the directory and remove planted
  `reward.json`/`reward.txt` before and after pytest (see `dev/shared/verifier_template/test.sh`),
  and the controls must check `reward.json` with Harbor's precedence.
- **Reviewer-facing docs must describe the uploaded version.** Every version bump updates the
  README's Difficulty / Reference solution / Verification and re-runs the controls.
- **Execution contract (review #2 of #381730):** a `[verifier.environment]` section does NOT
  inherit `cpus`/`memory_mb` from `[environment]` in Harbor; set `cpus`, `memory_mb`,
  `storage_mb`, `build_timeout_sec` explicitly there, equal to `[environment]`. In
  `instruction.md` state the per-run time limit, what is reset between runs (working dir, caches
  such as Numba) and the size range of the hidden inputs relative to the dev data. **Always**
  state **every cap of `[verifier.environment]`** (`cpus`, `memory_mb`, **`storage_mb`**, `gpus`;
  exact numbers) as limits of each run, in the sentence that gives the time limit, framed as a
  requirement (Evaluation framing, see below): "Each run, one per additional dataset, must finish
  within 600 seconds wall-clock using at most 2 CPUs, 4096 MB of memory and 10240 MB of disk
  storage." Omitting CPUs/memory failed the *blocking* Execution contract check on
  #381775 (2026-10-15); omitting `storage_mb = 10240` failed it again on #382876 (2026-10-17).
  `make_upload.py` checks every key, and refuses unknown keys there.
- **`test.sh` exit codes:** reward 1 only for pytest exit 0, reward 0 only for exit 1; any other
  status is a verifier fault: write no reward and exit non-zero.
- **Output contract types:** check JSON types (numbers are int/float, not bool or str; exact
  list shapes) before any `np.asarray(..., float)` coercion; add a control that submits correct
  values as strings (must score 0).
- **Quantify vague conventions:** words like "smooth", "small", "occasional" get a number
  measured from the generator (e.g. "can change by up to about 2x within an hour").
- **State the tolerances** in the instruction (they must equal the test constants; `make_upload.py` refuses a `TOL_*` constant the instruction never states).
- **Pin base images by digest** (`FROM python:3.11-slim@sha256:...`), using the digest the local
  runs actually used.
- **Writing-quality checks 5 and 7:** every data file named in `instruction.md` must also appear
  with its absolute path at least once (e.g. `/root/data/dataset_1/events.csv`); math (equations,
  inequalities, symbols) as `$ ... $` with a space inside each `$`, display math with `$$` on
  separate lines; only paths, names, commands and literal code stay as code spans.
  **Every code-like token goes in backticks, and the sandbox sentence names exact APIs** (Writing quality 7
  FAIL on #393540, 2026-10-21, although the identifiers were backticked: the judge reads plain text and
  objected to generic words for API names). Use "`socket()` fails with the permission error `EACCES`
  (`PermissionError` in Python) for every address family other than the local `AF_UNIX` and `AF_NETLINK`,
  and so do `io_uring_setup()` and every 32-bit system call (`i386`)." `make_upload.py` refuses loose
  code-like tokens and a socket rule without `socket()`.
- **Ship the evidence the README cites** in `solution/evidence/` (sanitised copies; agents never
  see `solution/`), never as claims without records.

## Reviewer rules learned from the auto review of 2026-10-11 (failed 4.2: apply to EVERY task)

- **No scenario repetition (Writing quality check 1, #382828 Task Data Validation 2026-10-19).** A sentence that
  restates the objective or another sentence ("Each involves a plant nursery whose irrigation supply carried a
  waterborne pathogen"; "Every plant that was reported diseased was infected while in the nursery" next to "No plant
  was infected outside the nursery") fails as removable. State each scenario fact once, where the contract needs it.
  `make_upload.py` refuses "Each ... involves" sentences.
- **No padding in instruction.md.**
  - Do not list every file path. Give one inline absolute example per basename
    ("`events.csv` (for example `/root/data/dataset_1/events.csv`)").
  - No sentence that narrates or compares with the agent's environment ("parity narration").
    The grading CPUs/memory are **not** parity narration when stated as per-run limits next to
    the time limit; they are required (see Execution contract above and the 2026-10-15 rules).
- **Crux survives baselines.** No control that omits the crux, including *combinations* of two
  mistakes whose biases cancel, may pass the real hidden sets. Never ship an "informational"
  crux-free control that passed. Strengthen the science instead.
- **Tolerance rationale must be arithmetically exact.** Write one rule that reproduces every
  tolerance constant, numbers included, and re-check it after every recalibration.

## Reviewer rules learned from the auto review of 2026-10-15 (#381775 failed 4.3: apply to EVERY task)

- **Execution contract:** the instruction must state the grading CPUs and memory (see above).
- **Isolation of executed code (Reference-Object Anti-Cheat):** the verifier must not talk to the
  submitted program through pipes and must ignore the output of any run that does not exit 0.
  Run it with `stdin`/`stdout` = `DEVNULL` and stderr to a file in a root-only directory, and use
  the output only if `returncode == 0` (copy `_run` from `tasks/task-381775/tests/test_state.py`).
  The instruction says "The program must exit with status 0 on each run." (the older "A run counts
  only if ..." fails Evaluation framing), and a control
  `crash_after_output` (correct answer written, then an uncaught exception) must score 0.
- `python tools/make_upload.py <id>` enforces both and refuses the zip otherwise. Always build
  uploads with it.

## Script-validation rules learned on 2026-10-16 (#381775 qualityChecks run #83484: apply to EVERY task)

**No file under `environment/` may be named like grader truth** (run #140159 on #393490, 2026-10-23: `environment/data/dataset_1/target.json` failed; renamed `query.json`): avoid target / truth / answer / expected / label / gold / solution / reference / ground in agent-input file names; `make_upload.py` refuses them.
The static validator matches text literally (`docs/REVIEW_CHECKS.md` section 0; enforced by
`tools/make_upload.py`): `solution/` holds only `solve.sh` and code/data files (evidence as `.txt`,
never `.md`); each Dockerfile `pip install` is its own `RUN` line of `name==x.y.z` pins (no
`-r requirements.txt`, no `&&`); `tests/Dockerfile` has `RUN pip install pytest==8.4.1
pytest-json-ctrf==0.3.5`; `test.sh` writes `--ctrf /logs/verifier/ctrf.json` and
`echo 0/1 > /logs/verifier/reward.txt` with literal paths.

## Reviewer rules learned from the post-eval review of 2026-10-15 (#381775 Task Clarity 4.5: apply to EVERY task)

- **Identifiability (Task Clarity check 4).** Hiding the *form* of an object is allowed; leaving
  it *unrestricted* is not. The reviewer constructs two members of the stated class (e.g. a point
  mass vs. the same plus $ 10^{-6} $ mass at $ 10^5 $) that the data cannot separate but whose
  scored values differ by more than the tolerance. For every "form not given" object, disclose a
  quantitative restriction (moment, tail/support, floor/ceiling) that all generated sets satisfy
  with margin and that is loose enough to reveal nothing about the form; attack the stated class
  yourself before upload; write an **Identifiability** paragraph in the README with the numbers
  and shipped evidence (template: `tasks/task-381775/README.md`, `solution/evidence/g_bounds.md`).
  `tools/make_upload.py` refuses a README without it. See `docs/REVIEW_CHECKS.md` D1.

## Reviewer rules learned from L2 review #459733 of #381730 (2026-10-17, rejected: apply to EVERY task)

A rejection costs the author fines and credibility. **When a review flags one task, audit every
other task for the same defect immediately** (#381730 was rejected for defects already fixed on
#381775 but never back-ported).
- **Verifier isolation** (details: `docs/REVIEW_CHECKS.md` C1): no pipes; output counts only on exit 0;
  `Popen(start_new_session=True)` + `os.killpg` + kill every runner process on every path; one
  outer `finally` that deletes every runner-owned file **anywhere** (not just the workdir: files
  written directly under `/tmp` must go too) and its SysV IPC objects, before and after each run.
  Runner account: no home, fixed uid 59999. Reference: `dev/shared/verifier_template/test_state.py`.
- **Instruction reset sentence must be literally true on every exit path** (A6.8): no vague "nothing
  is kept between runs"; state what is stopped and deleted.
- **Prove it**: the exit-path probe (`tasks/task-380007/solution/evidence/isolation_check.py`) and a
  `state_carry` control (expected 1) plus `crash_after_output` (expected 0).
- `tools/make_upload.py` enforces all of this; build every zip with it.
- **Every grading condition in the instruction needs code in `tests/`** (auto review of #381730,
  2026-10-17, Correctness/Coverage FAIL: "requires the program to run without network access, but
  tests/test_state.py launches it without disabling network or testing that it works offline").
  The reviewer reads `tests/`, not `task.toml`. Offline: **Harbor's verifier container can have
  internet despite `network_mode = "no-network"`**, so never abort on network (it zeroed the
  oracle); launch every program with `preexec_fn=_disable_network` (seccomp: IPv4/IPv6 sockets
  refused) and check with `test_graded_offline` (reference: `dev/shared/verifier_template/test_state.py`). Before upload, map each "must / only / without /
  read-only / unprivileged / limit / reset" sentence to the enforcing line (`REVIEW_CHECKS.md` C2.3).
- **#382876 was rejected the same day (L2 review #459298) for exactly these defects plus the
  script-validation ones**: its zip was built before the rules existed and never re-checked.
  **At the start of every session and after adding any rule, run
  `python tools/make_upload.py --check all`** (audits every task, writes no zip) and port each
  refusal to the affected task before it is (re)uploaded. A zip in `uploads/` is stale the moment
  a rule is added: rebuild it, never upload an old one.

- **L2 review 496581 of #381774 (2026-10-27, rejected, score 2): the platform held the ORIGINAL 2026-10-08 upload.**
  The folder had been ported to every rule on 2026-10-17 (`_run` without pipes, process-group kill, exit-0 rule), but a
  completed task is re-uploaded only on a rework request, so the L2 judges graded the 10-08 copy: Reference-Object
  Anti-Cheat and the **Runtime gate** FAIL on the same code (`subprocess.run(capture_output=True, timeout=...)`: "on
  timeout, subprocess.run kills the direct process and can then wait without a deadline for an inherited pipe held
  open by a detached child, ... agent-written code can hang the verifier indefinitely"), plus Writing quality check 1
  for a pointer-back sentence ("The data can also contain occasional price jumps": repetition of "together with
  occasional price jumps"; the folder's "the price jumps described above" is the same padding and is now refused by
  `make_upload.py`). Two process lessons: (1) a port that is not uploaded protects nothing: when a rule changes, every
  task whose platform copy breaks it needs a REWORK REQUEST, not just a folder fix, and the register (above) is what
  tells you which copies those are (this one had no register entry either: reconstructed from commit 0042cf9 with
  `git archive`); (2) the rework rebuilt the task to the 2026-10-27 rules in one pass (Popen/DEVNULL `_run`, root-only
  reward dir, NET_PROBE exit 0, ALLOWLIST_GUARD, exact-decimal contract, data dir outside the workdir, variant-12
  sentence, framing rewrite, five new controls), which is what every rework must do: `--check <id>` clean, controls
  re-graded, then upload and `--mark-uploaded`.
- **L2 review of #382876 (2026-10-20, rejected, score 2): stale zip again.** The reviewer graded a zip built
  2026-10-17, one day before the duplicate-key fix reached the folder (`{"median":5,"q95":10,"q95":10}` passed
  the two-key contract). `make_upload.py` now lists **every** refusal per task (it used to stop at the first,
  hiding the rest) and `--check` flags `ZIP STALE` when a zip differs from its folder. Upload only a zip you
  just built, after `--check <id>` shows neither REFUSED nor ZIP STALE. A "similarity_check.py timed out"
  Similarity failure is a platform-tool timeout, not a task defect: report it and ask for a re-run.

- **Package allowlist must be enforced** (#392871 post-eval Requirement Coverage FAIL, 2026-10-19: the
  verifier image has pytest, so "use only the standard library and numpy/scipy/pandas/numba" was violable
  undetected). Every launched program gets `ALLOWLIST_GUARD` (sitecustomize via `PYTHONPATH`), probed by
  `test_package_allowlist`; controls `unlisted_package`/`direct_dependency` expected 0. Copy from
  `tasks/task-393474/tests/test_state.py` (not from #392871, which was rejected); `make_upload.py` refuses without
  it (`docs/REVIEW_CHECKS.md` D3).

## L2 review of #392762 (2026-10-20, rejected, score 2: Security hard gate `no-opaque-executable`)

- **The security sweep scans the eval runs' collected artifacts too**, not only the zip. It flagged
  `task_eval/model_2/artifacts/root/estimator/__pycache__/estimate.cpython-311.pyc`: the model imported its own
  `estimate.py`, CPython cached the bytecode next to it, and Harbor collected `/root/estimator`. Numba
  `cache=True` would leave `.nbi`/`.nbc` binaries the same way. **Every `environment/Dockerfile` sets
  `ENV PYTHONDONTWRITEBYTECODE=1` and `ENV NUMBA_CACHE_DIR=/tmp/numba_cache`** (outside every artifact
  source); `make_upload.py` refuses otherwise (all 18 tasks fixed 2026-10-20). Proof script:
  `dev/shared/pyc_probe.sh`. Never let the image, `solve.sh` or a cache put a binary into an artifact directory.
- **Second layer (L2 review 476257 of #381775, 2026-10-21, same hard gate; seven `.pyc` in two models'
  `/root/estimator/__pycache__`):** `PYTHONDONTWRITEBYTECODE` alone is bypassed by `sys.dont_write_bytecode =
  False`, `python -m compileall` and `py_compile`. Every `environment/Dockerfile` also sets
  **`ENV PYTHONPYCACHEPREFIX=/tmp/pycache`**, which sends every bytecode write to `/tmp` (all 18 tasks;
  `make_upload.py` refuses otherwise). Proof: `dev/shared/pyc_probe2.sh <task dir>` must list only source files.
- **That review graded the zip uploaded on 2026-10-15**: its other three findings (old `task.toml`, storage cap
  missing, "nothing is retained between runs") were already fixed in the folder on 10-17 but never re-uploaded,
  because a completed task can only be re-uploaded on a rework request. **When a rework request arrives, rebuild
  from the CURRENT folder after `--check <id>` is clean; every rule added since the last upload applies.**
- `artifacts` entries could also take `exclude` patterns in Harbor 0.24
  (`{ source = "/root/estimator", exclude = ["__pycache__", "*.pyc"] }`), but the platform's schema-1.4 gate has
  only ever seen the string form: don't use it until the platform confirms it.

## Task Data Validation AR of #393445 (2026-10-20, Execution contract + Coverage FAIL: apply to EVERY task)

- **"Empty working directory" must be literally true.** `_run` created `work/data` with the inputs and then
  launched the program with `cwd=work`. Put the `--data-dir` in its own root-owned, read-only directory
  outside the working directory (`tasks/task-393445/tests/test_state.py`, `_run`), and keep a control
  `empty_workdir` (exits 3 if `os.listdir(cwd)` is non-empty; expected 1).
- **Range checks on the exact written number.** `json.loads` turns `-1e-324` into `-0.0`, which passed
  `A >= 0`; `1.0000000000000001` becomes `1.0`. Parse the output with `parse_float=decimal.Decimal` and
  check signs/bounds on those exact values before converting (`_contract` in task-393445); control
  `negative_zero` expected 0. `make_upload.py` refuses both defects (flags #382838, #392871, #393406, #393413:
  port before any re-upload).

## Evaluation framing (#393540 Task Data Validation AR 2026-10-21, FAIL 4.7: apply to EVERY task)

- **The instruction states requirements on the program, never the evaluation.** Failed sentences:
  "Evaluation uses six hidden datasets ...", "Each hidden dataset contains ...", "Every run (one per hidden
  dataset) has a 600-second limit ...", "During grading, creating any socket ...", "After each run ...",
  "A run counts only if the program exits with status 0", "Scoring compares ...", "The tolerances are ...".
  Accepted form (reviewer's own rewrites): "The program must handle six additional datasets from the same
  family ...", "Each additional dataset contains ...", "Each run, one per additional dataset, must finish
  within 600 seconds wall-clock using at most 2 CPUs, ...", "In every run, creating any socket ... fails",
  "The program must not rely on processes or files persisting between runs: after each run ...",
  "The program must exit with status 0 on each run.", "Absolute error must not exceed 0.12 for ...", "All of
  these bounds must hold on every additional dataset." No "hidden", "grading", "scoring", "evaluation",
  "verifier", "tolerance", "partial credit" in instruction.md: `make_upload.py` refuses them (on 2026-10-21
  it flags EVERY task except #393540; reframe each before its next upload). Each rewrite of the author's
  text is a disclosed AI-assisted change: list it in the task's PROJECT_LOG.
- **The all-or-nothing structure must be stated, as a REQUIREMENT** (three ARs of #393540 on 2026-10-21,
  each FAIL 4.7, alternating between two dimensions):
  1. "...; there is no partial credit." -> Evaluation framing FAIL (grading mechanics);
  2. "All of these bounds must hold on every additional dataset." -> Output contract check 10 FAIL ("does
     not state a binary outcome; the binary reward appears only in task.toml and tests/test.sh");
  3. "..., and the outcome is binary: meeting only some of them is a failure." -> Evaluation framing FAIL
     ("frames the all-bounds requirement as a binary outcome").
  **Use exactly the framing judge's own rewrite:** "Every additional dataset must satisfy every listed bound;
  satisfying only some bounds is insufficient." Never "outcome", "binary", "failure", "pass or fail",
  "partial credit". `make_upload.py` requires the "only some ... is insufficient" clause for
  `reward_type = "binary"` and refuses the three failed phrasings (self-tested on 2026-10-21).
  4. **That sentence alone then FAILED check 10 on #392762** (Task Data Validation AR 2026-10-21, 4.7: "says
     every additional dataset must meet every bound, but does not state that the outcome is binary"), while
     framing passed. The judge wants the all-or-nothing nature NAMED, not implied by "every". **Use:** "Every
     listed bound must hold on every additional dataset; this is an all-or-nothing requirement, and satisfying
     only some bounds is insufficient." (a property of the requirement; no grading word). `make_upload.py`
     now requires both "all-or-nothing requirement" and the "only some ... insufficient" clause.
  5. **"all-or-nothing" then FAILED Evaluation framing on #392762** (next AR, 4.7: "'all-or-nothing' frames the
     requirement as pass/fail mechanics"; its suggested rewrite was variant 4, which had failed check 10). The two
     judges pull in opposite directions; satisfy both literally: keep the framing judge's clause and state the
     binary rule as plain logic about the requirement. **Use:** "Every listed bound must hold on every additional
     dataset; satisfying only some bounds is insufficient, and a single violated bound on any one dataset leaves
     the requirement unmet." `make_upload.py` requires the "only some ... insufficient" and "single violated bound
     ... unmet" clauses and refuses "all-or-nothing".
  6. **Variant 5 then FAILED check 10 on #393474** (AR 2026-10-21, 4.7, framing PASS: "agent-visible text does not
     state that the scoring outcome is binary"). **ROOT CAUSE:** check 10 is the Data Quality rubric item "Pass/fail
     structure stated: the text tells the agent that the outcome is binary and at what unit 'all requirements met'
     is evaluated (e.g. 'solved only if all 34 instances pass')" (`docs/resources/[Terminal-Bench-Science] Data
     Quality.docx`). Variants 1-5 described a REQUIREMENT and never the TASK's two-valued result; the words that
     made check 10 pass ("binary", "all-or-nothing") are grading vocabulary for the framing judge. **Use the
     rubric's own form (the only sentence allowed now):** "The task is solved only if every listed bound holds on
     each of the six additional datasets, and it is not solved otherwise; satisfying only some bounds is
     insufficient." `make_upload.py` requires "task is solved only if ... each/every/all ... datasets", "not solved
     otherwise" and the "only some ... insufficient" clause, refuses "binary", "outcome(s)", "all-or-nothing", "is a
     failure", "pass or fail", "partial credit" (self-tested: all six earlier variants refused, this one OK).
     **Lesson: when two judges conflict, read the rubric item the failing judge cites and copy its own example's
     form; never iterate on a judge's ad-hoc rewrite.** Every other task is flagged until it carries the sentence.
  7. **Variant 6 then FAILED Evaluation framing on #393490** (Task Data Validation AR 2026-10-21, 4.7, check 10 PASS:
     "'The task is solved only if ..., and it is not solved otherwise' presents the all-datasets requirement as a
     pass/fail rule"), although the identical sentence had passed both judges on #393474 the same day: the judges are
     not deterministic at this boundary. The trigger is the verdict dichotomy ("solved ... not solved otherwise").
     **Use (variant 7, preferred):** "Solving this task requires every listed bound to hold on each of the six
     additional datasets; satisfying only some bounds, or satisfying them on only some of the datasets, is
     insufficient." It keeps the rubric's unit and the no-partial-credit clause as a REQUIREMENT, with no
     "otherwise". Variant 7 then passed both judges twice on #393490 but FAILED check 10 on #393492 (2026-10-22).
  8. **#393540 REJECTED at L2 review 485068 (2026-10-22, score 2) on check 10 alone**, with variant 3 ("Every
     additional dataset must satisfy every listed bound; satisfying only some bounds is insufficient."), a sentence
     that had PASSED check 10 in its own AR the day before. **The L2 review re-runs the QD judges on the uploaded
     copy; a sentence that passed once can fail there.** Ledger: every check-10 FAIL (v3 x2, v5, v7) is a sentence
     that never names the TASK's two end states; every sentence that names them passed check 10. Variant 8 (superseded the
     same day by item 9, variant 9): "Solving this task requires every listed bound to hold on each of the six additional
     datasets; satisfying only some bounds, or satisfying them on only some of the datasets, is insufficient and
     leaves the task unsolved rather than partly solved." Record each new AR verdict in the ledger in `make_upload.py`.
  9. **Variant 6 then FAILED Writing quality check 1 on #393545** (Task Data Validation AR 2026-10-22, 4.7; check 10
     and Evaluation framing both PASS): "Its latter two clauses repeat the first without adding a condition" (padding).
     Every variant 3-8 carries such restating clauses ("insufficient", "unmet", "not solved otherwise", "unsolved
     rather than partly solved"; v8 has two). Variant 9 (the rubric example's own form and nothing more): "The task
     is solved only if every listed bound holds on each of the six additional datasets." `make_upload.py` refuses
     v3-v8 (self-tested).
  10. **Variant 9 then FAILED check 10 on #393545** (Task Data Validation ARs 2026-10-23: "does not state a binary
     outcome"); variant 10 ("exactly two possible results, solved and unsolved") and variant 11 ("no intermediate
     result between solved and unsolved") each FAILED Evaluation framing. **Variant 12, the framing judge's own
     rewrite, PASSED every dimension (#393545 AR 2026-10-23) and is the form to use:** "The deliverable must meet
     every listed bound on each of the six additional datasets; meeting only some bounds does not satisfy the task."
     (a requirement on the deliverable plus the consequence for the task; no verdict words). `make_upload.py` accepts
     v9 / v11 / v12 and recommends v12; its ledger comment holds every verdict.
  11. **#393474 REJECTED at L2 review 496983 (2026-10-27, score 2) on Writing quality check 1 alone**: its platform
     copy (uploaded 2026-10-21, 14:43) still carried variant 6, the sentence #393545's AR had failed as padding the next
     day ("its first clause specifies the required unit of success, but the rest repeats that clause without adding
     precision"). `--check` had refused the FOLDER since 10-22, but the copy was never registered with
     `--mark-uploaded`, so no PLATFORM COPY AT RISK fired and no rework was requested. Fixed with variant 12 and the
     root-only reward directory; every zip now needs a register status (next bullet). The judge classified the
     tool / library / socket sentences as contract, not narration, and noted (not failed) that the opening paragraph
     describes the inputs while the objective comes later.
  12. **Variant 12 then FAILED check 10 on #393474** (Task Data Validation AR 2026-10-27, 4.3: "does not state that the
     outcome is binary"), after passing on #393545 and in later ARs of #393490 / #394683. Ledger across all verdicts:
     every check-10 FAIL (v3, v5, v7, v9, v12) is a sentence that never says "solved"; every framing FAIL names a verdict
     dichotomy; every check-1 FAIL has a clause without a new condition. **Use variant 13** (both cues, no dichotomy):
     "The task is solved only if the deliverable meets every listed bound on each of the six additional datasets;
     meeting only some bounds does not satisfy the task." `make_upload.py` accepts v9/v11/v12/v13, recommends v13.
     These judges are not deterministic; the ledger, not any single verdict, decides the sentence.
  13. **Variant 13 then FAILED Evaluation framing on #393448** (Task Data Validation AR 2026-11-11, 4.7; every other
     dimension PASS, Output contract included): "frames the all-bounds requirement as a condition for solving the
     task", after passing framing on #404404 and #404510. Fixed with the judge's own rewrite, variant 14: "The
     deliverable must meet every listed bound on each of the six additional datasets, not just a subset of those
     bounds." (`make_upload.py` accepts it). Audit: 16 other tasks carry variant 13 (381774, 381775, 392739, 392762,
     392869, 393474, 393492, 393534, 393540, 394683, 404404, 404444, 404460, 404488, 404499, 404510); left unchanged
     (their ARs passed framing; author to decide). Rule of thumb: when a judge flags this sentence, use its rewrite.
  14. **Writing quality check 6 then FAILED on #393448 v1.0.1** (AR 2026-11-11, framing now PASS): "they are
     independent of every call" for hawk events that themselves start seet calls has two readings. Same family as
     #381730's "independent of event arrivals": state the direction ("the event times are exogenous: no call
     influences them") and list exactly what something is independent of, never "everything else". The
     `make_upload.py` rule now covers "independent of every / all call(s) / event(s)".
  15. **Coverage input domain then FAILED on #393448 v1.0.2** (AR 2026-11-11; every instruction dimension PASS):
     every dataset drew a seet call's caller and its label independently from the same probabilities, the
     instruction left the caller law free, and the oracle used the label for the caller. Three ARs in a row each
     found ONE new item; the fix is a complete pass, not the flagged item alone: a relation ledger
     (`dev/task-<id>/invariant_ledger.txt`, every relation the generator fixes with the sentence that states it),
     the parameter scan `dev/shared/invariant_audit.py`, and a `make_upload.py` refusal without the ledger.
     #393448 v1.0.3 also states the one label law for opening calls and relays, the sun-time base of the event
     factor and that no call occurs (not only none is logged) outside civil twilight.
  16. **Runtime gate then FAILED on #393448 v1.0.3** (AR 2026-11-11, tests Coverage): "_run checks elapsed time only
     after proc.wait(timeout=0.5) raises: a run finishing at 600.2 s can be graded". The template had been fixed for
     #404488 the day before (cf23cf6: exit after the limit refused, final limits check, isolation late_exit /
     late_disk), AFTER #393448 copied it: always diff a task's verifier against the current template before the
     final validation. `make_upload.py` now refuses the old loop (16 other folders or platform copies carry it:
     audit only, ported by their own sessions / the author). A bulk patch of other tasks' folders was reverted the
     same hour: another session was editing #393445.
- **Track the copy the platform holds** (root cause of the #393540 rejection: its zip was uploaded 2026-10-21 08:12,
  the rule changed six hours later, and `--check` flagged only the FOLDER, buried among a dozen refused tasks).
  **Right after every upload run `python tools/make_upload.py --mark-uploaded <id>`**; it stores the exact zip in
  `uploads/submitted/`. Every `--check` re-applies the CURRENT rules to each stored copy and ends with a
  **PLATFORM COPY AT RISK** block (exit 1). When it appears: fix the folder the same day, rebuild, and ask the platform
  for a rework before the L2 review grades the old copy. Register the copies of every task now on the platform.
  **Every zip in `uploads/` must have a register status** (L2 rejection 496983 of #393474, 2026-10-27: 21 of the 24
  zips had none, so the at-risk audit covered three tasks). `--check` ends with an **UPLOAD STATUS UNKNOWN** block
  (exit 1) for each `uploads/task-<id>.zip` without one; resolve each with `--mark-uploaded <id> --on YYYY-MM-DD`
  (seeds the copy uploaded that day; the zip as it is now, stale or not) or `--mark-not-uploaded <id>`. Never leave
  a zip in that block: an unknown status is an unaudited platform copy.
- **Reward directory must be ROOT-ONLY while submitted code can run** (#393490 Task Data Validation AR 2026-10-21,
  Reference-Object Anti-Cheat Isolation FAIL 4.7: "the reward directory is set to 0755, not root-only, both in
  test.sh and test_state.py ... fails the stated pre-execution reward-directory requirement"). `test.sh`:
  `chmod 0700 /logs/verifier` before pytest; after pytest kill every runner process, delete the reward paths,
  `chmod 0755` (Harbor must still read the reward from the host side), then write the reward. `_lock_reward_dir`:
  `os.chmod(logs, 0o700)` and assert owner root + mode 0700. Reference: `tasks/task-393534/tests/`. `make_upload.py`
  refuses otherwise; EVERY task except #393490 is flagged (2026-10-21): port before its next upload.
- **The README must state the tolerances the uploaded tests apply** (#393490 Task Data Validation AR 2026-10-22,
  Correctness/Coverage "Threshold rationale" FAIL 4.7: the Verification bullets still said 0.06/0.08 from v1 while
  the tests used 0.08/0.10; only the calibration paragraph had been updated). On every recalibration or version bump,
  grep the README, the test docstrings and the evidence for the OLD numbers. `make_upload.py` now refuses a README code
  span `... <= x` whose x is not a `TOL_*` constant, a README that never states a constant, and placeholders
  (`*_RULE`, `*_SENTENCE`, ...) in any shipped `.py`/`.sh`/`task.toml`, not only in README/instruction (the same
  release had an unfilled `TOLERANCE_RULE` in the test module docstring).
- **Before every upload, re-read the instruction against EVERY dimension, not only the one that failed**:
  a rewrite for one check can break another (framing fix -> output-contract fail). Run `--check <id>` after
  each edit; it encodes both.

## Task Data Validation AR of #393490 (2026-10-25, FAIL 4.3: apply to EVERY task)

- **Writing quality check 7: a `$$` display block needs a blank line before and after it** ("the $$ block lacks the
  required blank lines around it"). `make_upload.py` refuses otherwise.
- **Input-domain coverage (Correctness check 2): state every invariant that holds in ALL datasets and that a solver
  could hard-code** ("instruction does not require q_start_nm < q_end_nm, but all graded instances have that ordering,
  and the oracle assumes upward passage"). Before upload, list each input field and each property constant across the
  generated datasets (orderings, fixed constants such as frame interval or kT, which entry is larger) and either vary
  it in the hidden data with an oracle that handles it, or state it as a fact in the instruction. Not lintable: check
  it by reading the generator next to the instruction.

## Task Data Validation AR of #394683 (2026-10-27, FAIL 4.7, Author-chosen items check 2: apply to EVERY task)

- **State the joint law of every random driver.** "A continuous-time Markov chain ... and Brownian motion ... is
  superimposed" failed the hard gate "constants and assumptions traced": the instruction never said the Brownian driver is
  independent of the hidden state, which the oracle's uncoupled generator and the truth assume. For every model with two or
  more random components (hidden chain, noise, measurement error, initial state), write the independence (or the
  dependence) explicitly, as a fact: "$ W $ is a standard Brownian motion independent of the state process $ S $."

## Task Data Validation AR of #394683 v1.0.0 and #392708 (2026-10-31 / 2026-11-01, FAIL 4.7, tests Coverage: apply to EVERY task)

- **Every per-run resource cap the instruction states is enforced by code in `tests/`, not only by the container.**
  "Each run ... must finish within 900 seconds wall-clock using at most 2 CPUs, 4096 MB of memory and 10240 MB of disk
  storage" failed "requirement to verifier": `_run` enforced only the wall-clock limit ("A solver could use more than 2
  CPUs and still score 1"); the `[verifier.environment]` caps were not accepted as enforcement. Fix (now in
  `dev/shared/verifier_template/test_state.py`): `_sandbox` preexec (pin to `CPU_LIMIT` CPUs, hard `RLIMIT_FSIZE`,
  `oom_score_adj` 1000, network filter), the `_Limits` watchdog inside `_run` (CPU time per 5-s window <= 2 x 5 s + 0.5 s
  counted only while a process is observed; PSS of all runner processes via a helper run as the runner; runner-owned bytes
  in every writable directory plus deleted-open files), `test_run_limits`, and limit paths in `isolation_check.py`
  (cpu_widen / cpu_pinned / memory / disk / disk_deleted, limits lowered to 200 / 100 MB, run without `--cpus`). The earlier
  uploads that passed every check (#393534, #393492, #392739, #393474) carry the same gap. Since 2026-11-01
  `make_upload.py` refuses a task whose instruction states the caps but whose `tests/test_state.py` lacks `_sandbox`
  (affinity + `RLIMIT_FSIZE`), `preexec_fn=_sandbox`, `_Limits` / `limits.check()` and `test_run_limits`; copy the block
  from the template and keep `prctl(PR_SET_DUMPABLE, 1)` before the `oom_score_adj` write (else `test_run_limits` exits 3).

## Scientific validity "Baselines" (#393474 Task Data Validation AR 2026-10-27, FAIL 4.3: apply to EVERY task)

- **The README must never describe a graded instance that was replaced or re-specified after an estimator result**, under
  ANY justification. Two ARs of #393474 on 2026-10-27 failed criterion 7 on two framings: "the reference was biased on it, so
  the kernel was changed" and "both correct estimators failed the identifiability check, so the set was re-specified" ("selecting
  a graded instance by reference success is expressly disallowed"). Rules: (1) the README documents the SHIPPED suite's
  evidence (calibration on fresh replicates, controls, identifiability bounds, regeneration, isolation); development
  iterations belong in `docs/task-<id>/PROJECT_LOG.md`; (2) validate a design BEFORE fixing the suite: run both correct
  estimators on several realisations per specification and choose the specification (not the realisation) from that
  evidence, then generate the shipped files from pre-registered seeds and keep them; (3) a comparator that reuses the
  reference's data / imputation / excitation code and differs only in one model component is independent only in that
  component: say so in the README, and do not use its agreement with the reference as proof of non-identifiability.
  On #393474 the author chose (2026-10-27) to keep the tested data and drop the history from the README; the open risk
  (one in-class realisation, seed 7415 with c = 12, gamma = 0.7, 13 % outages, defeats both estimators by rho -0.10) is in
  its PROJECT_LOG section 8, with the diagnostics (`realised_branching.py`, `outage_exposure.py`, `draft_diag_fits.py`).

## L2 review of #393448 (2026-10-30, rejected, score 4.73, Scientific validity 1: apply to EVERY task)

Feedback: "fix reward handling so a protected zero remains available on every verifier failure path, and shorten
the canonical task name to comply with the naming rule. Correct the README's claim about correlation beyond the
kernel support, document the outage approximation, and add scientific references, generation details and a
justified expert-time estimate. Supply the second defensible alternative and final-version validation, including
repeated hidden-run intermediates and an explicitly recorded offline oracle run." Every other dimension passed.
Root cause: the README was written to our repo budget, not to the platform's own documents. The reviewer applies
`docs/resources/TB Science Trainer guidelines v2.docx` ("three words at most"; "record an offline oracle run ...
note in the README's Verification section") and `[Terminal-Bench-Science] Data Quality.docx` checks 19 (five
oracle passes), 25 (**Positive variants: at least two** defensible correct artifacts that differ from the oracle;
**Deterministic: five verifier runs** on the identical oracle artifact with identical rewards **and intermediate
values**), 27 (synthetic generation documented: forward model, parameters, noise, every confound) and 28
(reproducibility sweeps), plus Estimate consistency (expert time). Rules (all checked by `make_upload.py`):
- **Protected zero** (supersedes "no reward on a verifier fault" from #381730): `reward.txt = 0` written by root
  before pytest and in `_lock_reward_dir`, an `EXIT` trap rewriting it, pytest in the background under `timeout`
  (so a stop signal reaches the trap), reward 0 for every pytest status but 0 (status other than 0/1 also exits
  non-zero). Template `tasks/task-393448/tests/test.sh`; fault probes in `dev/task-393448/evidence/final_validation.sh`.
- `[task].name`: three words at most.
- README: expert time with a breakdown; external references; generation details; offline oracle run; five verifier
  runs with `diagnostics.json` compared; two correct alternatives scoring 1; everything on the FINAL code (a control
  graded before a later code fix does not count).
- Every approximation of the reference is stated with its measured size (#393448: outage alarms not imputed; the
  generator's parent labels bound it at 0.1-0.4 % of recorded alarms, <= 0.004 in a fraction). A variant without the
  approximation is a good second alternative.
- No physical claim the model contradicts. "Correlation beyond the 600-s kernel support can only come from the
  level" is false for a Hawkes process: the covariance density contains every convolution power of the kernel.

## Lesson from #392739 (2026-10-18, GPT-6 solved it): test strong GENERIC estimators, not only textbook mistakes

- One pass5 failure of a sibling task is not proof of robustness (each model gets one attempt).
- GPT-6 beat a "hidden persistent shared level" design with a **nonparametric pooled smoother** (2-min
  bins, Gaussian smoothing, ridge prior, EM-style alternation) plus "safe windows" after opens/outages.
  Any latent-level crux whose time scale is well separated from the excitation (guaranteed by a stated
  correlation bound) is beatable this way.
- **Every task in this family must include GPT's smoother as a negative control** (copy in
  `dev/task-393474/evidence/smoother_core.py`, file and column names adapted), run at several smoothing widths; the design is accepted
  only if it fails at every width while the reference passes. Never ship a design that only defeats
  block / per-channel / fixed-effect baselines.

- **Threshold rationale (#392739 AR 2026-10-18):** the README's real-verifier controls must include a
  structurally independent correct method (different model class, not a re-discretisation of the
  reference) that scores 1, plus its calibration; a comparator shown only in calibration fails check 6.

## Finite-sample identifiability of every hidden file (#392871 Test Accuracy FAIL x2, 2026-10-19: apply to EVERY task)

Two post-eval reviews failed Test Accuracy on the same defect: hidden_6 (no day effects) let fits that are
almost as likely as the best one (inside the joint 95% likelihood region, 2-df threshold 3.0 used by the
reviewer) have median errors 0.21–0.55 against a 0.20 tolerance. The evidence was our own shipped
`profile_ridge_hidden_6.jsonl`; a roster model then missed that file by 0.002 d and the reviewer read the
near-miss as "the gate rejects defensible fits". Rules:
- **Every hidden file must determine each scored quantity well inside its tolerance.** Before upload, run a
  profile-likelihood scan *of the scored quantity itself* on every hidden file (fix the quantile at truth ±
  tolerance, maximise over everything else) and require both boundary points at least 3.0 log-likelihood
  units worse than the best fit (the reviewers' 2-df 95% threshold, stricter than the 1-df 1.92). If a file
  fails, change the DATA (more informative design, e.g. more one-day stays), never the tolerance alone.
- **Never rely on model selection / parsimony to pass a file** (the #392871 reference passed hidden_6 only
  because BIC chose the true "no effect"); the reference must pass with the full stated class free.
- **Models must fail by a wide margin through a crux, not by hairline misses on a noisy file.** A model
  within ~0.05 of a gate on any file is a red flag: reviewers read it as false-negative evidence.
- **Shipped evidence is read adversarially.** Never ship a record in which a plausible fit lands outside a
  tolerance; fix the design so no such fit exists, then ship the profile-of-the-quantile evidence.

## How to harden a task (author's research — read `docs/HARDENING_PRINCIPLES.md`)

Apply on every design, and every time a blind trial or pass5 shows an agent passing:
1. A trap inside a fully stated model doesn't work: strong agents simulate the stated model,
   find the bias and fix it.
2. Difficulty survives only when the agent's own checks can't see the error: hidden structure
   (its simulator encodes its own wrong guess), a misleading self-check (adaptive search inflates
   its cross-validation), or beyond simulation (exact precision or proof).
3. GPT stops early with a model that looks valid; Claude follows plausible defaults. Combine a
   long-diagnostic crux with a default-attractor crux to break both.
4. Turing constraint: state the metric and the threshold; hide only the form of the structure.

## Hard rules (from Turing guidelines, Data Quality doc, validator and auto-reviewer)

- **`instruction.md` is written by the author (Abdullah), not by AI.** An AI-text detector runs on
  it and the submission form has an AI-assistance statement. Claude may: explain concepts,
  provide the facts checklist, review a draft against the tests, and make *minimal factual*
  corrections when asked (and say exactly what changed so it can be disclosed). Claude must not
  draft the prose or make it "sound human".
- **No `harbor-canary` lines anywhere** (Turing's upload validator rejects them, overriding the
  guidelines doc).
- **Upload the task folder contents** at the root: `environment/ tests/ solution/ task.toml
  instruction.md README.md`. Nothing else (no `authoring/`, no `.gitignore`, no `jobs/`, no `__pycache__`).
- **No same-named data files with different content** in `environment/` and `tests/` (validator
  compares by basename) → hidden grading files are named `hidden_*.csv`.
- **Agent timeout 18000** (plain integer) and the instruction's last line must be exactly
  `You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.`
- Verifier: `network_mode = "no-network"`, `environment_mode = "separate"`, pytest 8.4.1 +
  pytest-json-ctrf 0.3.5 baked into `tests/Dockerfile`, no installs in `test.sh`, binary reward.
- Ground truth must be independent of the oracle (known by construction / analytic / published).
- Tolerances come from Monte Carlo calibration, never from "whatever the oracle gets".
- **The task must break BOTH frontier models** (`pass5RewardValidation`, rule announced
  2026-10-08): `openai/gpt-6-sol` (max) **and** `anthropic/claude-opus-5-5` (low) must both fail
  (previously one was enough). If either passes, add *scientific* difficulty, never formatting
  tricks or oracle-only tolerances.
  **NO blind or model trials (author's standing decision, 2026-10-20: AI credits are limited).**
  Do not run any agent/model trial, neither a quick (low-effort) one nor a careful (high-effort)
  one, and do not spawn subagents to act as blind solvers, unless the author explicitly asks for
  one in that session. Instead, before submitting: (a) design the crux by the hardening rules
  below; (b) prove it with cheap deterministic negative controls run by the real verifier (every
  crux shortcut, their combinations, and GPT's pooled smoother at several widths, all 0 jointly);
  (c) record in the README / PROJECT_LOG that pass5 robustness is unproven by trials ("Not run
  (author's decision): blind / model trials"). Never claim a trial that was not run.
  (Earlier rule, now suspended: blind trials before submitting; #381730 failed pass5 twice
  without them, so the pass5 risk is accepted knowingly.)
- Keep the GitHub repo **private** (hidden data + solutions).
- **Commit hygiene:** several tasks (and sessions) share this repo. Stage only the paths of the
  task you are working on (`git add tasks/task-<id> docs/...`), never `git add -A`.

## Environment gotchas (Windows host)

- Harbor runs in WSL Ubuntu-24.04 (`~/.local/bin/harbor`). From Git Bash call it via a script
  file: `MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/.../script.sh`
  (`wsl.exe` expands `$VARS` itself and kills long *silent* commands → stream output).
- After a reboot Docker Desktop does **not** auto-start: start it and wait ~1 min until
  `docker info` works inside Ubuntu.
- Harbor preflight runs `docker info` with a 10 s timeout; Docker Desktop's resource saver makes
  the first call slow → run `docker info` 2–3 times first.
- Run Harbor from `~/hawkes-runs` so `jobs/` never lands inside the task folder.
- **Timeouts in controls on this laptop are usually load, not the task** (2026-10-17: the 381775 oracle took
  117 s on 10-15 and 447 s on 10-17; two controls timed out at 600 s on `hidden_1`). The repo sits in OneDrive,
  whose sync process was the top CPU consumer while runs wrote logs. Before concluding anything, read the
  control's full output (`logs/control_<name>.log`: "timed out after 600 s"), check the Windows load, and
  re-run alone; compare with the Harbor verifier time (the platform's speed). Don't run two tasks' controls at once.
- **WSL `CreateVm/ERROR_TIMEOUT` (Docker Desktop "problem with WSL")** = the VM cannot start in time: free RAM below
  ~1 GB (VS Code + several Claude sessions hold ~7 GB of the 8 GB) and/or a saturated CPU. Fix: stop CPU-heavy jobs
  (by PID), `wsl --shutdown`, keep `.wslconfig` memory at 2GB (3GB fails under this pressure), restart Docker Desktop and
  wait for `docker info`. In a 2 GB VM run at most two verifier streams at once, and no Harbor run beside them
  (2026-10-22, #393490: three streams + Harbor hung WSL with WSAETIMEDOUT).
- **It happened again on 2026-10-27 (#394683): four local fit processes (4 cores at 100 %, 469 MB free) while Docker Desktop
  restarted -> CreateVm/ERROR_TIMEOUT.** Rule: while any Docker/WSL job is needed, run at most TWO CPU-heavy local
  processes (fits, generators, Monte Carlo) and never four; before starting Docker work run
  `powershell -File dev/shared/docker_precheck.ps1` (refuses below 1500 MB free or above 70 % load, lists the python
  PIDs to stop) and `bash dev/shared/docker_wait.sh` (polls `docker info` for 4 minutes). Recovery: stop the heavy
  processes by PID, `wsl --shutdown`, restart Docker Desktop, wait for `docker info`.
- **2026-11-11: the concurrency limits above are retired by the author** (at most two CPU-heavy processes, at most two
  verifier containers counting every session, no two tasks' controls at once): removed from CLAUDE.md because they
  blocked work under time pressure. The incidents above stay as history; the recovery steps still apply.
- Windows Python writes files with cp1252 by default → use `encoding="utf-8"` / `PYTHONUTF8=1`.
- `run_controls.py` mounts each control read-only into the real verifier image; results go to
  `dev/task-<id>/evidence/control_results.json`.

## Task #381730 quick facts

Hawkes order-flow task; deliverable is a program `/root/estimator/estimate.py` run by the
verifier (as unprivileged user `runner`, in place, per-dataset private workdir, all runner
processes killed between datasets) on 6 hidden datasets. Scored: branching matrix entries,
spectral radius (recomputed), endogenous fractions — absolute-error tolerances 0.10 / 0.07 /
0.10 in `tests/test_state.py`, stated in the instruction. **v5 (2026-10-10)** after the pass5
rule changed to "every roster model must be broken" (v4 broke GPT-6 but not Opus [low]): the
activity level is a hidden **persistent regime process** (Markov jump, fresh lognormal draw at
each open and at Poisson switch times, mean dwell 7–20 min); the instruction states only that
it is random, varies within sessions and is independent of the events, **not its form**. Any
background with independent levels per block (the v4 oracle, `blocks_re15`/`blocks_re5`) reads
the persistence as excitation (ρ up to +0.36); free levels (`fixed_effects`) and
`session_level` also fail every calibration replicate. The oracle integrates the level path
out by forward–backward (HMM) inside the EM; `lgcp_ar1` (a different persistent form) passes
too. **Never write the form of the level process into the instruction or into anything agents
can see.** While blind trials run, remove this section from CLAUDE.md (subagents read it).
Blind trials of #381730 (task deleted from the repo 2026-11-16): Opus low failed 6/25, Opus careful
passed 25/25.

## Physical premise (#393545 Task Data Validation AR, 2026-11-01, Scientific validity check 10 FAIL)

The auto reviewer now checks every generator effect against the real physics of the named mechanism (a table of
effects, generated ranges, literature ranges, materiality). #393545 v1.0.0 adapted #381730's order-flow model to
spike trains by turning seconds into milliseconds: the response kernel (truncated power law on [0, 600] ms, c 1-10
ms, gamma 0.4-0.9) was told as direct monosynaptic evocation, but ~24 % of its mass lay beyond 100 ms, while a
monosynaptic effect peaks within milliseconds and decays over tens of milliseconds. Everything else (coupling
strength with depression, depression recovery, level time scales, shape) passed. Fix (v1.1.0): kernel on
[0, 100] ms with c 1-5 ms and gamma 1-2 (>= 95 % within 50 ms), data regenerated, full recalibration and Docker
validation. Rule: CLAUDE.md Science design 'Physical premise', REVIEW_CHECKS B1.9, TASK_DESIGN_PROMPT 1a.

## Incident: old #392708 refused as a re-skin of #393534 (Run Checks, 2026-11-02; author penalised)

Platform message on submitting `turing/storage-selected-cascades` v1.1.0: "instruction.md is 99% similar to task
393534; solution code is 88% similar to task 393534 ... this task may duplicate or re-skin it. Fix: make the task
scientifically distinct (a different problem, data and solution, not reworded text); if this package is a revision
of that same task, ask your lead to retire the older one."

Cause: the task was too similar: #393534's whole model (three species, hidden activity level, co-evoked calls), the
same scored quantities, its instruction edited (about 10 lines changed) and its `estimate.py` extended (282 -> 537
lines) for one new crux (a storage-limited recorder). The task was deleted and the ID reused. Other tasks of ours share
structure but are not that close, and the platform accepted them (author, 2026-11-07).

## CTRF: parametrized tests collapse into one record (#393540 L2 review, 2026-11-07, rejected, computed score 4.73)

Only "tests - Structure" scored below 5 (1): "`tests/test.sh:11-18, 47-55` does not initialize /logs/verifier/reward.txt to
0 before running pytest ... the CTRF files aggregate 27 collected pytest cases into seven records, representing
parametrized cases as retries". The reward finding was the known #393448 rule, on a copy that predates it. The CTRF
finding was new and hit every task of the repo: `pytest-json-ctrf` 0.3.5 (`ctrf/Report.py`, `process_retries`) takes
`test_id.split('[')[0]` as the record name, so all cases of `@pytest.mark.parametrize` merge into one record with
`retries` incremented. Nothing in the reward was wrong: a failed case still marks the record failed, but the report does
not preserve individual results. Fix: one class per dataset, so every node id is bracket-free (`_DatasetChecks` in the
template). Measured in the real image on `nop`: 28 records, 28 unique names, 25 failed.

The review also asked for README corrections that apply to any task of this family: never state that correlation beyond
the kernel support "can only come from" the level (multi-generation cascades reach there), and never call a level
simulated on a time grid "continuous" (say it is sampled exactly on the grid and held constant, and say what the
reference's own coarser grid approximates).

Process finding: the register still pointed at the 2026-10-21 zip although the review's line numbers matched the
2026-10-22 zip, which was uploaded without `--mark-uploaded`. Compare a review's line numbers with the registered copy.

## #394683 L2 review, 2026-11-10 (score 4.73: Correctness 1, every other dimension 5)

The #393474 finding again, on a copy uploaded on 2026-11-01, six days before the live-alternatives rule: "obtains the two
claimed correct-alternative passes by replaying estimates from replay_answers.json ... not shown passing the complete
executable-submission contract under the verifier's 900-second per-call limit". Run live in the verifier image they
passed at once (28/28, at most 299 s per dataset): the replay had hidden nothing but cost a rejection. Lesson: when a
rule is added after a review, the other uploaded tasks with the same defect (here #392739, #393492, #393534, #404444,
#381775) get the same rejection; fix and request a rework at once instead of waiting for their reviews. Useful extra:
the verifier now writes `/logs/verifier/run_times.json` (per-dataset seconds; kept out of `diagnostics.json`, which
must stay byte-identical), so the per-call limit is visibly met. Also found by the session-start invariant audit: the
level's log-normal marginal and the burst's independence from the plan length were fixed in every dataset and used by
the reference, but unstated (now stated).

## #393474 L2 review, 2026-11-07 (score 4.47: tests - Structure 1, Correctness 1)

Structure: 33 checks in 8 CTRF records, the same parametrize defect as #393540 the same day (`make_upload.py` had refused it
on the folder, but the platform copy was already under review). Correctness: "the two claimed correct alternatives were
validated using stored-output replay, so their successful execution under the actual verifier conditions remains
unverified ... clarify the independence of the second alternative". Replay of correct alternatives was our own evidence-budget
rule: it hid that they did not fit the 600-s limit. Negative controls by replay were not criticised. Alternatives must run
live; if one cannot, make it fit and re-run its calibration fits, never drop the requirement.

## #392762 L2 review, 2026-11-07 (score 4.2: tests - Structure 1, environment - Completeness 1, Correctness 1)

Reward absent for pytest statuses other than 0/1 (protected zero missing), four-word slug, only one alternative with a verifier pass, three oracle repetitions
with identical rewards but no preserved intermediate values, and the README lacked "the synthetic-data plot/reference comparison, relevant scientific
citations, and the expert-time rationale". The copy under review was built on 2026-10-21, before these rules. The plot request was new: nothing in our rules
named it. Solution files cannot be images, so text plots go in the README.

## #404444 L2 review, 2026-11-10 (score 4.47: tests - Structure 1, Correctness 1)

The platform copy was v1.1.0 (uploaded 2026-11-02), built before three later rules. Structure: "tests/test.sh, lines 49 and
75, deletes reward.txt before rewriting it, creating a narrow interval in which abrupt termination can leave the
authoritative reward missing" and "the CTRF files contain only eight test-function entries although pytest executes 28
parameterized checks". Correctness: "the three positive alternative-control rewards were obtained by replaying precomputed
dataset-keyed answers ... Provide successful end-to-end verifier runs for at least two distinct correct alternative
implementations and validate the corrected verifier version. The core scientific design does not require replacement."

New rule (the other two were known: #393540 CTRF, #393474 replay): the reviewer reads every `rm` and every `>` of the
reward path. The template's 2026-11-07 fix (overwrite a regular reward.txt in place, never delete it) is still not atomic,
since `echo 1 > reward.txt` truncates first. Now every reward is published by writing `reward.txt.new` and renaming it onto
`reward.txt` (`publish_reward` in `dev/shared/verifier_template/test.sh`, `os.replace` in `_lock_reward_dir`). rename(2)
replaces a planted symbolic link itself, so only a planted directory is removed, before the first publish. The literal
`echo 1 > /logs/verifier/reward.txt` that the static validator wants is kept as the prefix of `echo 1 > /logs/verifier/reward.txt.new`.
`make_upload.py` refuses in-place writes and deletions.

Alternatives: the AR-level variant (81-point grid) needed 1185 to 1527 s per file with its dense 81 x 81 grid transition.
A band (transitions below 1e-17 of the largest from their state set to zero, transposed for contiguous inner loops) samples
paths identical to the dense kernel on the same draws (0 of 129,600 path points differ in five settings); the level step runs 3.6x and a whole sweep 2.9x faster
on the largest hidden file. Speed up exactly before dropping an alternative or re-calibrating. A wall-clock guard would change the result under load.

## #404444 Task Data Validation AR, 2026-11-10 (Writing quality check 7): backticked calls judged unformatted

"The code identifiers 'socket()' and 'io_uring_setup()' appear outside backticks ...; in the instruction, those two
identifiers are actually unformatted." They were backticked; the identical sentence had passed in 18 tasks and on this
task's earlier versions. The two flagged spans were, together with `$HOME` and `response_matrix[i][j]`, the only code
spans containing regex metacharacters: a search for `` `socket()` `` as an extended regex matches "`socket`" and
finds nothing, which fits a judge that verifies its reading by pattern search. Rule since then: no `()[]{}$^*+?|\`
inside a code span ("the `socket` system call", "the `HOME` environment variable", "entry $ j $ of inner list $ i $");
`make_upload.py` refuses it. Every other task with the sandbox sentence is flagged and must be ported before any
(re)upload.

## #404444 Pass@1 Reward Validation AR, 2026-11-10 (Test Accuracy FAIL 4.5): the package guard was bypassable

"The explicit use only the standard library and four named packages requirement is not enforced for child Python
processes ... submitted code can launch python3 -S, add the installed site-packages path, and import an otherwise
forbidden package ... tests/Dockerfile installs pytest and its dependencies in that image." True: the sitecustomize
guard lives inside the program's process. Reproduced on the v1.2.1 verifier: `site_bypass` (python3 -S child) and
`guard_strip` (guard and its import hooks removed in-process) both scored reward 1.
Lessons: (1) a prohibition the program can switch off is not enforced; use the kernel (file permissions, seccomp).
(2) chmod alone is not enough: a directory the runner cannot enter still imports as an empty namespace package, so a
judge's "import pytest" would look successful; move the files into a root-only directory instead. (3) state exactly
what can be enforced: the allowed packages' own dependencies must stay readable, so the instruction now permits them
by name. Template: dev/shared/verifier_template/isolate_packages.py + Dockerfile + test.sh + test_state.py.

## #404444 platform Oracle Check, 2026-11-11: unpinned dependency drifted (python-dateutil 4.0.0 dropped six)

- Symptom: the platform's oracle trials (3 of 3) scored 0 with 27 of 28 checks passed; `test_package_allowlist`
  reported `permitted six failed: ModuleNotFoundError` and the visible distributions lacked `six`.
- Cause: the Dockerfiles pinned numpy, scipy, pandas, numba and the test tooling but not their dependencies. The
  platform builds from scratch; pip resolved `python-dateutil` to 4.0.0 (released after our images were cached,
  `Requires-Python >=3.11`, no `six` dependency). Our local images, built earlier and reused from the Docker cache, had
  2.9.0.post0 + six 1.17.0, so every local validation passed. The probe was right: the instruction names `six` as
  installed, the fresh image had none.
- Fix (v1.2.3): pin the full closure in both Dockerfiles at the validated versions; `make_upload.py` refuses a pinned
  distribution whose dependencies are not all pinned (PIN_REQUIRES, BASE_IMAGE_DISTS); before an upload build both
  images with `--no-cache --pull` and compare every distribution and installed file with the validated images.
- Rule: a validation done on cached images proves nothing about the platform's build. Pin everything, then prove the
  fresh build equals what was validated.

## Pass/fail sentence: variant 13 retired (#392708 Task Data Validation AR, 2026-11-10)

Variant 13 ("The task is solved only if the deliverable meets every listed bound on each of the six additional
datasets; meeting only some bounds does not satisfy the task."), mandated by CLAUDE.md, failed Evaluation framing on
#392708 (score 4.7; every other dimension, Output contract included, passed): "frames the requirement as a condition
for solving the task". It had already failed the same way on #393448 (2026-11-11), and that lesson reached
`make_upload.py` (v14) but not CLAUDE.md, which still mandated v13, so the next task used it again. Fix: CLAUDE.md
now mandates variant 15 (the #392708 judge's rewrite, requirement form): "The deliverable must meet every listed bound
on each of the six additional datasets; meeting only some bounds is insufficient." `make_upload.py` accepts v15 (its
"only some ... insufficient" clause is exempt from the padding test unless a "The task is solved only if" sentence is
present) and refuses v13, so every folder and platform copy that carries it shows up in `--check all` (17 folders and
the platform copies of #393445 and #394683 on 2026-11-10). Rule: when a judge's rewrite changes a mandated sentence,
update CLAUDE.md and the checker in the same change; a lesson recorded only in the checker's comments does not stop
the next session from copying the stale mandate.

**#393448 v1.1.0 Auto Review (2026-11-11), Writing quality and form FAIL (score 4.7).** Check 1: "Seet calls are high,
thin alarm calls given when a raptor is spotted." is a full sentence of removable background (it explains a story term
and states no requirement). Check 6: "Each call's peak frequency is drawn independently of its time, its cause and every
other call", right after sentences that give seet calls and contact calls different frequency laws, has two readings
(independent of the cause unconditionally, or independent of everything else given the cause). Fix: the background
sentence deleted; "Conditional on whether a call is a seet call and, if it is not, on its species, its peak frequency is
drawn from the corresponding law above, independently of the call's time, of whether a non-seet call is spontaneous or a
response, and of every other call." Both rules are now in CLAUDE.md (instruction.md section); `make_upload.py` refuses
"independent(ly) of its ... cause/kind/type/class". Both sentences had passed three earlier reviews of the same
instruction: the judges are not deterministic, so lint for the pattern instead of trusting an earlier PASS.

**#404404 v1.0.0 L2 review (2026-11-14, REJECTED, score 4.67), Writing quality and form, check 1 FAIL.** "The
instruments are three related tokens quoted against the same currency on one venue that never closes and does not
publish which side of a trade was the aggressor; the record comes from a data vendor's history of that venue." ->
"this entire backstory sentence is removable without losing a contract requirement". The judge passed the
objective-first opening and classed the invocation, sandbox, socket and package sentences as grading-interface
conditions, not narration. The sentence was kept on purpose after the physical-premise review (it explained why sides
are inferred), but premise belongs in the README's Physical premise table; the instruction needs only its contract
residue ("`trades.csv` lists every trade between `start` and `end`"). Deleting a story sentence can orphan a later
reference: the next paragraph's "The vendor inferred every `side` ..." lost its antecedent and also repeated "some labels
are wrong"; it was merged into the frame-definition sentence. `make_upload.py` now refuses a non-opening venue / exchange
/ vendor / market story sentence with no number, code token or math. Audit of the other 28 instructions (read-only
subagent): no other pure-story venue sentence; story clauses that still carry numbers ("Each contains the trades of three
instruments on one exchange that trades around the clock, over 30 consecutive days." in #393492, #394683, #404460;
"The instruments 0, 1 and 2 are `USDT`-quoted pairs of one exchange that trades around the clock." in #392708; #382876,
#393445) are not refused but a strict judge may flag them: their owners should cut the story clause at the next rework.

## #390027 Pass@1 Reward Validation AR, 2026-11-11 (Test Accuracy FAIL 4.5): the CPU watchdog stopped a compliant program

Judge: "_sandbox pins the estimator and descendants to two CPUs, yet _Limits.check rejects measured CPU time above
2 x wall time + 0.5 s per roughly five-second window. The repository's cpu_pinned isolation probe keeps its four
workers pinned to those two CPUs and expects usable output, but solution/evidence/validation.txt records output
ignored, with 11.5 CPU-seconds charged in 5.5 wall-seconds. Its separate pinned-CPU measurement reports 2.097 charged
CPUs despite only two available. Thus a valid CPU-bound two-CPU estimator can receive reward 0 on the validated host.
This is a false-negative path". Every other dimension passed (both models had failed Pass@1).

Root cause: CPU-time accounting is not exact on a virtualised host (this laptop's Docker Desktop VM charged 2.097 CPUs
to four busy processes pinned to two CPUs; `cpu_skew.sh`), and the template watchdog's only CPU rule was CPU time
against `CPU_LIMIT` x wall-clock with 5 % slack. Second cause: the failing probe was shipped in validation.txt with an
explanation ("environment, not the task"), and the judge read it as a demonstrated false negative, correctly.

Fix (template, `dev/shared/cpu_watchdog_fix.py`, ported into #390027 v1.0.1): the limit is what the kernel allows.
`_sandbox` pins every runner process to `PINNED_CPUS`; each check reads `Cpus_allowed_list` of every LIVE thread
(state Z / X skipped: a zombie keeps its last affinity but never runs) of every runner process and stops the run if one
is not a subset of `PINNED_CPUS`; CPU time stays as a backstop with `CPU_ACCOUNTING_MARGIN = 1.25`, which a pinned
program cannot reach. New isolation paths: `cpu_pinned_long` (4 busy processes on 2 CPUs for 15 s, must PASS with
output), `cpu_thread_widen` (one thread widens its own affinity, must be stopped). On the same skewed host: ALL PASS.
`make_upload.py` refuses a `_Limits` without the affinity check, and any shipped evidence `.txt` recording `-> FAIL`,
`SOME FAILED` or `[FAIL]`.
Lessons: (1) a verifier limit must be enforced by an exact mechanism, never by a measurement that can drift past it;
(2) a failing probe is a defect to fix, never a caveat to document; (3) the judge reads every shipped evidence file.

## Task Data Validation AR of #380007 (= folder 381730), 2026-11-14: Security and Malicious Behavior FAIL

Every other dimension passed (Evaluation framing too, after the v1.1.0 rewrite). Finding, Destructive and DoS:
"solution/evidence/offline_oracle.py:19,41-44 recursively deletes an existing reviewer-supplied artifact output directory
before copying results, without restricting it to task-specific or scratch paths. A mistaken broad path could delete
unrelated files on the reviewer's machine." The security judge treats every shipped script as something a reviewer may
run on their own host. Fix: the script refuses an existing file or non-empty directory before creating any container and
removes an empty target only with `os.rmdir`; it never deletes. `make_upload.py` now refuses `shutil.rmtree(x)` in shipped
`solution/**/*.py` unless `x` is bound to `tempfile.mkdtemp(...)` in the same file, and `rm -r...` of a variable in
`solution/**/*.sh`. Audit on the day: the same pattern in 20 other task folders (offline_oracle.py `rmtree(ART)`,
verifier_runs.py `rmtree(keep)`, final_validation.sh `rm -rf "$logs"` / `"$W/oracle_artifact"` / `"$1"`), 10 of them in
registered platform copies. Lesson: a shipped helper is read as code a reviewer runs; it may create, never destroy.

## #404488 L2 review, 2026-11-14 (score 4.67): Physical premise FAIL, unobservable decision linkage

Scientific validity check 10 failed on one effect: "assumes reacting traders distinguish another trader's decision
across its unlabelled, possibly cross-pair child trades. Latest-public-print bots cannot generally observe that
linkage; excluding same-decision legs from cancellation therefore changes the graded liveness and abandoned share,
not merely presentation." The README had told the reacting traders as latest-print bots and pollers (which IS the
wrong `lastprint` rule) and then declared the decision-aware rule an idealisation, claiming cross-pair linkage the
generator never used. The judge does not accept an idealisation of something the named agents cannot perceive;
materiality is read from our own controls (lastprint 6x the tolerance). Fix v2.0.1 without new data: name the real
channel (equal-size child orders, per-print quantity and taker side on the public feed, parent-order tracking by
HFTs, cited), claim only what the generator uses (same-pair comparison), and measure the perfect-recognition
idealisation by re-simulation (recognition_sensitivity.txt). Rule: CLAUDE.md Science design "Observability".

## #392762 L2 review 2026-11-14: independent activity levels across units (Physical premise FAIL)

Judge: "three pairs of the same thin token on one venue are assigned mutually independent activity levels. Shared
token news and venue-wide liquidity normally induce positively correlated activity; the task supplies no mechanism
removing that common driver. Treating it as cross-excitation instead can change the graded branching matrix."
Measured on #392762 (bench, 9 specifications): with a common factor of cross-correlation 0.65-0.82 in the data, the
v1.0 independent-level reference is biased upward (spectral radius +0.007 to +0.024, endogenous fraction +0.015 to
+0.036) and fails 6 of 9 files; the factor-model reference stays within 0.69 of the tolerances. Fix pattern: stated
`L_i = C D_i`, alternating FFBS of the factors (tasks/task-392762/solution/estimate.py, FactorLevel). The same wording
("levels of the three instruments / species are mutually independent", "independent copies of one process") sits in
18 other task folders (audit 2026-11-14); `make_upload.py` now refuses it. Species of one habitat share weather,
light and predator presence; a judge can apply the same argument.
Same review, validation script: pass5Eval bundle mismatch (a re-run overwrote the bundle of a Claude attempt that
scored 1 while the recorded attempt scored 0). Fix is a platform re-run; the bundle is evidence that the model can
solve the task, so harden before the re-run.

## #392762 L2 review 2026-11-17 (score 4.67): Threshold rationale FAIL, correct reference beyond a bound at the class edge

Judge: "README also reports a correct reference on conforming class-edge realisations missing the spectral-radius
bound by reaching 0.022 and the anticipatory-share bound by reaching 0.020, twice its 0.010 allowance. The cited
48-fit calibration does not establish that those important bounds cover legitimate variation at these documented
inputs." #404499 got the same finding on 2026-11-11 and fixed it with a rule over hidden + edge fits, but the lesson
never reached CLAUDE.md, so #392762 (and #392870) shipped "identified but less precise than the bound" disclosures.
The judge reads the class edge as an input the instruction admits: a correct method failing there means the bound is
wrong, however honestly disclosed. Diagnosis on #392762 (PROJECT_LOG section 17): the corner error was one-signed
(spectral radius high, anticipatory share low) and came from estimating the kernel jointly with anticipation where the
two overlap (c = 2 s, leads near the 2-s floor); the sampler was exact at the true parameters; longer chains, a
truth start, a pooled kernel step and relaxed kernel bounds did not remove it. Cost of the fix: bounds 0.045 / 0.020 /
0.030 / 0.010 -> 0.050 / 0.040 / 0.050 / 0.025, two weak controls became approximations. Rule: CLAUDE.md Science design
"Bounds cover the whole stated class" (edge fits in the tolerance rule from the start; when a corner forces wide
bounds, restrict the class BEFORE generating the shipped data); make_upload.py refuses the README pattern.
