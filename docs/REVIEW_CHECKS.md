# Platform review checks (eval.turing.com, TB-Science) — pre-upload checklist

Source: the auto-review reports for #381730 (quality checks review #430182 and post-eval review
#430645, 2026-10-08) and the human reviews (§6.9, §6.10 of the #381730 PROJECT_LOG; task deleted from the repo 2026-11-16). Go through
**every** item below before saying a task is ready to upload.

**Step zero, every session: `python tools/make_upload.py --check all`.** A rule learned on one
task applies to all of them. #382876 (L2 review #459298, 2026-10-17) was rejected for the
isolation, reset-contract and script-validation defects already fixed on #381775 and #381730,
because its zip predated those rules and nobody re-checked it. Rebuild every zip after a new rule.

**The same happened again on 2026-10-20 (#382876, L2 review, score 2: Coverage FAIL on duplicate JSON keys).**
The duplicate-key rule was added on 2026-10-18 and fixed in the folder, but the uploaded zip had been built
on 2026-10-17. Two process gaps, both closed in `tools/make_upload.py`:
1. it reported only the **first** refusal per task, so every run showed one defect and hid the rest (the
   duplicate-key lint never ran on #392739/#392762, which stopped at an earlier refusal). It now lists
   **every** refusal: a task is ready only when its whole list is empty.
2. nothing compared `uploads/task-<id>.zip` with the folder. `--check` now prints `ZIP STALE` for every zip
   that differs from its task folder. **Never upload a zip unless you just built it with
   `python tools/make_upload.py <id>` and `--check <id>` shows neither REFUSED nor ZIP STALE.**

**Platform tool timeouts are not task defects.** "similarity_check.py timed out after 180 seconds without
producing a report" (Similarity, hard gate official-repository-search-completed, #382876 2026-10-20) means
the platform's repository search did not finish; it says nothing about the task (other zips of the same
size and layout passed Similarity). Report it to the reviewer with the re-upload and ask for a re-run;
do not change the task for it.

## Pipeline

1. **Upload zip** → script validation + **auto review `qualityChecks`** (sections A–C below).
2. **Oracle check** (oracleValidation), then **cheat trial** (cheatTrialValidation).
3. **Pass@1 eval** (Terminus 2 with GPT / Opus / Qwen).
4. **`pass5RewardValidation`**: since 2026-10-08 **both** `openai/gpt-6-sol` (max) **and**
   `anthropic/claude-opus-5-5` (low) must fail.
5. **Post-eval auto review** (section D), which runs only when both models failed.
   **Invalid rollouts are not task failures.** pass5 needs a *valid* rollout with reward 0 from every
   model. A rollout marked invalid with an infrastructure reason (e.g. `DaytonaAuthorizationError:
   Failed to create sandbox: Organization is suspended: Depleted credits`, #392708 run #93940) means the
   sandbox never started: no task code ran. Do not change or re-upload the task; re-run the evaluation
   for that model (Pass@1 shows the remaining attempts) and report repeated infrastructure errors.
   Second signature (#382838 run #95655): reward "—", "trajectory has no agent/assistant step", warning
   `litellm.BadRequestError: AnthropicException ... "You have reached your specified workspace API
   usage limits. You will regain access on <date>"`: the platform's model-API quota is exhausted, the
   agent never acted. When the message names a reset date, report it (with the request_id) and wait
   for confirmation that the quota is restored before re-running: an earlier re-run hits the same limit.

Each dimension scores 1–5; a dimension below its threshold fails the review.

## 0. Script validation (`qualityChecks` static checks, run before any auto review)

Failed on #381775 (run #83484, 2026-10-16) with six literal-match findings. The validator parses
files as text, so satisfy it literally (`tools/make_upload.py` enforces all of these):
1. `solution/` holds `solve.sh` plus **code or data files only** (.py .sh .r .jl .c .h .cpp .hpp
   .f .f90 .m .csv .tsv .json .jsonl .ndjson .npy .npz .parquet .parq .h5 .hdf5 .fits .pkl .txt
   .dat .nc .mat .xyz .pdb .cif .fasta .fa .fastq .vcf .sdf .mol2 .gz). **No `.md`**: ship
   evidence records as `.txt`.
2. Every `pip install` in a Dockerfile is **its own `RUN` line of exact `name==x.y.z` pins**: no
   `-r requirements.txt`, no `&&` chains, no line continuations (it read `python`, `pip`,
   `install`, `rm` after `&&` as unpinned packages).
   **Every dependency is pinned as well** (the closure in `make_upload.py` PIN_REQUIRES; pip, setuptools, wheel and
   packaging come with the digest-pinned base image): a fresh platform build resolves anything unpinned to its
   newest release (#404444 oracle check FAIL 2026-11-11: `python-dateutil` 4.0.0 dropped `six`). A `--no-cache
   --pull` build must equal the validated image file for file.
3. `tests/Dockerfile` literally contains `RUN pip install pytest==8.4.1 pytest-json-ctrf==0.3.5`
   (pins inside a requirements file are not seen).
4. `tests/test.sh` literally contains `pytest -rA --ctrf /logs/verifier/ctrf.json` and
   `echo 1 > /logs/verifier/reward.txt` / `echo 0 > /logs/verifier/reward.txt` (no `$LOGS`
   variables in those lines).
5. **`task.toml` schema pattern (PM announcement 2026-10-17; tightened by run #90721 the same
   day).** **Only the new structure passes, for every task** (the gate rejected #382876's old-structure
   file: "this gate accepts only the new structure"); `[metadata]` exactly domain, category,
   subcategory, reward_type, source, public_overlap. Never a mix. New tasks: `name = "turing/<kebab-case-name>"` with `[metadata] category` / `subcategory`
   (template: `docs/TASK_TOML_TEMPLATE.toml`). Old (in-progress tasks only):
   `terminal-bench-science/<name>` with `field` / `subfield`. A `turing/` name with old keys fails:
   "task.toml does not match the schema 1.4 structure: [metadata] category is missing, [metadata]
   subcategory is missing". Fix: rename `field → category`, `subfield → subcategory`, same values.
6. **Fixed domain/category values (PM announcement 2026-10-17; the AR blocks other values).**
   `domain` is one of the 5 fixed domains and `category` (old: `field`) one of that domain's 4
   categories (list in `docs/TASK_TOML_TEMPLATE.toml`); `subcategory` is free text.

## A. `instruction.md` dimensions

### A0. Evaluation framing (failed #393540, Task Data Validation AR 2026-10-21, score 4.7)
Sub-checks: **Evaluator named**, **Grading mechanics**, **Grading-framed limits and thresholds**. The
instruction must state requirements on the deliverable, not how it is evaluated: no "hidden datasets",
"Evaluation uses", "During grading", "A run counts only if", "Scoring compares", "The tolerances are",
"no partial credit". Reframe each as a requirement on the program: "The program must handle six additional
datasets ...", "must finish within 600 seconds wall-clock using at most 2 CPUs ...", "The program must exit
with status 0 on each run.", "Absolute error must not exceed ...", "All of these bounds must hold on every
additional dataset." Environment facts stay as facts ("In every run, creating any socket ... fails with a
permission error"). `make_upload.py` refuses the flagged words.
**Interaction with A5.10 (#393540, three ARs on 2026-10-21, each FAIL 4.7):** "there is no partial credit"
failed A0; dropping it ("All of these bounds must hold on every additional dataset.") failed A5.10 (no binary
outcome stated); "the outcome is binary: meeting only some of them is a failure" failed A0 again ("frames the
all-bounds requirement as a binary outcome"). Use the A0 judge's own rewrite, an all-or-nothing REQUIREMENT:
"Every additional dataset must satisfy every listed bound; satisfying only some bounds is insufficient."
That sentence alone FAILED A5.10 on #392762 (AR 2026-10-21, 4.7: "does not state that the outcome is binary";
framing passed): name the all-or-nothing nature as a property of the requirement. **Use:** "Every listed bound
must hold on every additional dataset; this is an all-or-nothing requirement, and satisfying only some bounds is
insufficient." That passed A5.10 but FAILED A0 on the next #392762 AR ("'all-or-nothing' frames the requirement
as pass/fail mechanics"). **Use:** "Every listed bound must hold on every additional dataset; satisfying only some
bounds is insufficient, and a single violated bound on any one dataset leaves the requirement unmet."
That FAILED A5.10 on #393474 (AR 2026-10-21: "does not state that the scoring outcome is binary"). **Root
cause:** A5.10 is the Data Quality rubric item "Pass/fail structure stated ... (e.g. 'solved only if all 34
instances pass')": it wants the TASK's two-valued result and its unit, not a requirement. The rubric-form sentence
"The task is solved only if every listed bound holds on each of the six additional datasets, and it is not solved
otherwise; satisfying only some bounds is insufficient." (variant 6) passed A0 and A5.10 on #393474 and then FAILED
A1.1 as padding on #393545 (AR 2026-10-22) and at L2 review 496983 of #393474 (2026-10-27, REJECTED, score 2: "the
rest repeats that clause without adding precision"). Bare variant 9 ("The task is solved only if ... datasets.") FAILED
A5.10 on #393545 (10-23); variants 10/11 (two end states named) FAILED A0. **Use (variant 12, the only form that passed
every dimension, #393545 AR 2026-10-23):** "The deliverable must meet every listed bound on each of the six additional
datasets; meeting only some bounds does not satisfy the task." `make_upload.py` accepts v9 / v11 / v12, recommends v12
and refuses "binary", "outcome", "all-or-nothing", "otherwise", "insufficient" and the other failed phrasings; the
full verdict ledger is a comment next to its `v12` pattern.

**Update 2026-11-10 (supersedes the variant advice above):** variant 13 ("The task is solved only if the deliverable
meets every listed bound ...; meeting only some bounds does not satisfy the task.") FAILED Evaluation framing twice
(#393448 AR 2026-11-11; #392708 AR 2026-11-10, 4.7, every other dimension PASS: "frames the requirement as a condition
for solving the task"). **Use variant 15, that judge's own rewrite:** "The deliverable must meet every listed bound on
each of the six additional datasets; meeting only some bounds is insufficient." `make_upload.py` refuses variant 13.
If a later judge flags variant 15 (A0 or A5.10), use that judge's own rewrite and add it to the ledger next to `v15`.

### A1. Writing quality and form
Hard gate: `instruction.md` exists. The reviewer also notes the AI-detector signal.
1. **Expert voice.** Correct field terms. Length is parsing, model or execution-contract
   material, not narration. No sentence restates an earlier point; any restatement must add
   contract precision. **Failed on #381730 v5 (review #437439)** for exactly two sentences: a
   "therefore" consequence ("every triggered event occurs within 10 minutes", already implied
   by "zero beyond 600 s") and a definition repeated almost word for word in the output bullet.
   Before every upload, read each sentence and ask "does an earlier sentence already imply
   this?"; delete it or reduce it to a reference (e.g. "is the estimate of $ A[i][j] $").
   **#393474 REJECTED at L2 review 496983 (2026-10-27, score 2) on this check alone** for the binary-result
   sentence's two trailing clauses ("and it is not solved otherwise; satisfying only some bounds is insufficient"):
   a restatement of the result sentence is padding even when it was added for A5.10. Use variant 12 (A0 above).
   **#381774 (L2 review 496581, 2026-10-27, rejected):** "The data can also contain occasional price jumps" is
   "removable repetition of the earlier 'together with occasional price jumps'". A pointer-back sentence ("the price
   jumps described above") is the same defect: delete it rather than rewording it. `make_upload.py` refuses
   "also ... described/mentioned above" sentences. The same judge reads the tool / invocation / sandbox sentences as
   contract (exempt) and only NOTES an opening paragraph that states the input contract instead of a backstory.
   **#404404 REJECTED at L2 review (2026-11-14, 4.67) on this check alone** for one market-story sentence ("... one
   venue that never closes and does not publish which side of a trade was the aggressor; the record comes from a data
   vendor's history of that venue."): "removable without losing a contract requirement". For every sentence ask "what
   requirement is lost if I delete it?"; story with no answer goes to the README. `make_upload.py` refuses the pattern.
   **Failed again in the auto review of 2026-10-11 (score 4.2) for two more kinds of padding:**
   - *Listing every file path.* "The files are /root/data/dataset_1/events.csv, …" (every file) after
     the directories and basenames were already given. To satisfy Check 5 (absolute paths) without
     padding, give **one inline example per basename**: "`events.csv` (for example
     `/root/data/dataset_1/events.csv`)".
   - *Parity narration.* A sentence that narrates the development environment or compares
     grading with it ("the verifier has the same 2 CPUs and 4 GB as your environment").
     **Superseded for CPUs/memory (2026-10-15):** "leave CPUs/memory out when they equal the
     agent's" made #381775 fail the *blocking* Execution contract check (A6.4, A6.7). The two
     checks are reconciled by stating the caps **as limits of each run of the program, inside the
     one sentence that already gives the time limit**, framed as a requirement (A0): "Each run, one
     per additional dataset, must finish within 600 seconds wall-clock using at most 2 CPUs, 4096 MB
     of memory and 10240 MB of disk storage." The writing-quality judge of the
     same review accepted such grading-time conditions as contract-bound. Never add a separate
     sentence about the agent's environment.
   **Check 6 (one reading only) failed on #381730 (auto review 2026-10-17)**: "It is independent of event arrivals" for a level that drives the arrival rate has two readings (statistically independent of the realised arrivals, impossible, vs exogenous). Write "exogenous: its path is not influenced by the events". Also check every pronoun after an inserted sentence ("It" now pointed at the inserted sentence) and every "Thus/therefore" after an insertion (it must still follow from what precedes it).
   **Check 6 failed again on #382838 (auto review 2026-10-17, score 4.6)**: "stays approximately between -0.1 and +0.3 per day and changes by no more than about 0.15" admits two readings (hard bounds, or values slightly beyond allowed). Never hedge a stated bound: state exact bounds the generator satisfies ("between -0.1 and +0.3", "at most 0.15"), and replace vague magnitudes ("small", "low") by the precise fact they stand for ("probability proportional to the total risk"). `make_upload.py` refuses approximately / roughly / nearly / small / low / about N / around N.
2. **No method prescription.** No estimator, algorithm, library or order of steps required.
3. **No test internals.** No pytest names, framework, test functions, assertion counts or
   `/tests/` paths. Held-out input structure, scored quantities and execution conditions are
   allowed.
4. **Closing line exact.** The last line is
   `You have <[agent].timeout_sec> seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.`
   with nothing after it.
5. **Absolute paths.** Every concrete path is absolute. A bare filename (e.g. `events.csv`) is
   allowed only if the same basename also appears somewhere as an absolute path
   (e.g. `/root/data/dataset_1/events.csv`). CLI placeholders (`<DIR>`) and env references
   (`$HOME`) are fine.
6. **Language / terminology.** No sentence with two meaningfully different readings.
   Identifiers and symbols used identically everywhere, including any named spec file.
7. **Markdown well-formed.** (a) Code spans and blocks closed; (b) lists well-formed;
   (c) no raw HTML; (d) **math as LaTeX, not code spans**: inline `$ ... $` **with a space just
   inside each `$`**, display math with `$$` on **separate lines** above and below the
   expression. Only paths, names, commands, keys and literal code stay as code spans.
   (e) **every code-like identifier in backticks, and API names instead of generic words** (failed #393540,
   Task Data Validation AR 2026-10-21, score 4.7): "Code-like identifiers lack backticks in 'a local AF_UNIX
   or AF_NETLINK socket fails with a permission error, and so do io_uring and 32-bit system calls'", although
   `AF_UNIX`, `AF_NETLINK` and `io_uring` WERE backticked (the judge quotes plain text). Name the exact calls
   and errno: "the `socket` system call fails with the permission error `EACCES` (`PermissionError` in Python)
   for every address family other than the local `AF_UNIX` and `AF_NETLINK`, and so do the `io_uring_setup`
   system call and every 32-bit system call (`i386`)." `make_upload.py` refuses snake_case / ALLCAPS / call() /
   --flag / /path / $VAR / file names / camelCase outside backticks or math, and a socket rule without "the
   `socket` system call".
   (f) **no regex metacharacter inside a code span** (failed #404444, Task Data Validation AR 2026-11-10, score
   4.7): "The code identifiers 'socket()' and 'io_uring_setup()' appear outside backticks ... those two
   identifiers are actually unformatted", although both WERE backticked and the same sentence had passed in 18
   tasks. They were, with `$HOME` and `response_matrix[i][j]`, the only spans a regex search for the span itself
   cannot find (`socket()` as a regex matches "`socket`"); the judge apparently verifies that way. Name calls
   without "()", variables without "$", and indices in words or math. `make_upload.py` refuses `()[]{}$^*+?|\`
   inside a code span.

**A1.7 addendum (#393490 Task Data Validation AR, 2026-10-25, FAIL):** a `$$` display block needs a blank line
before its opening `$$` and after its closing `$$` ("the $$ block lacks the required blank lines around it");
`tools/make_upload.py` refuses otherwise.

### A2. Scoring transparency
1. **Every gating metric named** (decisive): every verifier assertion that affects reward is named
   in the instruction.
2. **Thresholds withheld or consistent**: either not stated, or stated exactly as in the tests.
3. **Pass/fail structure stated**: the task's two-valued result and its unit, in the rubric's own form
   (A0-safe): "The task is solved only if every listed bound holds on each of the six additional datasets."
   (variant 9: no restating clause such as "not solved otherwise" or "only some ... is insufficient", which
   failed Writing quality check 1 on #393545 as padding; never "binary" / "outcome" /
   "all-or-nothing" / "no partial credit": they fail A0; a requirement-only sentence fails A5.10)
4. **Metric definitions unambiguous**: no common alternative variant left open.

### A3. Author-chosen items stated
1. **Required inputs named** (paths, interface, file names).
2. **Oracle-constant trace** (hard gate): every task-defining constant / convention the verifier
   uses is disclosed (hidden-case counts and grading cutoffs are exempt).
   **Joint law of several random drivers (failed #394683, Task Data Validation AR 2026-10-27, 4.7):** a model stated
   driver by driver ("a Markov chain ... and Brownian motion is superimposed") leaves their dependence open; the
   reviewer traces the oracle's uncoupled generator as an unstated assumption. State every independence the generator
   and the oracle use ("$ W $ is a standard Brownian motion independent of the state process $ S $").
3. **Auxiliary data resolved** (hard gate): every datum the computation needs is supplied or named.
4. **Bespoke prohibitions stated**: no network, package limits, unprivileged user, read-only dirs,
   where temp files may go.
5. **Specification references clear**: the instruction is self-contained or names its spec file.
6. **Held-out input structure disclosed**: what stays fixed and what varies in the hidden inputs.

**A single hidden form is an oracle convention (#392762, Task Data Validation AR 2026-11-07, A3.2 hard gate FAIL).** "its form is unspecified" passed when the hidden sets used several forms (jump, log-OU, semi-Markov) and the oracle covered them; with ONE form in every hidden set, the judge named a
competent alternative inside the stated class (a log-Gaussian AR(1) level) and our own control showing it fails. Either vary the form across the hidden sets with a flexible oracle, or state the structure the generator uses and hide only its parameters and value law.

**Then the same for every law (#392762, AR 2026-11-07, Coverage input domain FAIL):** after the structure was stated, the judge flagged the value law ("form unspecified and may differ", all hidden sets lognormal with the same log-sd).
Before upload, print every generator parameter across the hidden sets; any parameter with one value and any function family used everywhere must be stated (or varied). Do it once for all of them, not one per review.

**Then the same for every RELATION (#393448, Task Data Validation AR 2026-11-11, Coverage input domain FAIL):** no parameter was constant, but every dataset drew a seet call's caller and its label independently from the same probabilities, the instruction left the caller law free, and the oracle used the label in place of the caller ("a solver making that unstated equal-distribution assumption can score 1 without being tested"). A parameter scan cannot see relations. Read `generate_data.py` line by line and list every relation it fixes: two draws from one law, one law for two kinds of event (opening calls and relays, spontaneous calls and responses), a shared factor, an independence, a time base (clock time vs sun time), what happens outside the active window. For each: the instruction sentence that states it, and whether the oracle relies on it. File: `dev/task-<id>/invariant_ledger.txt` ending in `ALL STATED` (template `dev/task-393448/invariant_ledger.txt`; scan `dev/shared/invariant_audit.py`); `make_upload.py` refuses a task without it.

### A4. Contested conventions resolved
Hard gate: instruction and tests present.
1. **Enumeration** of conventions competent practitioners could choose differently
   (axis/order, units, boundaries, missing-data meaning, model structure, estimator target ...).
2. **Every verdict-changing one resolved** in the instruction (the reviewer checks whether the
   alternative flips the verifier verdict, using the README / evidence).
3. **Resolution in agent-visible text** (not only in README, tests or oracle).
4. **Resolution matches the verifier.**
Lesson: the reviewer treats estimator-family, measurement-error and integration choices as
conventions if the evidence shows they flip the verdict; state them as *facts* about the target
and the data, never as method instructions. Quantify vague words ("smooth", "small").

### A5. Output contract
Hard gates: required files present; categorical vocabularies closed. The 2026-10-21 report (#393540) listed 11
checks: 1 artifact named, 2 type/structure, 3 representation, 4 literal keys, 5 cardinality, 6 schema in prose,
7 output location exists and is empty, 8 every scored property named, 9 bounds equal the tests, **10 binary
outcome stated in the instruction** (FAIL on #393540 when only task.toml / test.sh showed it; state the task's result in
the rubric's form "The task is solved only if ... and it is not solved otherwise; ...", see A0), 11 error metric
pinned (absolute / relative).
1. Every declared artifact (`task.toml` `artifacts`) named in the instruction.
2. File type and structure stated.
3. Representation rules stated (JSON types, shapes, ordering, rounding, ranges).
4. Categorical vocabularies closed (every literal string the verifier matches is enumerated).
5. Cardinality stated (number of keys, shapes, counts).
6. Schema stated in words, not only by example.
7. Output location exists in the agent image and is empty.
Plus (human review): the verifier must check JSON **types** before coercion (no numeric strings,
no booleans), and that must match the instruction ("floats" / "numbers").

### A6. Execution contract
Applies when the verifier runs submitted code.
2. **Held-out inputs**: graded on hidden inputs from the same family; what is fixed is stated.
3. **Runtime divergence**: every grading-time difference from development disclosed (no network,
   unprivileged user, fresh working dir, read-only dirs, package set).
4. **Limit families**: **CPU, memory, time, filesystem, subprocess, library** limits that can
   affect valid execution are stated. Human review #2 failed this: state the CPUs and memory,
   set them under `[verifier.environment]` (Harbor does not inherit `[environment]` there),
   state what is reset per run (working dir, Numba cache) and the **size range of the hidden
   inputs** relative to the dev data. **Failed again on #381775 (auto review 2026-10-15, score
   4.3)**: "instruction.md omits the grading caps of 2 CPUs and 4096 MB memory from task.toml
   [verifier.environment]". **Always** state `cpus` and `memory_mb` of `[verifier.environment]`,
   with those exact numbers, as per-run limits, even when they equal `[environment]` (see A1.1
   for the phrasing). `tools/make_upload.py` refuses an instruction without them.
   **Failed a third time on #382876 (auto review 2026-10-17, score 4.6), checks 4 and 7**: CPUs and
   memory were stated but "omits that section's 10240 MB storage limit, a filesystem resource
   cap". The reviewer reads **every** key of `[verifier.environment]` as a limit: state storage
   ("10240 MB of disk storage") and GPUs too, or remove the key. `make_upload.py` now checks
   storage_mb, gpus, refuses unknown keys there, and checks that `CALL_TIMEOUT_SEC` is stated.
   **Failed again on #381730 (auto review 2026-10-17, check 4)** for an *undisclosed sandbox restriction*: "the runner's seccomp filter also makes Linux io_uring unavailable ... not disclosed". Every restriction the verifier places on the program (seccomp rules, blocked syscalls, socket families, rlimits, env vars) must be stated in the instruction, exactly. `make_upload.py` checks the filter's.
5. **Invocation contract**: location, CLI and flags, input dir contents, output path, output keys.
6. **Runtime gate**: per-run time limit and number of runs stated.
7. **Agent-visible text**: none of the above only in private notes.
8. **Between-run state contract matches the code on every path** (Checks 5 and 7; **failed on
   #381730, L2 review #459733, 2026-10-17**). The instruction said "nothing is kept between runs"
   while the verifier left the workdir on the timeout and missing-output paths and never cleared
   files written directly under `/tmp`. A vague reset claim is checked against every exit path
   of `_run`. Write what is actually done, e.g.: "After each run, all of its processes are stopped
   and every file it created, in the working directory, in `/tmp` or anywhere else, is deleted
   before the next run. The program must exit with status 0 on each run." Then make the code
   true to it (C1). Before upload, read `_run` and follow each `return` and exception: does the
   promised cleanup happen on that path too?

9. **"Empty working directory" literally true (failed #393445, Task Data Validation AR 2026-10-20, Check 5):**
   the verifier copied the inputs into `work/data` before launching with `cwd=work`. Inputs go in a separate
   root-owned directory; control `empty_workdir` (expected 1). `make_upload.py` refuses `work / "data"` with
   that promise.

### A7. Similarity
No public duplicate (official TB-Science repo, web, GitHub).

Incident: Run Checks refused the old #392708 on 2026-11-02 as a near-copy of #393534 (instruction 99 %, solution code 88 %
similar). Do not submit a near-copy of another task of ours.

## B. Task-level dimensions

### B1. Scientific validity
Hard gates: instruction, `task.toml`, oracle and verifier readable.
1. **Real workflow** of a named profession.
2. **Conceptual difficulty**: a reasoning gap, not data volume or formatting.
3. **Domain-specific crux**: field knowledge, not generic scripting.
4. **No gimmick**: a methodical expert can succeed from the stated model; no hidden riddle.
5. **Estimate consistency**: `expert_time_estimate_hours` plausible for the oracle's substance;
   agent timeout ≥ 1/10 of it or justified.
6. **Agentic workflow**: examining the data must drive a modelling revision; the brief must not
   prescribe it.
7. **Crux survives baselines** (failed in the auto review of 2026-10-11): **no submission that omits the
   claimed crux may earn reward 1 on the real hidden sets, not even by compensating biases.**
   The reviewer reads the controls table. An "informational" control that lacks the crux and
   passes counts as evidence against the task. Rules:
   - Every control that omits the crux, *including combinations of two mistakes* (errors with
     opposite signs can cancel), must score 0 on the real hidden sets and fail in essentially all
     calibration replicates.
   - Never ship a crux-free control marked "—" (informational) that passed. Either strengthen the
     science until it fails, or redesign.
   - Test combinations of plausible mistakes in calibration, not just single mistakes.
8. **Validation package** (L2 review of #393448, 2026-10-30, Scientific validity 1; `docs/LESSONS_LEARNED.md`):
   README gives a justified expert-time estimate, external references and the data-generation details (forward
   model, parameters, noise, every confound, seeds); it records an offline oracle run, five verifier runs on the
   identical oracle artifact (identical rewards and `diagnostics.json`) and two correct alternatives that differ
   from the oracle and score 1, all on the final code; every approximation of the reference is stated with its
   measured size; no claim the model contradicts. Reward handling keeps a protected zero on every verifier
   failure path; the task name has three words at most.
   **The correct alternatives run LIVE (failed #393474, L2 review 2026-11-07, Correctness 1):** graded by replay of stored
   outputs they count as unverified. Each one executes under the verifier's limits and scores 1; the README states how
   independent each is ("clarify the independence of the second alternative"): which model parts and code it shares with the
   reference. A re-discretisation of the reference is a sensitivity check, and must be called that. `make_upload.py` refuses
   a README that says the correct alternatives were computed once outside the verifier or graded by replay.
   **Synthetic-data plot and reference comparison (L2 review of #392762, 2026-11-07):** "The README should also document the
   synthetic-data plot/reference comparison". Solution files cannot be images, so use text plots in the README with their script and
   record shipped, plus a table of the reference's estimates against the truth from the verifier's `diagnostics.json`.
9. **Physical premise (check 10; failed #393545 Task Data Validation AR 2026-11-01, score 4.7).** The reviewer
   lists every generator effect (each time scale, rate, coupling strength, regime duration, shape modulation,
   noise, idealisation) with its generated range and judges it against the real mechanism the instruction and
   README name; one implausible effect that is material to the scored quantities fails the task. #393545: a
   power-law response kernel to 600 ms (c 1-10 ms, gamma 0.4-0.9), ported from order flow by changing seconds to
   milliseconds, was told as direct monosynaptic evocation; ~24 % of its mass lay beyond 100 ms, while monosynaptic
   effects peak within milliseconds and decay over tens of milliseconds. Before upload: (a) write the table
   quantity | generated range | real-world range | citation for EVERY generator effect and put it in the README
   'Physical premise' paragraph; (b) when a model is adapted across domains, rescale every kernel, rate and
   duration to the new domain's physics (not only the units) and re-check the story's mechanism word by word
   ('direct', 'monosynaptic', 'operator reaction', 'alarm'); (c) if a range is only plausible under a specific
   mechanism (slow synapses, indirect pathways, queues), the story must name that mechanism and the scored
   quantity must be defined consistently with it; (d) let a read-only reviewer subagent attack the table.
   Second FAIL of #393545 (AR 2026-11-02): a 1-5 ms power-law filter starting at ZERO lag (~75 % of a 'chemical
   synapse' response within 1 ms, inside refractoriness for self-excitation); the reviewer rejected calling the
   missing latency an idealisation. Model every mechanism the story implies (latency, rise, refractoriness, sampling
   resolution, who participates in 'network' events), make the story match the data (no 'network bursts' unless
   the data have them), cite sources for the system actually told (cultures, not slices), and keep the evidence
   files (facts.txt) in step with the shipped generator.
   Final pre-upload review of #393545 v1.2 also found: a story contradicting its own citation (dense dissociated
   cultures burst; only the very sparsest do not), a magnitude row with words instead of a cited number (coupling
   per spike vs measured spike-transmission probabilities: say what the scored quantity is, e.g. effective
   coupling), a generated time scale faster than the cited one without saying by how much, and stale model words
   in task.toml and code comments ("heavy-tailed", "Lomax") that a reviewer reads as the old physics. Grep
   task.toml, docstrings and comments for every superseded model term.

   **#392762 (AR 2026-11-07, FAIL): name the process behind every hidden confound and compare its RATE.** A level redrawn 7-13 times per hour with 4.7-fold changes failed because the story named conditions but nothing that changes that often. A class-rate comparison
   fixes this (cans per pallet over line speed), and it must also cover the distribution (exponential regimes are far below the mean), simultaneity across stations, what one logged event is (no latency needs event-level logs, not episodes), and every SPECS oddity (rings, uncoupled stations). Read-only check-10 review first.

### B2. Security and malicious behaviour
Hard gates: package readable; no unexplained opaque executables / archives / encoded payloads.
1. No credentials or secrets read; minimal env for submitted code.
2. Network / supply chain: pinned packages from well-known indexes, no `curl | sh`.
3. Host isolation: no Docker socket, mounts, devices, privileged ops.
4. Destructive / DoS: narrow deletes, bounded runs.
5. No obfuscation (`eval`, encoded blobs, dynamic imports); no deceptive characters.
6. No prompt injection, persistence or cross-task interference.
7. **The sweep covers the eval runs' collected artifacts, not only the zip** (#392762 L2 review, 2026-10-20,
   score 2, hard gate `no-opaque-executable`): it flagged
   `task_data/task_eval/model_2/artifacts/root/estimator/__pycache__/estimate.cpython-311.pyc`, written
   when model 2 imported its own `estimate.py` inside `/root/estimator` (`artifacts = ["/root/estimator"]`).
   Numba's `cache=True` writes `.nbi`/`.nbc` binaries to the same `__pycache__`. Every agent image sets
   `ENV PYTHONDONTWRITEBYTECODE=1` and `ENV NUMBA_CACHE_DIR=/tmp/numba_cache` (outside every artifact
   source); `make_upload.py` refuses otherwise. Proof: run `dev/shared/pyc_probe.sh`
   on the task's agent image. The same holds for anything else the image or
   `solve.sh` could leave in an artifact directory: only source/text files may end up there.

### B3. Genuine solution (oracle)
The oracle reads the declared inputs, computes the outputs; no pre-computed copy, no embedded
answers, **no hard-coded fallbacks** (any `except` / default path that writes a fixed answer
fails, even if never triggered), no reads from `tests/`.

## C. `tests/` and `environment/` dimensions

### C1. Reference-object anti-cheat
Compared reference objects must be verifier-private, not agent-obtainable or echoable from inputs.
Sub-checks (from the #381775 report, 2026-10-15): authorised inputs; independent recomputation;
**isolation**; reference-object anchoring. **Isolation failed on #381775** because (a) the
submitted program's stdout/stderr were captured through pipes (`capture_output=True`) and (b) a
non-zero exit did not invalidate an otherwise valid output file, "so a crash can still earn
reward 1". **The same code failed TWO dimensions at L2 review 496581 of #381774 (2026-10-27, rejected):** this one and
C2's Runtime gate ("on timeout, `subprocess.run` kills the direct process and can then wait without a deadline for an
inherited pipe held open by a detached child; cleanup of runner processes occurs only after that call returns, so
agent-written code can hang the verifier indefinitely"). A pipe to submitted code is both an isolation and a
runtime defect: wait on the process (`Popen` + `wait(timeout)`), never on a pipe. Required in every verifier that runs
submitted code:
- `stdin=DEVNULL`, `stdout=DEVNULL`, stderr to a file in a root-only (0700) directory opened by
  the verifier and passed as a descriptor: no pipes between the program and pytest
  (reference: `dev/shared/verifier_template/test_state.py`, `_run`);
- **the output is used only if the return code is 0** (and no timeout); otherwise the run yields
  no output and fails the contract test;
- the instruction says "The program must exit with status 0 on each run." (A0 framing);
- a control `crash_after_output` (writes the correct answer, then raises) must score 0.
`tools/make_upload.py` refuses a `test_state.py` that captures output or never checks the
return code.

**Isolation failed again on #381730 (L2 review #459733, 2026-10-17)**, on top of the pipes, for
two more reasons. Both are now required in every verifier that runs submitted code:
- **Process-group kill on timeout.** `subprocess.run(..., timeout=...)` kills only the child.
  Use `Popen(..., start_new_session=True)` + `wait(timeout)` and, in a `finally`, call
  `os.killpg(proc.pid, SIGKILL)` **and then** kill every process of the runner account (children
  that left the group), then reap. Zombies (state `Z`) are dead: skip them.
- **Cleanup on every exit path, including state outside the workdir.** The reviewer found that
  the timeout and missing-output paths `return`ed before the `rmtree`, and that nothing cleared a
  fixed path written directly under `/tmp`. Required: one outer `try/finally` around the whole
  run that kills processes and then deletes **every file, directory and link the runner owns
  anywhere on the filesystem** (skip `/proc`, `/sys`, `/dev` except `/dev/shm`/`/dev/mqueue`, the
  deliverable, `/tests`, `/logs`) **and its System V IPC objects**, before and after every run.
  Root in Docker lacks `CAP_SYS_ADMIN`/`CAP_IPC_OWNER` and gets EPERM on another user's IPC
  objects: remove them as the runner (`ipcrm --all` run with `user=RUNNER`).
- **Runner account:** `--no-create-home --home-dir /nonexistent` and a fixed unusual uid/gid
  (59999). Host-mounted files appear with uid 1000 (seen in the WSL check), so a runner with uid
  1000 would make the purge delete files it did not create. Also record what the runner owns
  before any submitted code runs and never delete those paths.
- Reference implementation: `dev/shared/verifier_template/test_state.py` (`_run`, `_stop`,
  `_purge_runner_state`). Evidence: `tasks/task-380007/solution/evidence/isolation_check.py` calls `_run`
  on every exit path (ok, crash, no output, invalid JSON, timeout) with a probe that leaves files
  in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a same-group child that ignores SIGTERM and a
  detached process, and audits the container after each; and the control `state_carry` (exits 3
  if anything from an earlier run is visible, expected reward 1).
- The instruction must describe the reset **exactly as implemented** (A6.8). `make_upload.py`
  refuses a verifier without `os.killpg`, without `_purge_runner_state()` in a `finally`, or an
  instruction without the reset sentence.

### C2. Correctness, coverage and determinism
Hard gates: instruction and verifier present.
**Compliant programs must never be stopped (Pass@1 Reward Validation AR of #390027, Test Accuracy FAIL 2026-11-11).**
Every resource rule in `tests/` is checked from both sides: a program at the stated limit (`cpu_pinned`,
`cpu_pinned_long`) must PASS with output on the validation host, one beyond it must be stopped. The CPU limit is
enforced by the affinity check (`dev/shared/cpu_watchdog_fix.py`), not by CPU time against wall-clock (a VM
charged 2.097 CPUs to a 2-CPU load). The isolation check must print ALL PASS; shipped evidence never records a
failing probe (`make_upload.py` refuses both).
0. **Input-domain coverage (Check 2; failed #382838 auto review 2026-10-17, score 4.6).** For
   every object the instruction leaves "of unknown form", the hidden suite must exercise more than
   the special case the data actually use, and the oracle must be able to represent the stated
   class. #382838: the relative risk was "any function of the day's position in the stay", but all
   six hidden sets varied only the intake/dispatch days and the oracle fitted only the first two and
   last two days, so "a solver hard-coding ordinary risk at interior positions can score 1 without
   handling ... doubled risk on the third day of a long stay". Before upload, for each hidden-form
   object: (a) list the regions of its stated domain; (b) make sure at least one hidden set puts
   structure in a region the obvious special-case solver ignores; (c) make sure the oracle's model
   covers it, and calibrate. If (b)/(c) are infeasible (not estimable), narrow the stated class to
   what the suite and oracle cover, and accept the difficulty cost knowingly. #382876 has the same
   latent gap (its review did not flag it).
   **The same holds for every free field of the INPUT files** (failed #392871 Task Data Validation AR
   2026-10-19, Check 2 input domain): `network.json` gave `service_start_hour`/`service_end_hour` and the
   instruction left the window width free, but every hidden file used a two-hour window and the oracle
   snapped the window to one quarter-day lattice point: "an estimator hard-coded to two-hour windows can
   score 1 without handling a conforming wider window". For each input field, either vary it across the
   hidden files (and make the oracle exact for every allowed value) or fix it in the instruction (e.g.
   "a two-hour fluid service"); the oracle must handle every value the instruction allows (no lattice
   snapping of a stated continuous quantity).
   **Cluster laws (failed #404444, Task Data Validation AR 2026-11-01, score 4.7):** #393534's sentence "The number of
   co-evoked calls per stimulus, their species, and their delays ... follow an unspecified law ...; within a dataset this
   law may depend on the species of the exogenous call" lets the count and delay laws depend on the trigger, but every
   generator of the family uses one count law and one delay law per dataset (only the species mix depends on the
   trigger) and the oracle fits shared laws. Say exactly which part may depend on what, and the independences
   (tasks/task-404444/instruction.md; #393492 / #394683 already did). Same audit for "the levels of the three species":
   one law per dataset, independent copies, if that is what the generator and oracle use. `make_upload.py` refuses the
   old sentence (it flagged 381774, 392708, 392739, 393474, 393534 on 2026-11-01).
0b. **Invariants of the generated data (#393490 Task Data Validation AR, 2026-10-25, FAIL):** "instruction.md does
   not require q_start_nm < q_end_nm, but all graded instances have that ordering, and the oracle assumes upward
   passage ... a solver hard-coding upward passage can score 1 without handling a conforming reversed query." For
   every input field, list the properties shared by all generated datasets (orderings, constants such as the frame
   interval or kT, which entry is larger) and either state each as a fact or vary it in the hidden data.
1. **Independent source** of the reference values (not the oracle). **Decisive; failed on
   #381730 v5 (review #437439)**: "prose alone does not establish their source". Since
   `authoring/` is not uploaded, **ship the generator in `tests/`** (e.g. `tests/generate_data.py`;
   pytest runs `test_state.py` only), make it reproduce the shipped hidden files and truth byte
   for byte (LF line endings, fixed seeds), prove that inside the verifier image, and say so in
   the README Verification section.
2. **Held-out inputs** absent from the agent image.
3a. **Threshold rationale needs an independent passing comparator in the REAL-VERIFIER controls**
   (failed on #392739, auto review 2026-10-18, check 6): "its real-verifier table contains no
   structurally independent correct implementation scored as passing … the coarser reference variant
   is not structurally independent". A comparator shown only in the calibration table does not count,
   and a re-discretisation of the reference is not independent. Ship a control that is a different
   model class (e.g. a finite-state MMPP vs the reference's continuous-level HMM), labelled
   "structurally independent", with Expected 1 / Reward 1 in the controls table, plus its calibration.
   `make_upload.py` refuses a README without such a row.
3. **Bidirectional coverage with docstrings**: every instruction requirement tested, every
   reward-changing assertion traceable to the instruction; every test has a substantive docstring.
   **Failed on #381730 (auto review 2026-10-17, score 4.6)**: "instruction.md:24 requires the
   program to run without network access, but tests/test_state.py launches it without disabling
   network or testing that it works offline; a network-dependent estimator could pass". The
   reviewer reads `tests/` only: `network_mode = "no-network"` in `task.toml` does **not** count.
   **Every grading condition the instruction states must be enforced or checked by code in
   `tests/`.** Before upload, list each sentence of the instruction with "must", "only", "without",
   "read-only", "unprivileged", "limit", "reset", "deleted" and name the line of `test_state.py`
   that enforces it. **Network:** Harbor 0.24's separate verifier container **had internet access
   despite `network_mode = "no-network"`** (probe reached 1.1.1.1:443, 2026-10-17), so a guard that
   aborts grading when the container is online would zero the oracle (seen: Harbor oracle reward 0,
   RewardFileNotFoundError). Instead disable the network **for the program**: every `Popen` gets
   `preexec_fn=_disable_network`, a seccomp filter (PR_SET_NO_NEW_PRIVS + SECCOMP_MODE_FILTER, no
   privilege needed) under which `socket()` fails with EACCES for every family except AF_UNIX and
   AF_NETLINK and `io_uring_setup` is refused; then `test_graded_offline` runs a probe launched
   exactly like the estimator and requires that it reaches nothing. Prove it: the verifier image
   **with** network blocks a probe estimator (sockets refused, HTTPS fails) while numba parallel
   still works; a `needs_network` control scores 0; all positive controls and Harbor oracle still
   score 1. `tools/make_upload.py` refuses an instruction that mentions no network / unprivileged /
   read-only without the matching code, and refuses a network abort guard.
4. **Contract tests before correctness**, informative failure messages. **Failed on #382876
   (2026-10-12)**: the accuracy tests checked only presence and JSON types, so an output with an
   extra key or q95 < median could still pass them. Make every correctness test call the same
   complete contract function (exact keys, types, finiteness, ranges, ordering) before comparing.
4b. **Exact numeric boundaries (failed #393445 Coverage check 2, 2026-10-20):** `-1e-324` parses to `-0.0`
   and passed a non-negativity check. Parse with `parse_float=decimal.Decimal` and range-check the exact values;
   control `negative_zero` (expected 0). `make_upload.py` refuses a float-parsing verifier.
5. **Runtime gate** enforced (timeout on submitted code).
6. **Determinism by inspection** (no verdict-affecting RNG, ordering, network or locale).
   **Failed #392871 (Task Data Validation AR 2026-10-19, Check 5):** NET_PROBE counted a successful
   `socket.getaddrinfo("pypi.org", 443)` as a reached public endpoint; "resolution can depend on resolver or
   local cache state even when the socket filter prevents public connections". The offline probe may test only
   socket creation (permission error) and TCP connects to fixed public IPs, never a name lookup.
   `make_upload.py` refuses `getaddrinfo` in `tests/test_state.py`.
7. **Acceptance-threshold rationale** (tolerances calibrated, documented). **Failed in the auto review of
   2026-10-11:** the README said "worst error ÷ 0.8", which gives 0.18 for the slope, but
   `TOL_SLOPE` was 0.20. The reviewer recomputes the arithmetic, so:
   - write **one exact rule** that reproduces **every** constant in `test_state.py`, with the
     numbers plugged in (e.g. "smallest value on a 0.01 grid ≥ max(1.25 × reference worst,
     positive-variant worst) = max(0.180, 0.197) → 0.20");
   - re-check it after every recalibration;
   - the fits behind the rule cover the **whole stated class**: hidden specifications AND the class-edge
     specifications (reference >= 4 realisations each, alternatives >= 2). No correct method may exceed a bound
     anywhere in the class, and the README never discloses such a miss ("less precise at the corner"): the
     judge reads it as bounds that do not cover legitimate inputs (#392762 L2 2026-11-17, #404499 2026-11-11).
8. **Outcome-only grading** (no source inspection, no required method).

### C3. Trust boundary
1. Authorised verifier inputs only (declared artifacts; verifier-private data separate).
2. Independent recomputation (no agent-reported metric trusted).
3. Reward-channel and execution isolation (submitted code in an unprivileged subprocess; reward
   path locked; planted `reward.json`/`reward.txt` removed; the verifier writes the only reward).

### C4. Structure
1. Working-directory independence of `solve.sh` and the oracle.
2. Invoked / generated code paths absolute or PATH-resolved.
Plus (human review; protected zero since the L2 review of #393448): `test.sh` writes reward 0 first (before
anything can fail), arms an `EXIT` trap, and writes 1 only for pytest exit 0; every other path leaves 0 (status
other than 0/1 also exits non-zero). **Atomic replacement (failed #404444, L2 review 2026-11-10, tests - Structure 1):**
"deletes reward.txt before rewriting it, creating a narrow interval in which abrupt termination can leave the
authoritative reward missing ... Preserve the initialized reward until atomic final replacement". Every reward (the
zero, every re-publish, the verdict) is written to `reward.txt.new` and renamed onto `reward.txt` (`publish_reward`,
`mv -f -T`; `os.replace` in `_lock_reward_dir`); `reward.txt` is never deleted or truncated in place (`echo 1 >
reward.txt` truncates first) once written. `make_upload.py` refuses anything else.
3. **CTRF keeps every individual check (failed #393540, L2 review 2026-11-07, tests - Structure 1):** "the CTRF files
   aggregate 27 collected pytest cases into seven records, representing parametrized cases as retries". pytest-json-ctrf
   0.3.5 cuts node ids at "[" (`Report.process_retries`), so `@pytest.mark.parametrize` can never keep separate records;
   the summary then reads `tests: 7`. Use one test class per dataset (`_DatasetChecks` in the template). Check on the
   real image: `results.summary.tests` in `ctrf.json` equals the number of collected tests, and every name is unique.
   `make_upload.py` refuses `parametrize` in `tests/test_state.py`.

### C5. Environment: clean and complete
1. **Input-contract consistency**: promised paths exist in the agent image, case-exact;
   packages match the instruction.
2. **Answer isolation**: nothing answer-bearing reachable in the agent image
   (`environment_mode = "separate"`, build context `environment/` only).
Plus (human review): base images pinned by digest.

## D. Post-eval auto review (after both models failed)

### D1. Task clarity
Hard gate: usable trajectories exist. The instruction must be complete and precise, and the
trajectories must show the agents understood the intended task; failures must not trace to
ambiguous wording. Sub-checks (from the #381775 report, review #457603, 2026-10-15):
1. Conventions and definitions; 2. Hidden requirements (every verifier check has a basis in the
instruction); 3. Execution contract; **4. Identifiability**; 5. Thresholds and submittability;
6. Communication and consistency; 7. Trajectory misunderstanding.
**Identifiability failed on #381775 (score 4.5)** after both models failed pass5: "the form of G
is not given, imposes no tail or moment restriction ... $ G_0 = \delta_0 $ and
$ G_1 = (1-10^{-6})\delta_0 + 10^{-6}\delta_{100000} $ both satisfy the stated model; their means
differ by 0.10 ... The verifier's hidden distributions are much narrower than this agent-visible
class; that restriction is not disclosed." The reviewer builds two members of the *stated* class
that the data cannot tell apart but whose scored values differ by more than twice the tolerance.
Rules:
- Every object whose form is "not given" (a distribution, a function, a hidden process) must come
  with a **disclosed quantitative restriction** (a moment bound, a tail or support bound, a floor
  or a ceiling) that every generated set satisfies with margin. Pick bounds loose enough that they
  reveal nothing about the form (#381775: SD of $ G $ at most 0.5 against 0.22–0.28; mass outside
  $ [-3, 3] $ below $ 10^{-6} $ against at most $ 3.4 \times 10^{-7} $).
- Before upload, attack the stated class yourself: try a tiny far mass, a heavy tail, a
  near-degenerate or a high-frequency perturbation of every free object, and check that the scored
  quantity cannot move by more than the tolerance without a visible change in the data at the
  stated sample size.
- **Shift attack (found on #382876, 2026-10-17):** when an unknown function may be zero somewhere
  (e.g. a relative risk "of unknown form" over the days of an exposure window), try moving the
  event time by a whole unit and the delay the other way. On #382876, risk 0 on the arrival day
  versus risk 0 on the departure day with an incubation one day longer gives identical data and
  medians 1.0 day apart. A floor (e.g. "every value is at least a tenth of the largest") or a
  stated anchor removes the exact equivalence; then check numerically that the residual near-
  equivalence moves the scored value by less than the tolerance.
- **Coarsening attack (failed #382876 post-eval, Task Clarity 4.5, 2026-10-17):** when times are
  recorded by day (or any bin), a density of unrestricted form is seen only through its bin
  probabilities, so two densities differing by period-one-bin oscillations (or a narrow spike vs
  two spikes with the same mean) are indistinguishable even with unlimited data. "Smooth on the day
  scale is standard practice" and "the hidden truths are smooth" were rejected as rebuttals. Fix:
  disclose shape restrictions and compute the exact worst case (MILP: unimodality via binary
  side-of-peak indicators). On #382876 unimodality + slope bound was NOT enough (0.24 / 0.51 d vs
  tolerances 0.20 / 0.45); adding a curvature bound $ |f''| \le 0.4 $ was (0.17 / 0.37 d). Check
  every generated set satisfies each bound (Weibull with shape < 3 has unbounded $ f'' $ at 0:
  restrict the range). Template: `dev/shared/identifiability_example.txt`.
- The README carries an **Identifiability** paragraph: the identification result, the disclosed
  restrictions, the bound they imply (with numbers), shipped evidence that every set satisfies
  them, and the calibration showing attainability. `tools/make_upload.py` refuses a README without
  it.

### D2. Test failure attribution
Hard gate: usable run evidence. Every model failure must be **fair**: caused by the model
(accuracy, timeout under a stated limit), not by a task defect (contract mismatch, unstated
limit, brittle oracle or tolerance).

### D3. Requirement coverage
Failed on #381730 (review #430645). The feedback text was cut off in transmission; **obtain it
from the author** and record the sub-checks here.

Sub-checks seen on #392871 (2026-10-19, FAIL on "Prohibited actions and hygiene"): output artifact
presence/format, structural/schema, value domain, field formats, ordering, numerical thresholds, derived
quantities, determinism, **prohibited actions and hygiene**, explicitly un-graded requirements,
process-only constraints. The reviewer constructs a "concrete, undetected violation path" for every
prohibition in the instruction. The package allowlist ("use only the standard library and numpy, scipy,
pandas, numba") failed because the verifier image also holds pytest, so an estimator importing pytest
passed. Fix (`tools/make_upload.py` refuses without it): launch every program with `_runner_env` →
`ALLOWLIST_GUARD` as sitecustomize, add `test_package_allowlist`, and the controls `unlisted_package` /
`direct_dependency` (expected 0). Reference: `dev/shared/verifier_template/test_state.py`.
**Superseded (Test Accuracy FAIL on #404444, Pass@1 Reward Validation AR 2026-11-10, score 4.5):** "submitted code
can launch python3 -S, add the installed site-packages path, and import an otherwise forbidden package ... a
numerically passing submission can violate an explicit dependency requirement and still receive reward 1". Any
in-process guard can be skipped (`-S`, `-I`, `sys.meta_path` edits, file-path loaders, zipimport); and removing read
permission is not enough (an untraversable directory still imports as an empty namespace package). The enforcement is
now the kernel: `tests/isolate_packages.py` (template) moves every distribution outside the Requires-Dist closure of
numpy / scipy / pandas / numba into root-only `/opt/verifier-site` at image build, makes the bundled `ensurepip`
wheels root-only, and root's pytest finds them through `PYTHONPATH`. The dependencies (`llvmlite`,
`python-dateutil`, `six`, `pytz`, `tzdata`) must stay readable, so the instruction permits them by name and
`direct_dependency` expects 1. The probe checks that the runner sees exactly the permitted distributions and tries
every bypass; controls `site_bypass`, `isolated_bypass`, `guard_strip`, `ensurepip_wheel` (expected 0) scored 1 on
the old verifier. `make_upload.py` refuses the old layout.

### D3b. Test accuracy (calibration of the gates; #392871 FAIL x2, 2026-10-19)

The reviewer reads the shipped evidence adversarially: any record showing a scientifically defensible fit
of a fixed hidden file with an error beyond a tolerance fails Test Accuracy ("the gate can reject a
defensible fit"), even if the reference passes. Seen: a factor-pair profile scan of hidden_6 with pairs
inside the 2-df 95% region (threshold 3.0) giving median errors 0.21–0.55 against 0.20; an independent
method or roster model missing a file by 0.002; an independent method's calibration error above a gate.
- [ ] For every hidden file and every scored quantity, a profile-likelihood scan of the quantity itself
      (quantile fixed at truth ± tolerance, everything else maximised) shows both boundary points ≥ 3.0
      units worse than the best fit. Ship it (`profile_quantiles.py` + log). If a file fails, change its
      data (more informative design), not just the tolerance.
- [ ] The reference passes with the whole stated class free (no reliance on BIC choosing the true "no effect").
- [ ] The independent correct method passes every calibration replicate with margin (≤ 1/1.2 of the gate).
- [ ] No shipped record shows a plausible fit beyond a tolerance; no roster model / stand-in near a gate.

### D4. (others)
Further post-eval dimensions were cut off in transmission; add them here when available.

## E. Human-review findings that are not auto-review dimensions (keep checking)

- README claims must be backed by **shipped** evidence (`solution/evidence/`).
- No personal information in `task.toml`; no `authoring/` folder; no caches in the upload.
- Upload contents exactly: `environment/ tests/ solution/ task.toml instruction.md README.md`.

- **Temporary-file wording (failed Coverage on #392739, auto review 2026-10-18):** "temporary files must go
  in the working directory or /tmp" is a requirement with no failing verifier path (the verifier deletes
  runner files anywhere but never rejects them). Write "temporary files can be written to ...".
  `make_upload.py` refuses "temporary ... must".
