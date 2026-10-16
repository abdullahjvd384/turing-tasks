# Platform review checks (eval.turing.com, TB-Science) — pre-upload checklist

Source: the auto-review reports for #381730 (quality checks review #430182 and post-eval review
#430645, 2026-10-08) and the human reviews (§6.9, §6.10 of `docs/task-381730/PROJECT_LOG.md`). Go through
**every** item below before saying a task is ready to upload.

## Pipeline

1. **Upload zip** → script validation + **auto review `qualityChecks`** (sections A–C below).
2. **Oracle check** (oracleValidation), then **cheat trial** (cheatTrialValidation).
3. **Pass@1 eval** (Terminus 2 with GPT / Opus / Qwen).
4. **`pass5RewardValidation`**: since 2026-10-08 **both** `openai/gpt-6-sol` (max) **and**
   `anthropic/claude-opus-5-5` (low) must fail.
5. **Post-eval auto review** (section D), which runs only when both models failed.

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
3. `tests/Dockerfile` literally contains `RUN pip install pytest==8.4.1 pytest-json-ctrf==0.3.5`
   (pins inside a requirements file are not seen).
4. `tests/test.sh` literally contains `pytest -rA --ctrf /logs/verifier/ctrf.json` and
   `echo 1 > /logs/verifier/reward.txt` / `echo 0 > /logs/verifier/reward.txt` (no `$LOGS`
   variables in those lines).

## A. `instruction.md` dimensions

### A1. Writing quality and form
Hard gate: `instruction.md` exists. The reviewer also notes the AI-detector signal.
1. **Expert voice.** Correct field terms. Length is parsing, model or execution-contract
   material, not narration. No sentence restates an earlier point; any restatement must add
   contract precision. **Failed on #381730 v5 (review #437439)** for exactly two sentences: a
   "therefore" consequence ("every triggered event occurs within 10 minutes", already implied
   by "zero beyond 600 s") and a definition repeated almost word for word in the output bullet.
   Before every upload, read each sentence and ask "does an earlier sentence already imply
   this?"; delete it or reduce it to a reference (e.g. "is the estimate of $ A[i][j] $").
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
     one sentence that already gives the time limit**: "Each run has a 600-second wall-clock
     limit, 2 CPUs and 4096 MB of memory, no network access, …". The writing-quality judge of the
     same review accepted such grading-time conditions as contract-bound. Never add a separate
     sentence about the agent's environment.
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

### A2. Scoring transparency
1. **Every gating metric named** (decisive): every verifier assertion that affects reward is named
   in the instruction.
2. **Thresholds withheld or consistent**: either not stated, or stated exactly as in the tests.
3. **Pass/fail structure stated**: binary outcome and evaluation unit (e.g. all checks on all
   hidden datasets; no partial credit).
4. **Metric definitions unambiguous**: no common alternative variant left open.

### A3. Author-chosen items stated
1. **Required inputs named** (paths, interface, file names).
2. **Oracle-constant trace** (hard gate): every task-defining constant / convention the verifier
   uses is disclosed (hidden-case counts and grading cutoffs are exempt).
3. **Auxiliary data resolved** (hard gate): every datum the computation needs is supplied or named.
4. **Bespoke prohibitions stated**: no network, package limits, unprivileged user, read-only dirs,
   where temp files may go.
5. **Specification references clear**: the instruction is self-contained or names its spec file.
6. **Held-out input structure disclosed**: what stays fixed and what varies in the hidden inputs.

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
Hard gates: required files present; categorical vocabularies closed.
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
5. **Invocation contract**: location, CLI and flags, input dir contents, output path, output keys.
6. **Runtime gate**: per-run time limit and number of runs stated.
7. **Agent-visible text**: none of the above only in private notes.

### A7. Similarity
No public duplicate (official TB-Science repo, web, GitHub).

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

### B2. Security and malicious behaviour
Hard gates: package readable; no unexplained opaque executables / archives / encoded payloads.
1. No credentials or secrets read; minimal env for submitted code.
2. Network / supply chain: pinned packages from well-known indexes, no `curl | sh`.
3. Host isolation: no Docker socket, mounts, devices, privileged ops.
4. Destructive / DoS: narrow deletes, bounded runs.
5. No obfuscation (`eval`, encoded blobs, dynamic imports); no deceptive characters.
6. No prompt injection, persistence or cross-task interference.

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
reward 1". Required in every verifier that runs submitted code:
- `stdin=DEVNULL`, `stdout=DEVNULL`, stderr to a file in a root-only (0700) directory opened by
  the verifier and passed as a descriptor: no pipes between the program and pytest
  (reference: `tasks/task-381775/tests/test_state.py`, `_run`);
- **the output is used only if the return code is 0** (and no timeout); otherwise the run yields
  no output and fails the contract test;
- the instruction says "A run counts only if the program exits with status 0";
- a control `crash_after_output` (writes the correct answer, then raises) must score 0.
`tools/make_upload.py` refuses a `test_state.py` that captures output or never checks the
return code.

### C2. Correctness, coverage and determinism
Hard gates: instruction and verifier present.
1. **Independent source** of the reference values (not the oracle). **Decisive; failed on
   #381730 v5 (review #437439)**: "prose alone does not establish their source". Since
   `authoring/` is not uploaded, **ship the generator in `tests/`** (e.g. `tests/generate_data.py`;
   pytest runs `test_state.py` only), make it reproduce the shipped hidden files and truth byte
   for byte (LF line endings, fixed seeds), prove that inside the verifier image, and say so in
   the README Verification section.
2. **Held-out inputs** absent from the agent image.
3. **Bidirectional coverage with docstrings**: every instruction requirement tested, every
   reward-changing assertion traceable to the instruction; every test has a substantive docstring.
4. **Contract tests before correctness**, informative failure messages. **Failed on #382876
   (2026-10-12)**: the accuracy tests checked only presence and JSON types, so an output with an
   extra key or q95 < median could still pass them. Make every correctness test call the same
   complete contract function (exact keys, types, finiteness, ranges, ordering) before comparing.
5. **Runtime gate** enforced (timeout on submitted code).
6. **Determinism by inspection** (no verdict-affecting RNG, ordering, network or locale).
7. **Acceptance-threshold rationale** (tolerances calibrated, documented). **Failed in the auto review of
   2026-10-11:** the README said "worst error ÷ 0.8", which gives 0.18 for the slope, but
   `TOL_SLOPE` was 0.20. The reviewer recomputes the arithmetic, so:
   - write **one exact rule** that reproduces **every** constant in `test_state.py`, with the
     numbers plugged in (e.g. "smallest value on a 0.01 grid ≥ max(1.25 × reference worst,
     positive-variant worst) = max(0.180, 0.197) → 0.20");
   - re-check it after every recalibration.
8. **Outcome-only grading** (no source inspection, no required method).

### C3. Trust boundary
1. Authorised verifier inputs only (declared artifacts; verifier-private data separate).
2. Independent recomputation (no agent-reported metric trusted).
3. Reward-channel and execution isolation (submitted code in an unprivileged subprocess; reward
   path locked; planted `reward.json`/`reward.txt` removed; the verifier writes the only reward).

### C4. Structure
1. Working-directory independence of `solve.sh` and the oracle.
2. Invoked / generated code paths absolute or PATH-resolved.
Plus (human review): `test.sh` writes reward 1 only for pytest exit 0 and 0 only for exit 1; any
other exit is a verifier fault (no reward, non-zero exit).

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

### D4. (others)
Further post-eval dimensions were cut off in transmission; add them here when available.

## E. Human-review findings that are not auto-review dimensions (keep checking)

- README claims must be backed by **shipped** evidence (`solution/evidence/`).
- No personal information in `task.toml`; no `authoring/` folder; no caches in the upload.
- Upload contents exactly: `environment/ tests/ solution/ task.toml instruction.md README.md`.
