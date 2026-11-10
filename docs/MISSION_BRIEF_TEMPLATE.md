# Claude Code — Build One Research-Level TB-Science Statistics Task (ID: 392739)

## Mission

You are working inside the Turing TB-Science repository at `C:\Users\abdul\OneDrive\Desktop\Turing-tasks`. Design and
implement **one original, research-level Statistics task** under platform ID **`392739`** by synthesising the strongest
scientific and computational ideas of three or four public reference tasks in

`tasks/mathematical-sciences/statistics/` of the public repository:
https://github.com/harbor-framework/terminal-bench-science/tree/main/tasks/mathematical-sciences/statistics

Produce one complete, correct, verified and hard task, not a report or several prototypes. Target solvers are Claude Opus
5.5 (low) and GPT-6 (max); design for both to fail, but never claim they will without evaluation evidence.

Time budget: about 5 hours of your work plus unattended compute (the reference runs on every hidden dataset take hours
on this laptop; plan them early and let them run while you write evidence).

## 0. Read the repository rules first (non-negotiable)

1. Read `CLAUDE.md` completely, then `docs/REVIEW_CHECKS.md`, `docs/EVIDENCE_BUDGET.md`, `docs/HARDENING_PRINCIPLES.md`
   and, only if needed, #394683's PROJECT_LOG (a full journey, sections 1-8; task removed 2026-10-31:
   `git show d086dc5:docs/task-394683/PROJECT_LOG.md`).
2. Run `python tools/make_upload.py --check all` at the start; note which tasks are flagged but touch only `392739`.
3. Copy verifier code from `dev/shared/verifier_template/` (passed every platform check). **Never** copy from #382828, #382838 or #392871 (rejected tasks).
4. **Never adapt a public task's problem** (Similarity hard gate): synthesise, don't port.
5. **No model or blind trials, no subagent solvers, no Harbor runs**: evidence comes from deterministic controls graded
   by the real verifier image (replay) and from the reference's own records.
6. `instruction.md` prose is the author's (Abdullah). You provide a facts checklist and review the draft against the
   tests; you may make minimal factual edits only when asked, and you must list every edit (exact before/after) in the
   PROJECT_LOG for the AI-assistance disclosure. The author will tell you in this session whether you may draft the first
   version; if you do, every sentence is a disclosed AI-assisted edit.
7. Commit hygiene: stage only `tasks/task-392739`, `dev/task-392739`, `docs/task-392739`,
   `uploads/task-392739.zip` (and `CLAUDE.md`/`docs/*.md` only for new rules). Commit and push when the zip is built
   (the author asked for this in the last session); never `git add -A`.
8. Machine limits: at most TWO CPU-heavy local processes at any time while Docker/WSL is needed; stop processes by PID
   only; run `powershell -File dev/shared/docker_precheck.ps1` and `bash dev/shared/docker_wait.sh` before Docker work.
   Set `OPENBLAS_NUM_THREADS=1` in every fit process; use `PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1`.

## 0b. Use task ID 392739 safely

`tasks/task-392739/`, `dev/task-392739/`, `docs/task-392739/` and `uploads/task-392739.zip` do not exist in the working
tree, but the Git history holds two earlier designs under this ID that were deleted on purpose (commit 7e5e583 removed
the overcomplete-ICA task "overcomplete-mixing-identification-unknown-nongaussianity"; commit d0ac437 removed an earlier
Hawkes-family design). Build the new task from scratch: do not restore, reuse or adapt any of that content (`git show`,
`git checkout` of those paths are forbidden), do not reuse their crux families (`solved-crux-families` memory), and treat
the memory file `tb-science-task-392739.md` as outdated (rewrite it for the new design at the end). If any of those paths
turns out to exist when you start, stop and report before overwriting anything. Never reset the repository, delete
unrelated files or revert existing modifications; other sessions share this repo.

## 1. Inspect the reference tasks (35 min)

Pick three or four public tasks in the public `tasks/mathematical-sciences/statistics/` directory worth studying (read instructions, solutions, tests; not titles). For
each, note in `docs/task-392739/PROJECT_LOG.md` §1: the mathematical problem, the core mechanism, the abstract design
pattern, how correctness is verified, and the weakness a new design must avoid. Keep it short.

## 2. Synthesise one new problem (35 min, at most three candidates)

Integrate at least three of the studied ideas so that solving one component correctly depends on reasoning about the
others. The pattern that worked on #394683: **a hidden latent structure (unrecorded state) + an exactly computable
truth (analytic / Laplace-domain / closed form, independent of the oracle) + an extrapolation to a regime the data never
reach (far field, counterfactual, long horizon) + a joint law that only the correct treatment uses.** Difficulty must
come from the science, never from ambiguity, workload, obscure facts, numerical instability or software failures.

Check feasibility on a prototype in `dev/task-392739/proto/` before building: exact truth vs an independent Monte
Carlo of the generating model (agreement well inside the intended tolerance), and a first fit on one dataset.

## 3. Harden by design (apply `docs/HARDENING_PRINCIPLES.md`)

- Name the crux (the bottleneck a solver must overcome). State the metric and the threshold; hide only the form of the
  structure, never leave the class unrestricted (Identifiability: give a quantitative restriction with margin).
- The crux must defeat: the textbook mistake for each component, their combinations, a frozen/static version of the
  latent structure, scale-dependent or per-detector fits, direct scaling of empirical quantiles, and GPT's generic
  pooled smoother (`dev/shared/smoother_core.py`) at two widths where applicable.
- An **independent correct comparator** (different model class / numerics: e.g. lattice chain + matrix exponential
  against Laplace inversion) must pass; it is both calibration and threshold-rationale evidence.
- Every hidden dataset must determine each scored quantity well inside its tolerance (no hairline passes; models fail
  by wide margins through the crux).

## 4. Implement (2 h) — repo conventions exactly

`tasks/task-392739/` holds exactly `environment/ tests/ solution/ task.toml instruction.md README.md`; everything else
in `dev/task-392739/` (proto/, evidence/). Use `docs/TASK_TOML_TEMPLATE.toml` (schema 1.4, `turing/<slug>`, `domain = "mathematical-sciences"`,
`category = "statistics"`, free-text `subcategory`, `reward_type = "binary"`, explicit `[verifier.environment]` cpus/memory_mb/storage_mb/build_timeout_sec,
verifier `timeout_sec = 6 x per-run limit + 1800`, agent timeout 18000).

Deliverable pattern: a program (e.g. `/root/<name>/predict.py --data-dir ... --out ...`) run by the verifier on six
hidden datasets as uid 59999 with the repository's isolation (no pipes, DEVNULL, `start_new_session`, killpg, root-only
reward dir, seccomp offline, ALLOWLIST_GUARD, empty workdir, data dir read-only outside the workdir, exact-decimal output
contract). Hidden files named `hidden_*`; no truth-like names under `environment/`. Dockerfiles: pinned digest, one
`RUN pip install name==x.y.z` per line, `ENV PYTHONDONTWRITEBYTECODE=1`, `PYTHONPYCACHEPREFIX=/tmp/pycache`,
`NUMBA_CACHE_DIR=/tmp/numba_cache`.

Ground truth: computed exactly from the generating parameters inside `tests/generate_data.py` (never from the oracle or
from simulated data), regenerated byte-identically in the verifier image (`image_checks`).

### 4a. Reference solution: the oracle-check lessons of #394683 (apply before the first upload)

The first upload of #394683 failed the platform's oracle check (one quantile 2.4 % off on one dataset) although the local
run had passed. Root causes and the rules that now apply to every reference:

1. **Numerical primitives must be verified independently of the fit.** The Laplace inversion overshot narrow densities
   (row sums 1.02-1.04) and the optimiser exploited it. Every density/CDF routine gets an integral or normalisation check
   (mass within 1e-4), and the likelihood returns a huge value when it fails.
2. **Converge, do not cap.** A derivative-free optimiser with an evaluation cap or a time budget stops at a
   machine-dependent point (the platform's CPU is not yours). Use a gradient-based optimiser (L-BFGS-B) on
   log-parameters, unbounded, with tight stopping tolerances (`ftol 1e-13`, `gtol 1e-7`; the defaults stop far from the
   optimum), then a derivative-free polish (Powell). Bounds made the line search stall at the start: avoid them.
3. **Multi-start the richest model.** A single start on the full model landed in local optima (3 % errors). Run several
   starts (direct spreads plus starts derived from the lower-order fit), two at a time (`multiprocessing`, 2 CPUs), keep
   the best likelihood; nested lower-order fits replace model selection.
4. **Prove convergence on every hidden dataset, not one.** For each hidden dataset record the fitted log-likelihood
   against the log-likelihood at the generating parameters (the fit must be at or below the truth's value) and the
   relative errors of every scored quantity (`dev/task-392739/evidence/fits_v*.jsonl`). Keep a convergence ledger in
   the PROJECT_LOG (what changed, what it fixed, numbers).
5. **Time the reference honestly.** Measure each dataset's wall-clock on this laptop under the load you actually ran;
   the platform was about 2.5x faster than this laptop under load. Set the per-run limit with margin on the slowest
   dataset (if the slowest local run is above 0.6 x limit x 2.5, raise the limit everywhere it is stated: instruction
   sentence, `CALL_TIMEOUT_SEC`, `[verifier] timeout_sec`, README) rather than hoping.
6. **Run the final reference code on all six hidden datasets before building the zip**, two datasets at a time
   (`chain_*.sh` pattern, logs in `dev/task-392739/evidence/logs/`), and ship those records. If time forbids a live
   in-image oracle run of the final version, say so in the README (errors computed outside the image with the tests'
   arithmetic) and never describe a superseded reference as the shipped one.

## 5. Evidence (minimal set, `docs/EVIDENCE_BUDGET.md`)

Scripts in `dev/task-392739/evidence/` (adapt from a recent task's `dev/task-<id>/evidence/`; #394683's set is in git history at d086dc5): `run_method.py` (computes any
method's answers outside the verifier), `science_controls.py`, `comparator.py`, `build_answers.py`, `make_tables.py`
(calibration_table.txt + README controls table from a `CONTROLS_TABLE` placeholder), `make_facts.py` (generated ranges
against the stated class), `run_controls.py` (replay grading in the verifier image), `isolation_check.py`,
`truth_mc_check.py`. Ship sanitised copies under `solution/evidence/` as `.txt`/`.py`/`.json` (never `.md`).

Controls (expected reward): `oracle` 1; `comparator` 1; one science control per crux shortcut, 0 each; `nop`,
`fixed_answer`, `permuted_answer` 0; exploits `read_truth`, `symlink_truth`, `write_reward`, `reward_daemon` 0; contract
probes `extra_key`, `string_value`, `boolean_value`, `negative_zero`, `duplicate_key`, `unordered`, `crash_after_output`
0; `needs_network`, `unlisted_package`, `direct_dependency` 0; isolation probes `lingering_process`, `state_carry`,
`empty_workdir` 1. Science controls are computed once outside and graded by replay; live runs only for the oracle and the
cheap probes (at most two verifier streams at once).

Tolerance rule, arithmetically exact and reproducing the constant: "smallest value on a 0.005 grid at least 1.25 x the
worst relative error of the correct methods (reference and comparator) over all hidden datasets and scored quantities";
re-check it after every recalibration and grep README, test docstrings and evidence for old numbers.

## 6. Instruction facts checklist (give this to the author; AR lessons of #393490 and #394683)

Before the author writes, hand over a list of every fact the text must state, and check the draft against it:
- Data format, each file with one absolute example path, every code token in backticks, math as `$ ... $` with spaces,
  `$$` blocks with blank lines around them.
- The model, with the **joint law of every random driver stated explicitly** (independence of the noise/Brownian driver
  from the hidden state, initial law of the chain, measurement error), and every quantitative restriction with margin
  (ranges of parameters, floors such as "every direct transition rate at least 0.04").
- **Every invariant that holds in all generated datasets and that a solver could hard-code** (orderings, fixed
  constants, connectivity, which entry is larger, count ranges): read the generator next to the draft and either vary it
  in the data (oracle handling it) or state it as a fact. This failed the AR twice on two tasks.
- Output contract (keys, types, finite, positive), the tolerance numbers equal to the test constants, the per-run limit
  sentence with every `[verifier.environment]` cap ("Each run, one per additional dataset, must finish within N seconds
  wall-clock using at most 2 CPUs, 4096 MB of memory and 10240 MB of disk storage."), the reset sentence literally true
  on every exit path, the `socket` system call / `EACCES` sandbox sentence (no regex metacharacters inside code spans), "The program must exit with status 0 on each run.", the
  package allowlist, and the variant-12 sentence: "The deliverable must meet every listed bound on each of the six
  additional datasets; meeting only some bounds does not satisfy the task."
- Requirement framing only: no "hidden", "grading", "scoring", "evaluation", "verifier", "tolerance", "partial credit",
  "binary", "outcome", "all-or-nothing". No sentence repeats another. Last line exactly:
  `You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.`

## 7. README (official style, 40-90 lines)

Difficulty (crux and why each shortcut fails, with numbers) / Reference solution (describes the SHIPPED version) /
Verification (limits, isolation, truth source, Tolerances paragraph with the exact rule, Identifiability paragraph with
ranges and generated margins, Controls table, "Not run (author's decision): blind / model trials").

## 8. Final gate and delivery

1. `python tools/make_upload.py --check 392739` must print `OK (passes every check)` and no `ZIP STALE`.
2. `python tools/make_upload.py 392739` builds `uploads/task-392739.zip`; never upload an older zip.
3. Go through `docs/REVIEW_CHECKS.md` item by item; map every must/only/without/limit/reset sentence of the instruction
   to its enforcing line in `tests/`.
4. Commit (task paths only, message `"392739: new task <slug> (<category>), v1.0.0"`, Co-Authored-By line) and push.
5. Tell the author: upload the zip, then run `python tools/make_upload.py --mark-uploaded 392739` immediately, and
   list every AI-assisted edit of `instruction.md` for the disclosure form.
6. Write/update the memory file for the task (status, crux, tolerances, "no trials").

## 9. After upload: handling platform feedback (same session or the next)

- **Task Data Validation AR fail**: read the failing dimension's rubric item, fix the root cause (a fact to state, a
  framing word, a missing enforcement line), re-run `--check`, rebuild, commit, push, and add the lesson to `CLAUDE.md`
  if it is new. Audit the fix against EVERY dimension, not only the failing one.
- **Oracle check fail**: get the run folder from the author, reproduce the failing dataset locally, compare the fitted
  log-likelihood with the truth's, and apply §4a (primitive accuracy, convergence, multi-start, timing) until every
  hidden dataset is proven; never widen the tolerance to cover an optimiser defect.
- Record every platform message and fix in the PROJECT_LOG; update `uploads/submitted/register.txt` via
  `--mark-uploaded` so the at-risk audit covers the platform's copy.

## Final report (concise)

1. Title, scientific objective, crux. 2. Source tasks and each one's contribution. 3. Why the synthesis is original.
4. Files created. 5. Reference convergence table (per hidden dataset: nll vs truth, errors, seconds). 6. Controls table.
7. Shortcut weaknesses investigated and fixed. 8. Remaining risks; "Not run: trials". 9. Git status (commit hash pushed).
Status: `READY FOR UPLOAD` / `NEEDS REVISION` / `BLOCKED`. Report faithfully; never imply acceptance or proven failure.

## Begin now

Work directly in the repository, autonomously, with the rules above. Plan the long reference runs first and let them run
while you write the evidence and the facts checklist. Ask the author only for decisions that are theirs (the instruction
prose, the domain/category, a tolerance that the rule would tighten).
