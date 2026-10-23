# Task #393545 — amr-mixed-boundary-composite-conduction-solver (PROJECT_LOG)

The platform id #393545 previously held the animal-bout task (v1-v4); that task was deleted from the repo on
2026-10-23 (commit e21254b) at the author's request, and the id is reused for this task. The review lessons
recorded in CLAUDE.md / make_upload.py under "#393545" refer to the old task.

## 1. Origin and design (2026-10-23)

The author asked for a task "highly similar" to the public TB-Science task
`tasks/mathematical-sciences/applied-mathematics/amr-poisson-optimize` (harbor-framework/terminal-bench-science),
slightly changed, with no model trials (credits exhausted, deadline). Kept: the problem class (finish the
conservative coarse-fine coupling of a two-level AMR variable-coefficient Poisson solver from a written spec,
then make the batched numpy solve fast; graded on held-out sources by residual plus a live wall-time ratio to a
reference solver). Changed:

- size: base 64, patch (8,120, 8,120, 24,104), 1,140,224 unknowns (upstream base 96, 3.49M; its verifier
  needs 12 GB, this laptop's Docker VM has 2 GB);
- boundary conditions: u = 0 on x = 0, 1 only; zero flux on the four other faces (upstream: Dirichlet on all six);
- field: new generator plan and seed ("chain22", 22 components, 8 chained clusters, 6 crossing C-F planes);
- sources: per-source width in [1/64, 1/32] and signed Q in [0.25, 2] (upstream fixed sigma, Q = 1);
- 1 CPU for both agent and verifier; kernel-enforced no-native-code lock (seccomp: PROT_EXEC mappings and
  execve refused after start-up) instead of upstream's source scan; solver dir: .py only, <= 1 MB;
- verifier written from scratch on the repo's isolation scaffold (#393490): reference-free residual against an
  independent COO assembly (no E2-vs-reference gate), interleaved timing, every candidate run graded;
- the shipped baseline lumps Dirichlet terms on all six faces (unflagged: "has not been checked against the
  definition above"), so it disagrees with the stated boundary conditions (default-attractor crux).

`public_overlap` in task.toml discloses the adaptation. **Similarity risk:** the platform's Similarity check
searches the official TB-Science repository; a near-duplicate may fail it.

## 2. Oracle

`solution/amr_poisson3d.py` = upstream oracle adapted: Dirichlet lumps only on DIRICHLET_AXES, K-cycle depth
switch keyed to base_n (64), hierarchy 64 -> 32 -> 16 -> 8, new CLI (`--problems`, `--output`), sources read with
exactly five keys. 15-17 outer iterations per source, fresh rho2 2e-10 .. 8e-10.

## 3. Controls and calibration

Real verifier image (`dev/task-393545/controls/run_controls.sh`, `docker run --cpus=1 --memory=4096m`), two
streams in parallel (timings of the second batch inflated by the parallel load; ratios are interleaved so they
stay comparable). Oracle graded alone: 21/21, self-ratios 0.92-1.11. Control run: oracle 0.98-1.02, param variant
1.01-1.19, plain-aggregation first coarsening 0.80-1.29 (all reward 1); plain-aggregation K-cycle 4.43-6.43
(reward 0); every wrong-operator, contract and isolation control reward 0 as expected (table in README).
Skipped for the deadline: Harbor oracle run, controls baseline_shipped and jacobi_fast (both can only time out).
The arithmetic-mean C-F variant is identical to the oracle on this field (no beta jump lies on a C-F plane) and
was dropped.

## 4. AI-assistance disclosure

instruction.md, README.md and all code were drafted by Claude when the author asked for the task to be completed
end to end (CLAUDE.md says the author writes instruction.md). The author should review or rewrite instruction.md
and must disclose the AI drafting in the submission form.

## 5. Not run (author's decision)

Blind / model trials: not run (credits). pass5 robustness is unproven by trials.

## 6. v1 submitted 2026-10-23 -> Task Data Validation AR FAIL 4.3 (Similarity + Writing quality)

- **Similarity (hard gate no-public-instruction-match): FAIL.** "The flagged public instruction specifies materially
  the same task: speed up a two-level, high-contrast composite-grid solver by adding the same coarse-fine subface
  coupling, then solve Gaussian-source batches to a 1e-8 residual within a 1.4x reference-time bound. Changed grid
  dimensions, boundary conditions, paths, and source-field names do not make the underlying instruction distinct."
  Root cause: the TASK (objective + deliverable + gate) was the public one; rewording cannot fix it.
- **Writing quality checks 1-2: FAIL** on method narration/hints: "builds its data structures once per run" (reference
  description) and "assembles the same-level faces in slow plane loops ... Jacobi-preconditioned conjugate gradients"
  (starting-point description).

**Fix (author chose "Redesign", 2026-10-23): v2 = amr-composite-effective-conductivity.** New objective: k_eff (flux
through x = 0 with u = 1 / u = 0 on the x faces, insulated elsewhere) of eight UNSEEN fields per dataset, given as box
lists (conducting 1e2-1e5 and insulating 1e-4-1e-2 inclusions, 30-80 boxes, chains with one-coarse-cell necks). No
starting code, no Gaussian sources, no reference-time ratio: absolute 120 s per dataset, 1 CPU. Tolerance: relative
1e-6. Truth: offline, independent COO assembly solved by flexible CG (reference MG as preconditioner only),
certified by independent rho2 <= 2e-10 and flux in = flux out to 1e-9 (pyamg SA was too slow). The instruction has no
description of any solver (fixes Writing quality 1-2). Lesson for every task: **never base a task on a public
TB-Science task; the Similarity judge compares the objective and gates, not the wording.**

## 7. v2 AR (2026-10-23): Similarity PASS; Writing quality check 1 + Output contract check 10 FAIL -> v2.1

- Check 1: "The helper /root/problem/field3d.py ... both are optional" = removable agent-environment narration. Root
  fix: the helper modules are no longer part of the environment (the instruction defines everything); the reference
  ships its own copies in solution/ and solve.sh copies them into /root/solver. Verifier no longer installs /root/problem.
- Check 10: variant 9 ("The task is solved only if ...") again "does not state a binary outcome". New sentence (variant
  10): "The task has exactly two possible results, solved and unsolved; the task is solved only if every listed bound
  holds on each of the four additional datasets." Names both end states, no grading word, no restating clause.
  Add to the CLAUDE.md / make_upload.py ledger: v9 check-10 FAIL on #393545 (2026-10-23).
- Oracle re-check with the new packaging timed out on dataset 4 at 120 s under machine load (other datasets 52-71 s vs 39-50 s alone): limit raised to 240 s (v2.1).
- v2.1 AR (2026-10-23, 4.7): only Evaluation framing FAIL, on variant 10 ("presents the all-bounds requirement as a
  solved-or-unsolved judgment"); Writing quality and Output contract PASS. Variant 11 = the framing judge's own rewrite
  ("The deliverable must meet every listed bound on each of the four additional datasets; there is no intermediate
  result between solved and unsolved.", "result" for its "outcome"); make_upload.py accepts it (uncommitted edit in a
  shared file: commit it with the other sessions' make_upload changes).
- v2.2 AR (2026-10-23, 4.7): only Evaluation framing FAIL again, on variant 11 ("no intermediate result between solved
  and unsolved" = all-or-nothing framing); Output contract PASS. Variant 12 = that judge's rewrite, VERBATIM: "The
  deliverable must meet every listed bound on each of the four additional datasets; meeting only some bounds does not
  satisfy the task." Accepted by make_upload.py (uncommitted shared-file edit). Lesson: the framing judge rejects any
  "solved/unsolved" wording; the check-10 judge rejected requirement-only sentences that never mention the task.
- **v2.2 AR (2026-10-23): ALL CHECKS PASS** (variant 12 passed Evaluation framing and Output contract check 10). Platform copy registered with --mark-uploaded.
