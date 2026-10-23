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
