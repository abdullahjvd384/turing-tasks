# Design and build one hard TB-Science task (reusable session prompt)

Distilled from the #392739 session (2026-10-28: two topics killed by cheap shortcut probes, a third designed, built,
calibrated, oracle-checked on the platform). Fill the three blanks, paste the kickoff at the bottom into a new session.

- **Task ID:** `<ID>` (claimed on the platform by the author)
- **Domain / category:** `<domain>` / `<category>` (one of the fixed pairs in `docs/TASK_TOML_TEMPLATE.toml`)
- **instruction.md author:** `<author writes it | Claude drafts it, every sentence disclosed>`

The idea is the core. Most of the session's value is decided in Phase 1; a weak idea cannot be rescued by packaging.

## Phase 0 — Rules and safety (15 min)

1. Read `CLAUDE.md` fully, then `docs/REVIEW_CHECKS.md`, `docs/EVIDENCE_BUDGET.md`, `docs/HARDENING_PRINCIPLES.md`,
   `docs/IDEA_GENERATION.md`, and the memory files `solved-crux-families`, `never-adapt-public-tasks`,
   `pass5-gate-pretest`. The full working journey is sections 3-4 of #392739's PROJECT_LOG (task removed 2026-10-30; read it with
   `git show c6ec8ca:docs/task-392739/PROJECT_LOG.md` only if needed).
2. `python tools/make_upload.py --check all`; touch only `<ID>`. If `tasks/task-<ID>/`, `dev/task-<ID>/` or
   `docs/task-<ID>/` exist, or git history holds an earlier design under this ID, stop and report; never restore,
   reuse or adapt earlier content under the ID.
3. Hard limits: no model/blind trials, no subagent solvers, no Harbor runs; never adapt a public task; **never
   derive the task from another task of ours** (Run Checks refused #392708 on 2026-11-02 as a re-skin of #393534:
   its model plus one crux; author penalised): own model, scored quantities, data files and estimator, instruction
   and code written fresh, `python tools/similarity.py <ID>` at most 50 % after the first drafts; never use
   #382828 / #382838 / #392871 as templates; copy verifier code from `dev/shared/verifier_template/`.
4. Machine: 2 physical / 4 logical cores, ~8 GB RAM shared with VS Code and the Docker VM (2 GB). At most two heavy
   processes while Docker is up; ONE when free RAM < 1 GB; kill by PID only; `OPENBLAS_NUM_THREADS=1` in every fit.

## Phase 1 — The idea (the core; 1.5-2.5 h, do not shortcut)

### 1a. Generate 3-5 candidates, each in one paragraph
For each: scored quantity, data the agent sees, the hidden mechanism, the crux (why the obvious analysis is biased),
the source of exact truth (known by construction from the generator), and the two independent correct methods you will
build. Reject immediately anything in `solved-crux-families` (NPMLE frailty + event-triggered visits; homogenization /
Stieltjes / analytic-continuation targets), and any candidate whose model or scored quantities repeat one of our
existing tasks (Hawkes with a hidden level and co-evoked clusters, cascades scored on a response matrix and its
spectral radius, poll-censored queues, ...): a re-skin fails the platform's similarity check.

**Physical premise first (#393545 AR FAIL, 2026-11-01):** for each candidate, list every generated time scale,
rate and magnitude next to its real-world range for the named mechanism, with a citation. A model carried across
domains must be rescaled to the new physics, not only re-unitised (a 600-ms power-law 'monosynaptic' kernel failed).

### 1b. The crux pattern that works (keep it unless you have a better one)
**The observation process depends on the hidden structure itself, and unobserved units still drive the dynamics.**
#392739: contact tracing detects the infections of *detected* infectors far more often than others, and undetected
infections keep transmitting. Properties that make this strong, and that every candidate should have:
- The bias looks exactly like signal (tracing clusters look like transmission), so a fitted standard model, simulated
  by the agent, reproduces its own data: the agent's self-checks cannot see the error (HARDENING_PRINCIPLES 2).
- Every textbook correction (rescale by the detection share, use only observed parents, ignore the mechanism) stays
  biased by a wide margin, in the same direction on every file.
- The correct treatment needs a modelling insight (here: the complete process is a six-type branching process with
  `B = kron(D, A)`, the unobserved block latent), not a trick, and admits two structurally different solutions
  (latent-event data augmentation vs exact second-order/spectral structure).
- The truth is a simple function of the generating parameters (a spectral radius), never estimated.
Other families of the same shape: selection that depends on the outcome's history, censoring driven by the latent
state, measurement that triggers further measurement, ascertainment through networks.

### 1c. Kill fast: run the cheapest generic attack on every surviving candidate BEFORE designing further
Homogenization died after hours of hardening because a generic method (rational continuation / duality geometric mean)
recovered the target; it should have died in 20 minutes. For each candidate, on a 1-file prototype in
`dev/task-<ID>/proto/`:
- the strongest *generic* estimator an agent would write without understanding the crux (nonparametric smoother,
  rational/AAA continuation, flexible regression, naive model + rescaling);
- if any lands within the intended tolerance, the candidate is dead. Record why in the PROJECT_LOG and move on.

### 1d. Go/no-go checks on the survivor (benchmark of ~8 files, varied parameters)
1. **Information wall:** fit with *complete* information (every latent unit observed). If even that is imprecise at a
   fair tolerance, the crux bias will be swallowed: choose a better-identified scalar target (#392739 scored the
   spectral radius, not the 9 matrix entries: entry RMSE 0.10 even with complete data) or more data per file.
2. **Identifiability of nuisances:** run the correct method from two opposite starts. If they disagree (b11: 0.37 vs
   0.51), a nuisance trades off with the crux. Fix by making the nuisance observable through a realistic data feature
   (#392739: flagged travel-imported cases), never by widening the tolerance. After the fix the starts agreed within
   0.0015 on six files.
3. **Shortcut margins:** every crux shortcut must miss on at least one file by at least 2x the intended tolerance.
4. Decide in writing (PROJECT_LOG section "go/no-go") with the numbers. Give the author a short summary in plain words.

## Phase 2 — Build in parallel (start the long runs early)

1. **Two parallel streams (forks), started together with explicit scope:** stream A the reference (latent / likelihood
   based), stream B the independent comparator (different model class and numerics). Give each the data contract, the
   CLI, the allowed packages, "kill only your own PIDs, at most 2 processes, no commits". When a design changes, stop the
   streams' old queues by PID; a stale queue kept running a dropped control in #392739.
2. **Generator** `tests/generate_data.py`: specifications with pre-registered seeds, truth computed from the generating
   parameters, every text file written with `newline="\n"` (Windows CRLF broke byte-exact regeneration in the image).
   Hidden files `hidden_*`; no truth-like names under `environment/`.
3. **Validate the SPECIFICATIONS before fixing the suite:** run both correct methods on several fresh realisations
   (seed + 1000 k) of each spec. If both show the same-sign error on one spec, it is sampling error: change the
   specification for ALL files (#392739 tripled the importation rates), never swap a realisation. README describes only
   the shipped suite; the history goes in the PROJECT_LOG.
4. **Job queues from minute one:** `calibrate.py` (reference k = 0..5, comparator k = 0..2 on every hidden spec) and
   `run_method.py` for every method on every file, as two queues (`jobs_a.txt`, `jobs_b.txt`). Write the instruction,
   README, evidence scripts and verifier while they run. Report progress to the author in simple words with time left.
5. **Verifier:** copy `dev/shared/verifier_template/` (isolation, seccomp, ALLOWLIST_GUARD, root-only reward dir, Decimal
   contract) and adapt names and keys only.

## Phase 3 — Calibrate, control, prove

1. **Tolerance:** 1.25 x the worst |error| of the two correct methods over all calibration fits, rounded up on a 0.005
   grid; write the rule with exact arithmetic in `test_state.py`, README and `calibration_table.txt`.
2. **Science controls** (computed once outside, graded in the image by replay, keyed by SHA-256 of the data file; re-key
   if files are regenerated): one per crux shortcut, plus the **generic smoother at five widths** spanning the problem's
   time scales. Two widths are not enough: in #392739 the error changed sign between 7 and 30 days, so 15, 20 and 45 were
   needed to show that no single width passes (zero-crossing widths differ by file). Note in the PROJECT_LOG any control
   that lands inside on some files (fixed_answer passed 2 of 5; the 30-day smoother 3 of 5).
3. **Image checks:** byte-identical regeneration of hidden and development files, isolation exit-path check, live oracle
   in the image (record total seconds against the per-run limit), all replay/exploit/contract/isolation controls in two
   streams (`CONTROLS_OUT` per stream, merged afterwards).
4. **Facts file:** every stated range against the generated values (`facts.py`), so every instruction sentence about the
   data is checkable.

## Phase 4 — Instruction, README, gate, deliver

1. Instruction: facts checklist in `MISSION_BRIEF_TEMPLATE.md` section 6 (joint law of every random driver, every
   invariant a solver could hard-code, limits sentence with every cap, requirement framing, variant-13 result sentence,
   required last line). If Claude drafts it, list every sentence for the disclosure in the PROJECT_LOG.
2. README 40-90 lines: Difficulty with each shortcut's numbers / Reference solution (shipped version, runtime) /
   Verification (tolerance rule, Identifiability argument, controls table, "Not run: trials").
3. `make_upload.py --check <ID>` OK, build the zip, `--mark-not-uploaded <ID>` until the author uploads, commit task
   paths only (never `git add -A`), write the task memory file and a MEMORY.md line.
4. Tell the author: review/disclose the instruction, upload, then `--mark-uploaded <ID>`; list the open risks honestly
   (no trials; any control within 0.01 of the tolerance on some file).

## Kickoff (paste into a new session)

```
Task ID <ID>, claimed on the platform. Domain/category: <domain>/<category>. instruction.md: <author writes it | you
draft it and list every sentence for disclosure>. Follow docs/TASK_DESIGN_PROMPT.md from Phase 0 to Phase 4 with
maximum safe parallelism. The idea is the most important step: generate candidates, kill each with the cheapest generic
attack before designing further, run the go/no-go checks, and report the chosen idea to me in simple words before the
build. Then build, calibrate, run every control in the verifier image and deliver a zip that passes
make_upload.py --check. Give me short status updates in plain words with the time remaining.
```
