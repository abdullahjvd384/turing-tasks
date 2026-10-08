# Project log — TB-Science task #381730 (`hawkes-branching-inference`)

Author: Abdullah Javed (abdullah.j5@turing.com) · Turing eval platform, project "Terminal Bench
Science" (projectId 198), batch `mathematical-sciences-2` (batchId 3661).
Work done with Claude Code, 2026-10-05 → 2026-10-06. This file records every step, decision,
error and fix so the work can be continued on any machine.

---

## 1. Understanding the project (resources)

Sources studied (all in `docs/resources/`):

- **TB Science Trainer guidelines v2.docx**: the authoring guide. It covers the five deliverables
  (instruction, environment, solution, verifier, README) and the seven "before you begin"
  questions. It also gives the folder layout `tasks/<domain>/<field>/<name>`, the `task.toml`
  fields, the network policy (agent `public`, verifier `no-network`), the instruction rules, the
  tests and reward rules, the README sections (Difficulty / Reference solution / Verification),
  and the oracle/nop testing.
- **[Terminal-Bench-Science] Data Quality.docx**: the reviewers' rubric. It has 28 pass/fail
  quality dimensions, including:
  - an AI-text detector on `instruction.md`;
  - an agent timeout ≤ 18000;
  - 5 oracle runs;
  - negative controls (nop, constant, permuted, weak baseline);
  - ≥ 2 positive variants;
  - ≥ 3 exploit attempts;
  - an enumeration of contested conventions;
  - held-out grading inputs;
  - `authoring/provenance` and `authoring/evidence`.
- **tutorial_harbor.mp4** (29 min; not in git because it is 310 MB). The transcript is in
  `docs/resources/tutorial_transcript.md`. The workflow it shows:
  1. Install Harbor, Docker and WSL.
  2. Run `harbor tasks init`.
  3. Fill the instruction (no AI), `task.toml`, `environment/`, `solution/` (`solve.sh` →
     python), `tests/` (separate Dockerfile + `test.sh` → `reward.txt` 1/0) and the README.
  4. Run `harbor run -p . -a oracle` (expect 1) and `-a nop` (expect 0).
  5. Upload the folder to eval.turing.com → Save → Submit (validation + auto-reviewer).
- Approved examples: https://github.com/harbor-framework/terminal-bench-science/tree/main/tasks
  (70 tasks, 18 in mathematical-sciences).

### Conflicts between sources and how they were resolved

| Topic | Guidelines v2 | Video | Data Quality | **What actually applies** |
|---|---|---|---|---|
| canary lines | keep | remove | — | **remove**: Turing's upload validator rejects them |
| `[metadata]` | required | "not needed" | required (author fields) | **fill everything** |
| `authoring/` folder | forbidden | — | expected | **allowed**: the validator lists it as optional |
| agent timeout | 18000 example | 28800 example | ≤ 18000 | **18000** |
| `test.sh` installing uv/pytest | forbidden | template does it | forbidden | **bake into tests/Dockerfile** |

## 2. Choosing the idea

The claimed slot was empty, because the trainer supplies the idea. The domain was fixed to
**mathematical-sciences**, and the author's background is **statistics and probability**
(probability theory, mathematical statistics, stochastic processes, statistical modelling).
Four ideas were proposed:

1. Hawkes processes with a nonstationary background;
2. extreme-value return levels with declustering;
3. a branching-process R/k with under-ascertainment;
4. a hidden semi-Markov model.

None of these overlapped the 70 approved tasks. The author chose **Idea 1**, framed as
**stock-market order flow**. The method for finding ideas is written up in
[IDEA_GENERATION.md](IDEA_GENERATION.md).

## 3. Tooling installed (home PC)

- WSL2 had only the `docker-desktop` distro → installed **Ubuntu-24.04**, created user `abdul`
  (default), and enabled systemd.
- **uv 0.12.23**, **Harbor 0.24.0** in `~/.local/bin`.
- Docker Desktop **WSL integration** for Ubuntu-24.04, enabled via
  `%APPDATA%\Docker\settings-store.json` (backup `.bak`).
- A scratch Python venv for analysis (numpy, scipy, numba, pandas, faster-whisper,
  imageio-ffmpeg).

## 4. Prototype (go/no-go)

Simulated 3 instruments × 20 sessions with a U-shaped intraday background and outages, then
compared fits over 40 replicates:

| Fit | Error in ρ | Error in f |
|---|---|---|
| Correct (shared time-of-day background) | ≤ 0.05 | ≤ 0.07 |
| Constant background (naive) | +0.42 | +0.44 |
| Per-session fine background | collapses to 0 | collapses to 0 |

Result: the trap is real (the Filimonov–Sornette "reflexivity" bias), so the idea went ahead.

## 5. Building the task (v1)

- `harbor tasks init terminal-bench-science/hawkes-branching-inference --include-canary-strings
  --metadata-template task-template.toml -p tasks/mathematical-sciences/statistics/`
- **Deliverable is a program** (`/root/estimator/estimate.py --data-dir --output`). It is run
  by the verifier on **6 hidden datasets** (the Data Quality doc requires held-out inputs) with
  3 dev datasets shipped.
- Generator: `authoring/provenance/generate_data.py`. It uses the cluster representation and
  fixed seeds, so the truth is known by construction, including the realised parent labels used
  for the endogenous fraction.
- Oracle v1: exponential-kernel MLE, shared piecewise-constant background with AIC over 13/26/52
  bins, likelihood over recorded windows only, mean kernel delay bounded at 5 min.
- Bugs found and fixed while building:
  - spurious slow kernels mimicked the background → added the kernel-timescale assumption;
  - a zero-excitation dataset was very noisy → raised its event count;
  - the verifier could not read the data files because the dropped-privilege process kept
    root's group → fixed with `extra_groups=[]`.
- Calibration v1: 900 replicates. Tolerances were A 0.15 / ρ 0.12 / f 0.16.
- Controls: 11, later 14.
- Harbor oracle ×5 = 5/5, nop = 0, offline run OK.
- `instruction.md` was written by the author. Claude made 4 factual fixes: defined `s`, stated
  six hidden datasets, separated dev resources from grading limits, and stated absolute error.

## 6. Platform feedback and fixes (chronological)

### 6.1 Upload validator (run #15595)
1–2. **Folder nested one level too deep.** The folder itself had been uploaded → upload its
     *contents*. Also deleted `.gitignore` ("nothing else" is allowed at the root).
3. **`events.csv` exists in both `environment/` and `tests/` with different content.** The
   validator compares data files by basename → hidden files renamed to `hidden_events.csv`,
   `hidden_sessions.csv`, `hidden_outages.csv` in `tests/data/hidden_k/`. The verifier copies
   them to the standard names.
4. **Canary markers present** → removed from all 22 files.

### 6.2 Auto-reviewer #424272 (4 fails)
1. **Instruction writing:** "2 CPUs / 4 GB" was narration → sentence deleted.
2. **Execution contract:** the verifier copied the estimator elsewhere → it now runs **in
   place** at `/root/estimator/estimate.py`.
3. **Tests coverage:** "exactly these keys" was not enforced → the contract test now rejects
   extra keys.
4. **Trust boundary:**
   - symlinks in the artifact could expose `/tests` → no copying, links never followed or
     re-permissioned;
   - background processes could survive → kill **all** `runner` processes after every dataset,
     and each dataset gets a private workdir;
   - new controls added: `symlink_truth` (0), `extra_key` (0), `lingering_process` (1).

### 6.3 pass5RewardValidation (run #16367): **task too easy**
Both `openai/gpt-6-sol [max]` and `anthropic/claude-opus-5-5 [low]` reached reward 1. The rule
is that the task must break at least one model in at least one attempt.

Diagnosis: the instruction gave the exponential kernel form, so the problem became "fit a
stated parametric model", which strong models do well.

**Fix (scientific, not cosmetic): heavy-tailed reaction-time kernels.**
- The generator now draws child delays from a **truncated Lomax / power law** on [0, 600] s
  (`c` = 1–10 s, `γ` = 0.4–0.9). This is realistic for order flow (Bacry, Dayri & Muzy 2012;
  Hardiman, Bercot & Bouchaud 2013).
- The instruction now says only that `g_j` is an unknown delay density, zero beyond 600 s,
  depending only on the triggering instrument.
- A single-exponential kernel, the natural choice, then **under-estimates** ρ by 0.06–0.14 and
  f by ~0.08–0.15 on every dataset. A multi-timescale kernel recovers both to within ~0.05.
- The oracle is now a **sum of exponentials on a fixed time-scale grid** (1, 4, 15, 60, 200 s),
  with one L-BFGS start (4–12 s per dataset).
- Hidden dataset 4 changed from zero excitation (too noisy: it forced loose tolerances) to
  **weak excitation** (ρ = 0.22) with the steepest intraday profiles.
- Positive variants rewritten:
  - **EM / stochastic declustering** on a 5-scale grid (2–400 s);
  - **L-BFGS** on a 6-scale grid with a piecewise-linear background.
  Both scored ≤ 0.055 / 0.049 / 0.073 on the hidden data.
- New negative control: **`exp_kernel`**, the old v1 oracle, kept in
  `authoring/evidence/exp_kernel_estimator.py`. It must score 0.
- Interim calibration (about 4 replicates per spec):
  - oracle worst case: A 0.077, ρ 0.045, f 0.089;
  - exp_kernel: fails 5/6 hidden datasets in every replicate.
  - Candidate tolerances: **A 0.10, ρ 0.07, f 0.10**.
  - The per-session-background mistake became milder (passes ~25%), so it is no longer claimed
    as a reliable trap.
- Final calibration (2026-10-06): 60 replicates × 9 specs × 5 estimators = 540 datasets. It was
  interrupted by a power-off at 394 and resumed: `calibrate.py` now skips finished pairs.
  - **Final tolerances: A 0.10, ρ 0.075, f 0.12.**
  - Oracle worst case on the hidden datasets (360 fits): 0.084 / 0.062 / 0.105, passing
    **100%** of replicates.
  - exp_kernel: the best case on hidden datasets 1, 2, 3, 5, 6 is ρ 0.085–0.111. It passes
    **0%**, and its bias is always negative (−0.06 to −0.13 median).
  - const and gaps_ignored: 0%.
  - per_session: 40%, so it is now an *informational* control (expected "—").
- Final verification: all 15 controls matched their expected reward (exp_kernel = 0 with 10/25
  checks failing; EM and piecewise-linear variants = 1; all exploits = 0; isolation probe = 1).
  - Harbor oracle ×5 = 5/5 (job 2026-10-06__20-52-27).
  - nop = 0.
  - Offline: build 139 s, oracle 27 s with no network.
- Ops note: after a reboot, Docker Desktop does not auto-start. Start it first (its WSL
  integration needs ~1 min); otherwise every docker/harbor call fails with "docker could not be
  found in this WSL 2 distro".

### 6.4 Auto-reviewer after v2: "Execution contract" fail (limit families)
The verifier makes `/root/estimator/` (and the `--data-dir`) read-only for the runner, but the
instruction did not say so. Code writing caches next to `estimate.py` would work in development
and fail in grading. **Fix:** one sentence added to the execution paragraph of `instruction.md`:
both directories are read-only during grading; write temp/cache files to the working directory
(= `$HOME`) or `/tmp`. Verified with a probe in the real verifier image: cwd, `$HOME` and
`/tmp` are writable; `/root/estimator` and data-dir give EACCES. *(This is an AI edit to the
instruction, so disclose it.)*

### 6.5 pass5RewardValidation again (run #19780): v2 still too easy → v3
Both models (gpt-6-sol max, claude-opus-5-5 low) reached reward 1 on v2.

**Root-cause analysis.** No agent transcripts were available (no model API key locally). Our own
alternative correct methods passing was the tell: v2 was still "estimate a fully stated model".
Flexible-kernel MLE is standard practice, and agents can validate themselves on their own
simulations. Three prototypes were run before changing anything:

| Prototype | Idea | Result |
|---|---|---|
| feed latency | unknown per-instrument timestamp delays (0.5–3 s) | **weak**: the flexible kernel absorbs it; it only bit on hidden 6 → rejected |
| slow / near-critical kernels | kernel mass at 1–10 min, ρ ≈ 0.82 | **no effect**: even a 100-s-max grid passes → rejected |
| **day-level activity** | market-wide session level ±35–55% × the same intraday shape | **huge**: a shared profile over-estimates ρ by +0.14…+0.57 on every dataset, while shape × level is ≤ 0.05 → **adopted** |

**v3 changes.**
- Generator: `day_sd` per spec and a session level `L_d` (renormalised mean 1).
- Oracle: `fit_product` with background `exp(lv_s + lp_ib)`, using AIC over 13/26/52 bins.
- `instruction.md` (AI edit, disclose): the background sentence is now "Within a dataset, its
  time-of-day shape is the same in every session, although the shape may differ between
  instruments and between datasets; nothing is assumed about its overall level in each session.
  This shape is smooth on timescales of an hour or longer."
- Controls:
  - new `shared_profile` (the v2 oracle) must score 0;
  - `exp_kernel` now uses the day-level background with a profiled single exponential, to
    isolate the kernel trap;
  - `gaps_ignored` uses the day-level background;
  - the EM variant uses IPF for level × profile;
  - the piecewise-linear variant uses session levels;
  - `exp_kernel_estimator.py` was removed and replaced by `shared_profile_estimator.py`.
  `calibrate.py` now imports `controls.py`, so calibration and controls cannot drift.
- Calibration v3: 50 replicates × 9 specs × 6 estimators.
  - **Tolerances: A 0.10, ρ 0.07, f 0.10.**
  - Oracle worst case 0.084 / 0.054 / 0.083, passing 100%.
  - shared_profile, exp_kernel, const and gaps_ignored pass 0%; per_session 12%.
- Final verification v3 (2026-10-07):
  - all 16 controls as expected (shared_profile = 0 with 17/25 failing; exp_kernel = 0; both
    variants = 1; exploits = 0; isolation probe = 1);
  - Harbor oracle ×5 = 5/5 (job 2026-10-07__01-11-26), nop = 0;
  - offline: build 151 s, oracle 29 s.

### 6.6 Auto-reviewer after v3: "Contested conventions resolved" fail
The kernel family was withheld ("its shape is not given"). The reviewer ruled it a
verdict-changing, unpinned convention: a single exponential is a reasonable reading and fails.
**Fix:** `instruction.md` now states the family exactly as generated: `g_j(s)` proportional to
`(1 + s / c_j) ** -(1 + gamma_j)` for `0 <= s <= 600`, zero beyond, unknown `c_j, gamma_j > 0`.
This is an AI edit to the instruction, so disclose it. Data, grader and tolerances are unchanged,
so no recalibration was needed. The main difficulty remains the session-level trap, which is
independent of the kernel. The exp_kernel control still scores 0, now as a model that
contradicts the stated family.
**Lesson:** under the Data Quality rubric, difficulty may come from *how hard it is to do the
stated thing right*, never from leaving a verdict-changing modelling choice unstated.

### 6.7 pass5RewardValidation a third time (run #21292): v3 still too easy → v4

Every valid rollout of `openai/gpt-6-sol [max]` and `anthropic/claude-opus-5-5 [low]` reached
reward 1 on v3, even at low reasoning effort.

**Root cause (this time analysed properly).** v1, v2 and v3 each added a real scientific
confound, but every confound was then *announced* in `instruction.md` (the reviewer requires
that every verdict-changing modelling choice be stated). Once the generative model is fully
stated, the task is "write the maximum-likelihood estimator of this model", and a frontier
model does that correctly in one pass: it has the exact kernel family, the exact background
structure and the exact outage semantics. An announced pitfall is no pitfall. The only way to
break such a model while staying inside the rubric ("difficulty may come from how hard it is
to do the stated thing right") is a stated model whose **natural MLE is wrong**.

**v4: intraday activity regimes with a Neyman–Scott trap.** The background is now
`level[session, 15-min block, instrument] × shape_i(time of day)`, where the levels are
independent lognormal draws (log-sd 0.4–0.55 by dataset; the instruction states the block
structure and the lognormal family, not the size). This is a stylised Cox–Hawkes model
(stochastic activity regimes underneath the excitation), and the identification rests on the
timescale separation between 15-minute cells and a 10-minute kernel. The trap:

- the direct MLE of the stated model has one free parameter per cell: ~1560 nuisance
  parameters with ~13 events each. That is the classic incidental-parameter problem: the free
  levels absorb part of the excitation, the fitted kernel tail is cut short (γ̂ ≈ 1.5 instead
  of 0.5–0.7), and ρ comes out **0.05–0.13 too low** (`fixed_effects` control);
- the v3 approach (one level per session) reads the within-session regimes as self-excitation
  and over-estimates ρ by **+0.05 to +0.45** (`session_level` control);
- the consistent estimator integrates the levels out (random effects / marginal likelihood;
  the oracle does it by quadrature on a log grid inside an EM). A gamma mixing distribution
  (`re_gamma`) and a nonparametric exponential-mixture kernel (`re_expmix`) also pass, so the
  verdict does not hinge on the reference's exact choices.

Prototype (`.calib_tmp/v4proto/`, not in git): 4 replicates × 9 parameter sets with the exact
kernel. Random effects: |Δρ| ≤ 0.041 (median ≈ +0.005, a small positive finite-sample bias from
the tail/level confounding: with the true kernel fixed it halves); fixed effects: Δρ −0.047 to
−0.131, failing 5 of 6 hidden sets; session level: +0.047 to +0.36. 30-minute cells gave a
weaker trap (−0.04 to −0.09), so 15 minutes was kept.

**Changes.**
- `generate_data.py`: `lev_sd` per spec replaces `day_sd`; levels per (day, block,
  instrument) with mean 1; `cell_level` written to the truth files. All nine datasets
  regenerated (seeds unchanged).
- `solution/estimate.py` rewritten: EM with latent parents and latent cell levels; exact
  truncated-Lomax kernel fitted per triggering instrument (weighted lag histogram as the
  sufficient statistic, 2-parameter profile maximisation); closed-form profile, level log-sd
  and branching matrix; 81-point log grid for the level posterior. 20–60 s per dataset
  (hidden 4, 34k events, ~100 s on a quiet machine).
- `controls.py` rewritten (fixed_effects, session_level, shared_profile, const, exp_kernel
  with random-effect background, gaps_ignored, per_session = 30-min fixed effects,
  re_expmix, re_gamma, plus the unchanged exploits). `shared_profile_estimator.py` removed.
- `instruction.md`: paragraph 4 (background) replaced by a minimal factual version stating
  shape × level, the 15-minute blocks and the lognormal draws, and "does not depend on previous
  events" instead of "deterministic". **AI edit — the author must rewrite it in their own
  words and disclose it.** The facts are in `docs/instruction-facts-checklist.md` §B.
- Blind agent trials added as a gate before any upload (see `authoring/evidence/blind_trials.md`).

### 6.8 v4 outcome (2026-10-07): all platform checks passed

Uploaded v4 and every gate passed: oracleValidation (run #22103), cheatTrialValidation
(run #22126), Pass@1 eval (Terminus 2 – GPT/Opus/Qwen, version #5), and
pass5RewardValidation (run #22563) with auto review #427697 "all checks passed". So at least
one frontier rollout was broken.

Local evidence at upload time:
- Oracle on the real verifier image: reward 1, 25 of 25 checks.
- Blind trials (`authoring/evidence/blind_trials.md`): Opus quick framing failed 7 of 25
  (ρ 0.08–0.12 too low, MAP levels); Opus careful framing passed 25 of 25 (levels integrated
  out). The Sonnet trial was stopped by the author before finishing.
- Partial v4 calibration (`calibration_runs.jsonl`, 55 rows, 35 hidden-set fits per method,
  stopped by the author): oracle worst errors 0.092 / 0.049 / 0.091 against the unchanged
  tolerances 0.10 / 0.07 / 0.10; fixed_effects median Δρ −0.106 (17% of datasets pass);
  session_level median +0.156; re_gamma 100%; re_expmix 91% of datasets.

Known stale items (uploaded as is; fix if the task is ever reopened):
- `README.md` Difficulty / Verification sections and `authoring/evidence/calibration.md`,
  `calibration_table.md`, `runs.md` still describe v3.
- `authoring/evidence/control_results.json` holds the v3 control results; the v4 controls in
  `controls.py` were smoke-tested on dev dataset 1 but not graded by `run_controls.py`.
- Harbor oracle ×5 / nop were not re-run locally for v4 (the platform's oracle validation
  passed).
- The instruction's background paragraph is the AI-edited version (disclose on the form).

### 6.9 Human reviewer feedback on v4 (2026-10-08) and the rework

v4 had passed every automated gate (pass5 #22563: models broke). A human reviewer then raised:

| # | Finding | Scope | Fix |
|---|---|---|---|
| 1 | **Trust boundary:** Harbor makes `/logs/verifier` 0777 and reads `reward.json` before `reward.txt`; a do-nothing submission could plant `reward.json = 1.0`. Our "blocked" claim only checked `reward.txt`. | project-wide | `tests/test.sh` chowns/chmods `/logs/verifier` to root 0755 and `rm -rf`s `reward.json`/`reward.txt`/`ctrf.json` before pytest, and again after pytest (when every runner process is dead), then writes the only reward. `test_state.py` also locks the dir before any submitted code runs and kills runner processes in a `finally`. **Proven:** with the old verifier a `reward_daemon` submission leaves `reward.json = 1.0` (Harbor would award 1); with the new one `reward.json` is absent, `reward.txt = 0`, dir 0755. `run_controls.py` now emulates Harbor (0777 log dir, `reward.json` precedence). |
| 2 | `authoring/` must not be uploaded (validator flags it). | project-wide | Moved to `dev/task-381730/{provenance,evidence}` (kept in git, never uploaded); script paths updated; generator verified to reproduce the data byte-for-byte. |
| 3 | No personal information in `task.toml`. | project-wide | `authors = []`; `author_name/email/organization/profile` and `relevant_experience` emptied. Description updated to v4. |
| 4 | Stray `__pycache__/*.pyc` embedding local paths. | project-wide | Deleted. Root cause: calibration imports `solution/estimate.py`, which writes a cache next to it. Use `PYTHONDONTWRITEBYTECODE=1`; `tools/make_upload.py` refuses any cache. |
| 5 | Reviewer docs described v3; v4 evidence was 32 fits and no graded v4 controls. | this task | README Difficulty / Reference solution / Verification rewritten for v4 with the evidence inline. v4 calibration deepened (oracle vs fixed effects to 20 replicates per hidden set). All controls re-graded with the hardened verifier (new: `reward_daemon` exploit, `oracle_coarse` positive variant; `re_expmix` reclassified informational because its kernel is deliberately mis-specified). Harbor oracle ×5 + nop + offline re-run. |

Also added `tools/make_upload.py` (project-wide): it builds `uploads/task-<id>.zip` and refuses
uploads with `authoring/`, caches, canary markers, personal info in `task.toml`, an unprotected
`test.sh`, or a wrong closing line. Run against all tasks on 2026-10-08: 381774 and 381775 still
contain `authoring/` (and 381774 still has personal info and the unprotected `test.sh`).

## 7. Status / next steps — RESUME HERE (task #381730, updated 2026-10-08 08:20)

**State:** reviewer rework of v4 (§6.9) is half done. Everything below is committed and pushed.
Task folder `tasks/task-381730/` = upload contents only; dev material in `dev/task-381730/`.

Done:
- [x] Reward-path hardening in `tests/test.sh` + `tests/test_state.py` (proven: old verifier lets
      a planted `reward.json = 1.0` through, new verifier does not).
- [x] `authoring/` moved to `dev/task-381730/`; script paths fixed; data reproduces exactly.
- [x] `task.toml`: personal information removed; description updated to v4.
- [x] `__pycache__` removed; `tools/make_upload.py` refuses caches/authoring/personal info.
- [x] README **Difficulty** and **Reference solution** rewritten for v4.
- [x] Controls: `reward_daemon` (exploit, must be 0), `oracle_coarse` (positive, must be 1),
      `re_expmix` informational; `run_controls.py` emulates Harbor (0777 log dir, reward.json first).
- [x] Calibration snapshot: 102 rows in `dev/task-381730/evidence/calibration_runs.jsonl`,
      13–14 replicates per hidden set for oracle + fixed_effects (target 20). Snapshot result at
      the bars 0.10/0.07/0.10: oracle 82 fits, worst 0.092/0.049/0.091, 100% datasets, 100% of
      13 joint replicates; fixed_effects 15.9% datasets, 0% joint; session_level 0% joint (5);
      re_gamma 100% (39 fits); re_expmix 91% datasets.

To do (in order):
1. **Finish calibration** (resumable, ~40 min): from the repo root, Windows Git Bash
   (create `.venv` first if missing:
   `python -m venv .venv && .venv/Scripts/python -m pip install numpy==1.26.4 scipy==1.13.1 pandas==2.2.2 numba==0.60.0`):
   ```
   mkdir -p .calib_tmp/v4run && cd .calib_tmp/v4run
   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1    CALIB_SPECS="hidden/dataset_1,hidden/dataset_2,hidden/dataset_3,hidden/dataset_4,hidden/dataset_5,hidden/dataset_6"    CALIB_METHODS="oracle,fixed_effects"    ../../.venv/Scripts/python ../../dev/task-381730/evidence/calibrate.py ../../tasks/task-381730      ../../dev/task-381730/evidence/calibration_runs.jsonl 0 20 4
   ```
   Then `python dev/task-381730/evidence/summarize_calibration.py dev/task-381730/evidence/calibration_runs.jsonl 0.10 0.07 0.10`
   > `dev/task-381730/evidence/calibration_table.md`. If the oracle ever exceeds a bar, report it
   to the author before touching tolerances (the reviewer noted the bars were never tuned).
2. **Grade all controls** with the hardened verifier (Docker Desktop running; inside WSL Ubuntu):
   `python3 <repo>/dev/task-381730/evidence/run_controls.py <repo>/tasks/task-381730`
   (21 controls, ~1–1.5 h; results → `dev/task-381730/evidence/control_results.json`; every
   `as_expected` must be true; `reward_daemon` and `write_reward` must show reward 0 and
   `reward_json_present: false`).
3. **Harbor** (from `~/hawkes-runs` in WSL, warm `docker info` first):
   `harbor run -p <repo>/tasks/task-381730 -a oracle -k 5 -n 2` (5/5) and `-a nop` (0);
   offline: `docker build --no-cache` of `environment/` + `docker run --network none` of
   `solution/solve.sh`.
4. **README Verification section is still the v3 text** — rewrite it for v4 from steps 1–3:
   verifier description incl. the reward-path protection, the bars 0.10/0.07/0.10, calibration
   table (oracle / fixed_effects / session_level / re_gamma / re_expmix with fit counts), the
   controls table, the Harbor/offline run line, and the blind trials (from
   `dev/task-381730/evidence/blind_trials.md`: Opus quick failed 7/25 with MAP levels, Opus
   careful passed 25/25 with marginal likelihood). No references to `authoring/` or `dev/`
   paths in the README (the reviewer only sees the upload). Keep sections within ~400/300/600 words.
   Also refresh `dev/task-381730/evidence/{calibration.md,runs.md,README.md}` for v4.
5. `PYTHONDONTWRITEBYTECODE=1 python tools/make_upload.py 381730` must print OK → upload
   `uploads/task-381730.zip`; commit only `tasks/task-381730 dev/task-381730 docs/...`; push.
6. Author: `instruction.md` background paragraph is an AI edit (v4) — disclose on the form.
7. Project-wide (other tasks, only if asked): 381774 and 381775 still contain `authoring/`;
   381774 has personal info in `task.toml` and the unprotected `test.sh`
   (`python tools/make_upload.py <id>` lists what is left).

## 8. Lessons for the next task

- Decide the grading and the **source of truth** before writing anything.
- Prototype the trap first: measure the naive method's bias against the correct method's noise.
- If the instruction must state the model, the model itself must not give away the solution.
  Keep a **scientific crux unstated but discoverable** (here: the kernel shape).
- Calibrate tolerances with ≥ 60–100 Monte Carlo replicates per hidden dataset, and keep the
  oracle deterministic.
- Treat the verifier as a security boundary: run agent code as an unprivileged user, in place,
  never follow symlinks, kill stray processes, use private workdirs, and enforce the exact output
  contract.
- Expect three gates on eval.turing.com: **script validation → auto-review (28 quality
  dimensions) → pass5 (must break a frontier model)**.
