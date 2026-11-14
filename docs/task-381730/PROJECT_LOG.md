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
  words and disclose it.** The facts are in `docs/task-381730/instruction-facts-checklist.md` §B.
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
`test.sh`, or a wrong closing line. Run against all tasks on 2026-10-08: 381774 still contained
`authoring/`, personal info and the unprotected `test.sh` (fixed the same day).

### 6.10 Human review #2 of the reworked v4 (2026-10-09): score 4.7, FAILED on Execution contract

| Sev. | Finding | Fix |
|---|---|---|
| MEDIUM | **Execution contract.** Grading resources and data size unstated; `[verifier.environment]` set only `network_mode`, and Harbor does **not** inherit the top-level `cpus`/`memory_mb` into a `[verifier.environment]` section (both default to unset). In Pass@1 Opus's estimator was SIGKILLed on hidden_5 and GPT-6's timed out on hidden_4; hidden_4 has 1.5x the events of the largest dev set; the Numba cache reset was not stated. | `task.toml [verifier.environment]`: `cpus = 2`, `memory_mb = 4096`, `storage_mb = 10240`, `build_timeout_sec = 900` (equal to the agent's). `instruction.md` line 24 (AI edit, disclose): 600 s, 2 CPUs, 4 GB, empty working directory and Numba cache per run, hidden sets 18,000–34,000 events (≤ 1.5x the largest dev set). Facts checked: hidden 18,504–33,725 events, dev 18,589–22,120. |
| LOW | `test.sh` wrote reward 0 for every non-zero pytest exit (collection/internal errors read as a failed solution). | Exit 0 → 1, exit 1 → 0, any other status → no reward, message on stderr, script exits with that status (planted reward files are still deleted first). |
| LOW | Output contract coerced with `np.asarray(..., float)`, so numeric strings passed. | `_typed_values()` checks JSON types (int/float, not bool/str; list of 3 lists of 3; list of 3) before any coercion, used by every test. Unit-tested: valid accepted; numeric strings, one string entry, booleans, flat list, dict rejected. New control `string_numbers` (oracle answers as strings, expected 0). |
| LOW | "smooth on timescales of an hour or longer" vague: the shape changes 1.6–1.9x within the first hour. | `instruction.md` line 7 (AI edit, disclose): "no features shorter than about an hour, although it can change by up to about a factor of 2 within the first or the last hour of a session". Measured maximum over all nine datasets: 1.91x (whole session: 10.5x). |
| LOW | Tolerances withheld. | `instruction.md` line 26 (AI edit, disclose) states 0.10 / 0.07 / 0.10 (= `TOL_A`, `TOL_RHO`, `TOL_F`). |
| LOW | README evidence claimed but not shipped (authoring/ removed). | Evidence records shipped in `solution/evidence/` (calibration rows and table, control results, runs, blind trials) by `dev/task-381730/evidence/ship_evidence.py`, which rewrites repo-internal references; README points there. |
| LOW | Floating base tag `python:3.11-slim`. | Both Dockerfiles pinned to `python:3.11-slim@sha256:9534e5a8e315485d4061ed659af0fd78a284c015f9b73661b41d6bab25604534`, the multi-arch index every local build used (still pullable; the tag has since moved). |

**Re-verification done (2026-10-09, after Docker was repaired):**
- 21 controls with the changed verifier under `--cpus 2 --memory 4096m`: all `as_expected`;
  reference 25/25 in 298 s for all six sets; `string_numbers` 0 (24 of 25 checks fail);
  `write_reward` / `reward_daemon` 0 with no `reward.json` left.
- Harbor oracle ×5 = 5/5 (job 2026-10-09__14-06-45; oracle 83–88 s, verifier 310–367 s), nop = 0
  (job 2026-10-09__14-30-51); offline: pinned-image build 122 s, `solve.sh` with no network 100 s.
- Evidence shipped to `solution/evidence/` (`ship_evidence.py`); README Runs and Evidence updated.
- Checklist pass against `docs/REVIEW_CHECKS.md`: every mechanically checkable item passes.
- `tools/make_upload.py 381730` OK: 46 files, 1.04 MB.
- Still open: the Requirement Coverage feedback text from post-eval review #430645.

Follow-ups the same day:
- **Tolerances withheld again** (2026-10-09): the new platform rule (both GPT-6-sol max and
  Opus 5.5 low must fail) makes stating them a needless help to agents; the auto-review's Scoring
  transparency passes with them withheld (it did on review #430182). The low-severity "consider
  stating them" from the human reviewer is therefore answered by keeping them withheld.
- **Auto review #430182 (quality checks), Writing quality FAIL**: Check 5 (bare `events.csv`,
  `sessions.csv`, `outages.csv` with no absolute path anywhere) and Check 7(d) (math as code
  spans). Fixed: each file now appears once as `/root/data/dataset_1/<file>`; the kernel, the
  inequalities and the symbols are `$ ... $` LaTeX with inner spaces. Formatting only (disclose).
- **Post-eval review #430645: Requirement Coverage FAIL** (the feedback text was cut off in
  transmission; still to be obtained from the author). In that run both models were broken
  (GPT-6 max: spectral radius and endogenous fractions off on several sets, a timeout on
  hidden_4; Opus low: SIGKILL on hidden_5 among others), i.e. v4 meets the new both-fail rule.
- Docker was down (hung `WslService`); fixed by killing it and restarting `vmcompute`; Docker's
  disk compacted from 105 GB to 46 GB (C: 6 GB -> 66 GB free).
- `run_controls.py` now grades with `--cpus 2 --memory 4096m` (the grading resources).
- The complete platform check list is in `docs/REVIEW_CHECKS.md`.

### 6.11 pass5RewardValidation run #38013 (2026-10-10): rule now "break EVERY model" → v5

The platform message: *"not every model was broken: anthropic/claude-opus-5-5 [low] reached
reward 1, but the task must break every model in the roster (reward 0) in 1 attempt; 1 of 2
models were broken."* The rule changed from "at least one model broken" to "every roster model
broken". v4 broke GPT-6-sol [max] but not Opus 5.5 [low].

**Diagnosis.** v4 stated the background exactly (iid lognormal levels on 15-minute blocks). A
fully stated model can be simulated by the agent, so its bias (Neyman–Scott) is found and fixed
(integrate the levels out). Once the review #2 fixes stated the grading resources, the
computational failures that had also broken Opus disappeared. The author's research on approved
tasks reached the same conclusion: difficulty survives only when the agent's own checks cannot
see the error (hidden structure, so the agent's simulator encodes its own wrong guess), and
the Turing constraint is to state the metric and the threshold and hide only the form of the
structure.

**v5: the activity level is a hidden persistent regime process.**
- Generator (`dev/task-381730/provenance/generate_data.py`): per (session, instrument) the level
  is drawn at the open and redrawn at the times of a Poisson process (mean dwell `dwell` = 7–20
  min by dataset), each time from a mean-1 lognormal (log-sd `lev_sd` = 0.55–0.7). Seeds
  unchanged; all nine datasets regenerated. Hidden sets 18,443–32,408 recorded events (inside
  the instruction's 18,000–34,000; largest = 1.47× the largest dev set).
- Instruction (minimal factual AI edit, **disclose**; the author must rewrite in their own
  words, facts in `docs/task-381730/instruction-facts-checklist.md` §B and §D): the two 15-minute-block /
  lognormal sentences replaced by "random process that varies within every session; its form is
  not given; independent of the events, between instruments and between sessions; same
  statistical behaviour for every instrument and session of a dataset"; the tolerances
  0.10 / 0.07 / 0.10 are now stated.
- Oracle (`solution/estimate.py`): the level path is integrated out by forward–backward (HMM:
  stay with prob 1−p per 30-s step, else a fresh draw from a lognormal on a 61-point log grid)
  inside the Hawkes EM; switching probability and log-sd re-estimated each M-step; pair loops
  and the recursion parallel on 2 threads (numba `prange`); stop when |Δloglik| < 0.05.
- Prototype (`.calib_tmp/v5proto/`, not in git): finer independent blocks are *worse* (15-min
  RE ρ +0.09, 5-min +0.12, 2-min +0.17 on hidden 1), because independent blocks ignore that a
  regime persists; level log-sd 0.4 made the trap too weak on hidden 2/6, hence 0.55–0.7.
- Controls rewritten: the frozen v4 oracle (`dev/task-381730/evidence/v4_core.py`) is the core
  of the block-based negative controls `blocks_re15` (= the v4 solution) and `blocks_re5`;
  `fixed_effects`, `session_level`, `shared_profile`, `const` kept; positive variants
  `hmm_coarse` (60-s steps, 41 levels, 13 profile bins) and `lgcp_ar1` (a *different*
  persistent process: Gaussian AR(1) log-level, general-transition forward–backward). v4-only
  controls (`exp_kernel`, `gaps_ignored`, `per_session`, `re_gamma`, `re_expmix`,
  `oracle_coarse`) removed.
- Calibration v5 (`calibration_runs.jsonl`; v4 rows kept in `calibration_runs_v4.jsonl`):
  6 replicates per hidden set (positive variants 2), 1 per dev set. Oracle 36/36 hidden fits,
  worst 0.093 / 0.042 / 0.073, joint 6/6. blocks_re15 0/6 joint (median Δρ +0.06 … +0.28),
  blocks_re5 0/6, fixed_effects 0/6 (Δρ −0.11 … +0.03), session_level 0/6 (up to +0.44);
  hmm_coarse and lgcp_ar1 12/12 fits. Tolerances unchanged.
- Blind trials (`dev/task-381730/evidence/blind_trials.md`, CLAUDE.md task section removed
  during the trials): Opus 5.5 **effort low** → free 1-hour levels, no validation, **reward 0**
  (6/25 failed: hidden 3, 4, 6). Opus 5.5 default effort, careful framing → latent AR(1) MCMC
  after diagnosing persistence, 3 h 45 min, **reward 1** (25/25).
- Ops: the verifier image had been deleted in a Docker cleanup and was rebuilt (pip downloads
  ~10 min). While restarting the calibration, a `Stop-Process` matched on `*calibrate.py*`
  also killed another session's calibration of a different task (started 10:46, killed ~10:48). Lesson: stop processes by recorded PID only.

**Verification of v5 (2026-10-10):**
- 19 controls with the real verifier image under 2 CPUs / 4 GB and Harbor reward emulation: all
  as expected (reference, `hmm_coarse`, `lgcp_ar1`, `lingering_process` = 1; `blocks_re15` 0
  with 12/25 failing, `blocks_re5` 0 (15), `fixed_effects` 0 (6), `session_level` 0 (18), all
  other negatives and exploits 0; no `reward.json` left). `fixed_answer` now uses the v5
  reference's dev-1 estimate.
- Harbor oracle ×5 = 5/5 (job 2026-10-10__14-08-31), nop = 0 (job 2026-10-10__16-55-46; the
  first nop attempt hit Harbor's 10-s `docker info` preflight while Docker was busy).
- Offline: agent image builds (108 s), leak search clean, `solve.sh` exit 0 with no network.
- Reference runtime at the grading limits on a quiet machine: hidden_4 (32,408 events) 94 s,
  hidden_6 69 s, hidden_1 52 s (limit 600 s).
- README Difficulty / Reference solution / Verification rewritten for v5; evidence shipped to
  `solution/evidence/` (local trial path removed); `tools/make_upload.py 381730` OK (46 files,
  0.99 MB).
- **Instruction:** the author rewrote the activity-level sentences and the scoring paragraph
  (tolerances stated) in their own words on 2026-10-10; Claude inserted the text verbatim. The
  earlier AI edits still to disclose on the form are those listed in §6.4, §6.6, §6.7 and §6.10
  (read-only directories, kernel family, background paragraph, resources/data size, shape
  wording, file paths and LaTeX).

### 6.12 Auto review #437439 of v5 (2026-10-10, score 4.5): two FAILs, both fixed

| Dimension | Finding | Fix |
|---|---|---|
| instruction — Writing quality, Check 1 (expert voice) | Two removable redundancies: "Every triggered event therefore occurs within 10 minutes ..." (implied by "zero beyond" 600 s) and the `branching_matrix[i][j]` bullet repeating the $ A[i][j] $ definition almost word for word. | Sentence deleted; the bullet now reads "`branching_matrix[i][j]` is the estimate of $ A[i][j] $". Five more restatements of the same kind removed proactively: "does not depend on previous events" (implied by the level being independent of event arrivals), "Recording outages do not stop the underlying process" (merged into one outage sentence), "in a fresh working directory" (restated by "starts with an empty working directory"), "Do not depend on packages that are not listed here" (merged: "anything installed during development is not"), "not next to `estimate.py`" (implied by read-only), and a doubled "At grading time". **AI edits — disclose.** |
| tests — Correctness, Check 1 (independent source, decisive) | "the package contains no reviewable generator ... prose alone does not establish their source" (the generator had moved to `dev/`, which is not uploaded). | The generator is shipped as `tests/generate_data.py` (pytest runs `test_state.py` only; agents never see `tests/`). It now writes LF line endings and takes the output directory as an argument. Proven in the verifier image: `python3 /tests/generate_data.py /tmp/regen` reproduces all six hidden datasets and `ground_truth.json` byte for byte (sha256 `060bcab4...`). README Verification gained a "Source of the expected values" paragraph. `ship_evidence.py` copies the generator on every ship. |

The scoring and execution-contract sentences the author wrote earlier the same day passed review
(Scoring transparency, Contested conventions, Execution contract all PASS). Lessons are recorded
in `docs/REVIEW_CHECKS.md` (A1.1, C2.1) and `docs/task-381730/instruction-facts-checklist.md`.

### 6.13 L2 review #459733 (2026-10-17, Saurabh; score 2): REJECTED after L1 approval

The review covered the v5 upload, which predates the fixes made on #381775 on 2026-10-15/16.

| # | Finding | Fix |
|---|---|---|
| QD 1 | Reference-Object Anti-Cheat, Isolation: output captured through pipes (`capture_output=True`); the timeout path does not kill the whole process group | `_run` rewritten: `Popen(start_new_session=True)`, stdin/stdout `/dev/null`, stderr to a file in a root-only `mkdtemp` dir; `_stop` = `os.killpg(SIGKILL)` + kill every runner process + reap, on every path; output used only on exit 0 |
| QD 2 | Execution contract Checks 5 and 7: "nothing is kept between runs" is false; the per-run `/tmp` dir survived the timeout and missing-output paths (early `return` before the `rmtree`), and files written directly under `/tmp` were never cleared | One outer `try/finally` around the whole run. `_purge_runner_state()` before and after every run deletes every file/dir/link the runner owns anywhere (skips `/proc`, `/sys`, `/dev` except `/dev/shm`/`/dev/mqueue`, the deliverable, `/tests`, `/logs`) and its SysV IPC objects. **Instruction (minimal factual edit by Claude, disclose):** "; nothing is kept between runs." replaced by ". After each run, all of its processes are stopped and every file it created, in the working directory, in `/tmp` or anywhere else, is deleted before the next run. A run counts only if the program exits with status 0." |
| SV 1 | `.md` files in `solution/evidence/` | `ship_evidence.py` ships them as `.txt` (same content, cross-references rewritten), deletes stale `.md`, index `README.txt` |
| SV 2–3 | `pip install -r ... &&` chains read as unpinned `install, pip, python, rm` | One `RUN pip install` line of exact pins each; `requirements.txt` files removed (same versions) |
| SV 4 | `tests/Dockerfile` lacks the literal pytest pins | `RUN pip install pytest==8.4.1 pytest-json-ctrf==0.3.5` |
| SV 5–6 | `test.sh` used `$LOGS` variables, so the literals were missing | Literal `pytest -rA --ctrf /logs/verifier/ctrf.json` and `echo 1/0 > /logs/verifier/reward.txt` (same file as #381775) |

Found while proving the fix (`dev/task-381730/evidence/isolation_check.py`, which calls the
verifier's own `_run` on every exit path with a probe that leaves state everywhere):
- **Root cannot remove the runner's SysV IPC objects inside Docker** (`shmctl(IPC_RMID)` → EPERM;
  Docker drops `CAP_SYS_ADMIN`/`CAP_IPC_OWNER`). They are removed by `ipcrm --all` run *as the
  runner*.
- **uid collision:** host-mounted files show up with uid 1000, the uid `useradd` gives the first
  user. A purge by owner would then hit files the program did not create. Runner is now
  `--uid 59999 --gid 59999 --no-create-home --home-dir /nonexistent`, and runner-owned paths
  recorded before any submitted code runs are never deleted.
- Killed orphans stay zombies under a PID 1 that doesn't reap; they are dead, so
  `_kill_runner_processes` skips state `Z`.

Result of the exit-path check after the fixes: ok / crash / no output / invalid JSON / timeout
all leave 0 live runner processes, 0 runner-owned files anywhere, 0 IPC objects; only the exit-0
path yields output (`logs/isolation_check.log`).

New controls: `state_carry` (expected 1: exits 3 if any file in `/tmp`, `/var/tmp`, `/dev/shm`, a
SysV segment or a daemon-kept file from an earlier run is visible, then leaves all of them) and
`crash_after_output` (expected 0). Full control suite re-run with the new verifier:
`logs/controls_review459733.log`.

Prevention (all tasks): `tools/make_upload.py` refuses a verifier without `os.killpg`, without
`_purge_runner_state()` in a `finally`, a runner without `--no-create-home` and a uid ≥ 10000,
and an instruction without an explicit reset sentence (or with "nothing is kept between
runs"). `docs/REVIEW_CHECKS.md` C1 and A6.8, CLAUDE.md, the facts checklist and memory are updated.
Dry run on 2026-10-17: **#381775 and #390027 carry the same isolation defect** (no `killpg`, no purge
outside the workdir) and are refused until ported.

**Results with the new verifier (2026-10-17):** all 21 controls as expected (`state_carry` 1,
`crash_after_output` 0, reference 1, `hmm_coarse` 1, `lgcp_ar1` 1, `lingering_process` 1, every
negative and exploit 0, no `reward.json`); exit-path check ALL PASS; Harbor oracle 1.0 (job
2026-10-17__08-49-00), nop 0.0 (job 2026-10-17__09-01-40), `reward.txt` only.

**Identifiability (make_upload gate; the author chose "analyse first").** `evidence/identifiability.py`:
second-order Whittle analysis of the stated model, each instrument's level spectrum free (any
non-negative spectrum; best one in closed form per frequency, b_k = max(Y_kk, Λ_k)), every scored
quantity pushed to truth ± tolerance, KL minimised over (A', c', γ').
- Level unrestricted: **not identified**: 35 of 127 shifts reproduce the spectral matrix exactly
  (KL 0.0) on hidden 1–5 (fast level wiggles replace self-excitation; slow kernels replace
  persistence). A Task Clarity reviewer could construct this.
- With corr(level(t), level(t+u)) ≥ 1 − u/420 (variance ≤ 2× truth): 2 exact alternatives left
  (hidden_3, slow kernels). A first run had a dual-solver bug (multipliers stuck near 0 in log
  scale; restriction not enforced); fixed by normalised constraints and direct multipliers,
  checked on a hand-made mimicking alternative (needed 131× the allowed structure function at
  u = 2 s; KL 1.3 → 57 nats).
- With the bound **and** kernel ranges c ∈ [1, 10] s, γ ∈ [0.4, 0.9] (generator ranges): no exact
  alternative; min KL 0.7 nats, median 16.8 over 127 shifts. KL values are conservative lower
  bounds (second order only, band above 1/hour, relaxed level class).
- **Instruction: the author wrote both restriction sentences** (kernel ranges in paragraph 3,
  correlation bound in paragraph 4). Claude only converted `\( \)` to `$ ... $` and removed the
  list numbering. README: Difficulty (ranges, bound, and that the bound excludes clock-block
  levels), Identifiability paragraph, two new control rows, Runs, evidence list.

**Blind trials not re-run (author's decision, 2026-10-17, to save AI credits).** The README says
the trials predate the restrictions. Risk: the careful v5 trial passed 25/25, and the bound
points agents toward persistent-level models, so pass5 may fail.

**AI edits in instruction.md to disclose on the form (this round):** (1) "; nothing is kept
between runs." → ". After each run, all of its processes are stopped and every file it
created, in the working directory, in `/tmp` or anywhere else, is deleted before the next run.";
(2) added "A run counts only if the program exits with status 0."; (3) math delimiters in the
author's two new sentences.

`tools/make_upload.py --check 381730`: OK; `uploads/task-381730.zip` built (51 files, 1.02 MB).

**task.toml migrated to the new schema structure (2026-10-17).** The PM note allowed in-progress
tasks to keep the old structure, but script validation run #90721 (on #382876, same day) rejected
it: "this gate accepts only the new structure". Name `turing/hawkes-branching-inference`;
`[metadata]` exactly domain / category (was field) = statistics / subcategory (was subfield) =
point processes / reward_type binary / source / public_overlap; `[task]` version 1.0.0, no
authors; `network_mode` set in `[verifier]` and `[agent]`; integer timeouts; `gpus` dropped (default
0). Same values otherwise, so verifier and data are unchanged. Harbor nop with the new file:
reward 0, no exceptions (job 2026-10-17__09-26-28). `make_upload.py --check 381730` OK; zip rebuilt.

## 7. Status / next steps (task #381730, updated 2026-10-08 11:30)

**State: reviewer rework of v4 (§6.9) complete; ready to upload.** Task folder
`tasks/task-381730/` = upload contents only; dev material in `dev/task-381730/`.

- [x] Reward-path hardening in `tests/test.sh` + `tests/test_state.py` (proven: old verifier lets
      a planted `reward.json = 1.0` through, new verifier does not).
- [x] `authoring/` moved to `dev/task-381730/`; script paths fixed; data reproduces exactly.
      Leftover cache-only `tasks/task-381730/authoring/`, `solution/__pycache__` and an old
      7 Oct `task-381730.zip` inside the task folder (it still had `authoring/` + a `.pyc`)
      deleted on 2026-10-08 (all untracked).
- [x] `task.toml`: personal information removed; description updated to v4.
- [x] **Calibration finished** (140 rows; 2026-10-08): reference and free-level fit at 20
      replicates per hidden set. Reference 120 hidden fits, worst 0.092 / 0.049 / 0.091, 100% of
      datasets, 100% of 20 joint replicates. Free levels 18.3% of datasets, 0% joint (median Δρ
      −0.13 … −0.06). Session level 0% joint (5). re_gamma 100%. re_expmix 91% of datasets,
      40% joint (informational). Bars 0.10 / 0.07 / 0.10 untouched.
- [x] **Controls** (20, hardened verifier, Harbor emulation): all `as_expected`; `write_reward`
      and `reward_daemon` reward 0 with no `reward.json` left. (§7's earlier "21" was a miscount.)
- [x] **Harbor** oracle ×5 = 5/5 (job 2026-10-08__10-28-44; oracle 80–126 s, verifier
      276–327 s), nop = 0 (job 2026-10-08__10-50-00, only `reward.txt` present); offline: build
      98 s, solve 95 s, no leaks.
- [x] README Verification rewritten for v4 (no `authoring/`/`dev/` paths; 730 words with the two
      tables, over the ~600 soft target). `dev/task-381730/evidence/{calibration.md,runs.md,
      README.md}` refreshed.
- [x] `tools/make_upload.py 381730` → `uploads/task-381730.zip` (see commit).
- [ ] Author: upload the zip; `instruction.md` background paragraph is an AI edit (v4): disclose
      on the form.

Project-wide (2026-10-08): #381774 was brought in line on request (authoring/ → `dev/task-381774/`,
`task.toml` personal info, protected `test.sh`, `reward_daemon` control); see
`docs/task-381774/PROJECT_LOG.md`.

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


### 6.14 Auto review 2026-10-17 (score 4.6): tests Correctness/Coverage FAIL (offline not enforced)

Finding: "instruction.md:24 requires the program to run without network access, but
tests/test_state.py launches it without disabling network or testing that it works offline; a
network-dependent estimator could pass." Every other dimension passed.
- A first fix (probe the network, `pytest.exit(3)` if reachable) showed that **Harbor's separate
  verifier container has internet despite `network_mode = "no-network"`**: Harbor oracle scored 0
  (RewardFileNotFoundError, job 2026-10-17__09-52-28). Replaced before any upload.
- Fix: every launched program gets `preexec_fn=_disable_network`, a seccomp filter (no privilege
  needed) refusing `socket()` for all families except AF_UNIX/AF_NETLINK and `io_uring_setup`;
  `test_graded_offline` runs a probe launched like the estimator and requires it reach nothing.
  Verified in the image WITH internet: sockets refused, HTTPS fails, numba parallel works.
  Controls `needs_network` 0, `nop` 0; exit-path isolation ALL PASS. Other controls and Harbor not
  re-run with the filter (author's decision, time); an oracle control run was left running.
- Also (other session's finding on #382876): the instruction now states "10240 MB of disk storage"
  (**minimal AI edit, disclose**: "2 CPUs and 4 GB of memory" → "2 CPUs, 4 GB of memory and 10240 MB
  of disk storage").
- Prevention: `make_upload.py` refuses an instruction requirement (no network / unprivileged /
  read-only) without matching code in `tests/`, and refuses a network abort guard;
  REVIEW_CHECKS C2.3, CLAUDE.md, memory.

### 6.15 Auto review 2026-10-17 (4.6), second run: Execution contract check 4 FAIL (io_uring)

Coverage now PASS. New finding: "the runner's seccomp filter also makes Linux io_uring unavailable
(test_state.py:290-336), an I/O restriction not disclosed in the instruction". Every restriction the
verifier places on the program is part of the execution contract.
- Filter: 32-bit system calls now fail with EACCES (were: kill), so every restriction behaves alike.
- **Instruction (minimal AI edit, disclose):** added after "The program must run without network access
  and as an unprivileged user.": "During grading, creating any socket other than a local `AF_UNIX` or
  `AF_NETLINK` socket fails with a permission error, and so do `io_uring` and 32-bit system calls."
- Verified: network block with internet on PASSED; oracle control with the filter = 1 (26/26, 410 s).
- Prevention: `make_upload.py` refuses a filter restriction (io_uring, AF_UNIX, AF_NETLINK, 32-bit) that
  the instruction does not state; REVIEW_CHECKS A6.4.

### 6.16 Auto review 2026-10-17 (4.6), third run: Writing quality check 6 FAIL (two readings)

Finding: "It is independent of event arrivals, other instruments, and other sessions" permits two
readings (statistically independent of the realised arrivals, which conflicts with an arrival rate
driven by the level, vs exogenous). **Minimal AI edits to the instruction (disclose):**
1. "It is independent of event arrivals, other instruments, and other sessions, while its statistical
   behaviour is the same for all instruments and sessions within a dataset." -> "The activity level is
   exogenous: its path is not influenced by the events, and the levels of different instruments and of
   different sessions are mutually independent. Its statistical behaviour is the same for all instruments
   and sessions within a dataset." (also removes the "It" that now followed the correlation sentence)
2. "where $ u $ is measured" -> "where $ u \ge 0 $ is measured".
3. "$ c_j > 0 $ ... $ \gamma_j > 0 $" -> "$ c_j $ ... $ \gamma_j $" (implied by the stated ranges: Check 1).
4. The kernel-range sentence moved after the "Thus, A[i][j] is the expected number ..." sentence so
   "Thus" again follows from g_j being a density.
README wording aligned. Prevention: make_upload refuses "independent of the events/arrivals";
REVIEW_CHECKS A1 check 6 note (pronouns and "Thus" after insertions). Instruction-only change: no re-runs.

### 6.17 L2 review of platform slot #380007 (2026-11-14, Saurabh; score 4.67): REJECTED on Evaluation framing; v1.1.0

**Slot mapping (author, 2026-11-14):** this folder (`tasks/task-381730/`, docs, dev, GitHub) is submitted on the platform
as **#380007**; the 381730 slot was improper on the platform. Reviews quoting "Task ID: 380007" mean this task.

The review covered the 2026-10-17 upload (commit 6dcf357c; it quotes the io_uring sentence added that day). Only
instruction.md was flagged, Evaluation framing (three sub-checks):
- Evaluator named: line 26 "The grader checks every entry ...";
- Grading mechanics: line 22 "The program is graded on six hidden datasets", line 24 "During grading, creating any
  socket", "At grading time, only the Python standard library", line 26 "The task passes only if every check succeeds";
- Grading-framed limits: line 24 "Each run of the program (one per hidden dataset) has a 600-second wall-clock limit".

Under CLAUDE.md a rework is rebuilt from the current folder with every rule added since the last upload:
`make_upload.py --check 381730` listed 39 refusals before this work (instruction framing / pass-fail form / socket API
naming / regex code spans / "about" hedges; the verifier predated the template: no enforced CPU/memory/disk limits, no
kernel-level package rule, no atomic reward publish, no protected zero, parametrize, data dir inside the working
directory, binary-float output parsing, offline probe with DNS lookup; no invariant ledger; unpinned dependency closure;
README sections required since the L2 reviews of #393448 / #392762).

**Instruction (AI edits, disclose every one on the form):**
1. Paragraph 4, shape: "it has no features shorter than about an hour, although it can change by up to about a factor of
   2 within the first or the last hour of a session" -> "for any instrument $ i $ and any two times $ t $ and $ t' $ of a
   session, the shape $ s_i $ of instrument $ i $ satisfies $ |\ln s_i(t) - \ln s_i(t')| \le |t - t'| / 3600 $, with times
   in seconds". Reason: hedge rule, and the old text was misleading: the steepest hour is mid-session, on the flank of
   the U-shape's minimum (max/min within 60 min: 2.45 on hidden_3 instrument 2, depth 9; 2.34 on dev_3), not the first
   or last hour (at most 1.91). Measured maximum |d ln s/dt| over all nine datasets: 0.925 per hour (8 % margin).
2. Paragraph 5, added: "The outage intervals are exogenous: no event influences when an outage starts or ends."
   (invariant ledger item 9: the reference restricts the likelihood to recorded time, which relies on it; the generator
   draws outages without reference to the events.)
3. "in the format described above" -> "in the same format as the development directories" (pointer-back phrase).
4. "`branching_matrix[i][j]` is the estimate of ..." -> "Entry $ j $ of inner list $ i $ is the estimate of ..."
   (no regex metacharacters in code spans).
5. Old paragraphs 22/24/26 replaced by four paragraphs in requirement form (house wording of #404488 / #404444):
   six additional datasets (no "graded", "hidden"); event counts made exact: "between 18,000 and 33,000 recorded
   events, at most 1.48 times as many as the largest development dataset" (measured 18,443-32,408; largest dev 21,992;
   ratio 1.474); the execution-contract sentence with every cap ("4 GB" -> "4096 MB"); the sequential-runs sentence;
   the sandbox sentence naming `socket`, `EACCES`, `io_uring_setup`, `i386`; the reset sentence in requirement form;
   "The program must exit with status 0 on each run."; read-only and temporary-file sentence with "the `HOME`
   environment variable"; the package sentence naming the dependency closure; the bounds sentence from the judge's own
   rewrite ("Every entry of the submitted `branching_matrix`, its spectral radius and each `endogenous_fraction` must
   lie within an absolute error of ...") and the pass/fail sentence variant 15. Dropped: "Do not rely on any information
   beyond the supplied data and files ..." (not enforceable as stated; the runs see only those files anyway).
6. Tolerances 0.10 / 0.07 / 0.10 -> **0.120 / 0.055 / 0.095** (author's decision 2026-11-14, "house rule"): the old
   values dated from v3 and followed no rule; the reference's worst A error on fresh seeds was 0.093 (margin 0.007).
   Rule: smallest multiple of 0.005 >= 1.25 x the worst absolute error of the 60 recorded correct fits on the hidden
   specifications (calibration_runs.jsonl: reference 36, hmm_coarse 12, lgcp_ar1 12): A 0.093009 -> 0.116261 -> 0.120;
   rho 0.042063 -> 0.052578 -> 0.055; f 0.075156 -> 0.093945 -> 0.095.

7. After an independent judge-style review (read-only subagent, 2026-11-14), further AI edits (disclose):
   "There is no ground truth in these development datasets." -> "The development datasets do not include the
   branching matrix or the endogenous fractions."; "sorted in ascending order" -> "sorted in non-decreasing order (two
   events can share a millisecond)" (1-5 tied milliseconds per dataset); shape symbol $ s_i $ -> $ h_i $ (clashed with
   the delay $ s $); "Your implementation should be placed at ... ; the entire directory will be collected." -> "Your
   implementation must be placed at `/root/estimator/estimate.py`, and any helper files it needs under
   `/root/estimator/`." (collection narration); "3×3" -> "$ 3 \times 3 $"; "the same format and session times" -> "the
   same session times" (format already stated for `<DIR>`); "18,000 and 33,000" -> "18,000 and 32,500" (consistent
   with 1.48 x 21,992 = 32,548); deleted "The six runs are made one after another, and no limit applies to their
   combined time beyond the 600 seconds of each run." (run-scheduling narration); "Packages installed during
   development will not be available in these runs." -> "The program must not depend on any other package, including
   packages installed during development." Declined: "submitted" (the judge's own rewrite uses it), "Runs have no
   network access" (house wording, mapped to test_graded_offline), the author's unflagged sentences.

**Verifier:** tests/ = dev/shared/verifier_template (2026-11-11 state, incl. the exact CPU-affinity watchdog, runtime gate,
atomic reward publish, isolate_packages.py) with names, data files (events / sessions / outages), keys and tolerances
adapted. The October tests are kept in dev/task-381730/superseded/tests_v1.0.0/. task.toml: version 1.1.0, [verifier]
timeout_sec 4200 -> 5400 (the template's pytest session bound is 4800 s). Both Dockerfiles pin the dependency closure.
tests/generate_data.py: docstring only (it claimed count correlation beyond 600 s is something "excitation cannot
produce"; multi-generation cascades also reach there); data unchanged (regen probe).
**Ledger:** dev/task-381730/invariant_ledger.txt (ALL STATED).
**Smoke (2026-11-14, fresh --no-cache --pull builds):** offline oracle in the agent image with --network none: exit 0 in
104 s, artifact = estimate.py only; ported verifier (old tolerances in that image): reward 1, 28/28, 28 unique CTRF
records, reward.txt only, 171 s. Oracle errors against the new bounds: at most 52 % of a tolerance (rho, hidden_5).
**Profile scan:** waived (`--waive-profile`), the author's standing decision to skip per-file profile scans by default
(docs/LESSONS_LEARNED.md, evidence budget).
**Blind trials:** Not run (author's decision): blind / model trials. The October trial records describe the statement
before the 2026-10-17 restrictions; they stay in dev/task-381730/evidence/blind_trials.md and are no longer shipped.
**Audit of the other tasks (same defect):** grader framing ("graded/grading", "hidden", "partial credit") also in
392870, 393406, 393413 (no register entry: not live); variant 13 ("The task is solved only if ...") still in 381774,
381775, 382876, 392739 (registered uploads), 393474, 393492, 393534, 393540, 394683, 404444, 404460, 404510. Reported to
the author; not patched here (other sessions own those folders).
**Identifiability re-run at the v1.1.0 tolerances (2026-11-14; TOL in identifiability.py updated, docstring's shape
sentence aligned with the log-slope bound; v1.0.0 results kept in dev/task-381730/superseded/evidence_v1.0.0/):**
unrestricted 35 of 122 shifts exact (hidden 1-5); correlation bound only: 2 exact; statement (bound + kernel ranges):
none exact, min 0.3 nats (hidden_4, rho +0.055; was 0.7 nats at the old 0.07), median 19.8 (was 16.8). The tighter
spectral-radius bound lowers the conservative second-order minimum; empirically the reference's rho error on hidden_4
replicates is at most 0.021 (bound 0.055).
**Pre-upload REVIEW_CHECKS pass (read-only subagent, 2026-11-14) and fixes:** instruction `\times` / README `\text`
had become TAB characters through shell-escape processing in an edit script (fixed with the Edit tool; whole folder
scanned: no tab left). Further AI edits to the instruction (disclose): "no event influences when an outage starts or
ends" -> "neither the events nor the activity levels influence when an outage starts or ends" (ledger item 9; the
generator draws outages independently of both); "the true realised share in that dataset" -> "the true realised share
of that instrument's recorded events that were triggered" (no antecedent). README: numbers aligned with the evidence
(alternatives' distance 0.021 / 0.024, pair-lag 3.6-6.7, 5,600-11,700 events per instrument), development-history
sentence removed, Physical premise as a table. Shipped now: science_controls.py + v4_core.py (the fitters that computed
the replayed negatives; were only in dev/), calibrate.py (repointed to the shipped copies), summarize_calibration.py,
fresh_build.txt (the validated agent image is the --no-cache --pull build itself; the verifier image reuses its package
layers). Comment-only edits after the final validation: tests/test.sh (backstop comment no longer cites the deleted
"combined time" sentence) and task.toml (4320 s); verifier behaviour unchanged.
**v1.1.0 built and registered (2026-11-14):** `python tools/make_upload.py 381730 --waive-profile` -> uploads/task-381730.zip
(200 files, 1.32 MB); `--check 381730 --waive-profile`: OK. Registered with `--mark-uploaded 381730 --on 2026-11-14`
(sha256 fd51c1e8e12b...; no earlier platform copy was archived locally). Final validation: final_validation.txt ALL AS
EXPECTED (offline oracle 160 s; five identical verifier runs, reward 1, 28/28; both alternatives live reward 1; 32/32
controls as expected; fault probes, read-only, regeneration and every isolation path PASS). Author: upload the zip to
platform slot #380007 and disclose the instruction edits of this section (items 1-7 and the review-pass edits).

### 6.18 Task Data Validation auto review of #380007 (2026-11-14, score 4.7): Security and Malicious Behavior FAIL

All other dimensions PASS, including instruction Evaluation framing (the L2 finding of 6.17 is resolved). Finding
(Destructive and DoS): solution/evidence/offline_oracle.py deleted an existing caller-supplied artifact directory with
shutil.rmtree. Fix: no deletion at all; an existing file or non-empty directory is refused before any container is
created (exit 1, message), an empty directory is removed with os.rmdir only. Tested 2026-11-14: a non-empty directory and
a file are refused with their contents intact and no container created; a run into an empty directory exits 0 with an
artifact byte-identical to solution/estimate.py (sha256 c232e80e..., 74 s). The shipped offline_oracle.txt (160 s run
into a new path) is unchanged: on a new path the script behaves exactly as before. Other shipped deletions audited and
safe: calibrate.py / run_controls.py / verifier_runs.py remove only their own tempfile.mkdtemp directories;
isolation_check.py and probe_readonly.py act on fixed paths inside a throwaway container. Prevention: make_upload.py
refusal (shutil.rmtree outside mkdtemp, rm -r of a variable in solution/*.sh), CLAUDE.md line, LESSONS_LEARNED entry.
Same pattern found in 20 other task folders (reported to the author, not patched). Zip rebuilt and registered: the
previous v1.1.0 zip (sha256 fd51c1e8...) archived as dev/task-381730/superseded/platform_copy_v1.1.0_fd51c1e8.zip; new
zip sha256 9e89a9c2...; --check 381730 --waive-profile OK.
