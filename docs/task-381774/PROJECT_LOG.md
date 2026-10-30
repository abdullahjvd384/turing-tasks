# Project log — TB-Science task #381774 (`rough-volatility-inference`)

Author: Abdullah Javed. Turing eval platform, project "Terminal Bench Science" (projectId 198).
Work done with Claude Code on 2026-10-06. This file records every step, decision, error and fix.

---

## 1. Idea selection

Lessons carried over from #381730 (Hawkes), where both frontier models passed twice:

- When the instruction states a model, strong agents fit it with flexible, modern methods.
- When **"be more flexible" fixes every trap**, the task does not break them.
- The new task therefore needs a bias that comes from **what is observed**, not from the model
  family.

Ideas considered:

1. **rough volatility** (chosen);
2. extreme-value return levels with declustering;
3. capture–recapture abundance with heterogeneity.

No overlap with the 70 approved TB-Science tasks. Statistics has only
`highdim-mediation-debiasing`, `small-area-equivalence` and `symbolic-regression`.

**The science.**

- Gatheral, Jaisson & Rosenbaum (2018) estimate H ≈ 0.1 with a log-variogram regression on
  daily realized variance.
- Cont & Das (2022) and Fukasawa, Takabatake & Westphal (2022) show that this regression is
  biased.
- The author chose this idea on 2026-10-06.

## 2. Prototype findings (scratch scripts, in order)

1. **Two opposing biases in the GJR regression** (prototype v1/v2):
   - **daily integration** makes H too high (+0.05 to +0.16 on true integrated variance);
   - **proxy measurement error and noise** make H too low.
   - The net textbook error depends on H: +0.06 at H = 0.05, −0.21 at H = 0.5.
2. **The variogram least-squares fit is too imprecise.**
   - The spread was 0.06–0.2. With the noise variance fixed from realized quarticity, the fit
     was biased (the delta method was off by 20–45%).
   - Switched to a **Whittle likelihood** with the aliased spectrum of daily-averaged fOU plus
     white measurement noise. This is the Fukasawa et al. approach.
3. **The smooth case needs realistic parameters.**
   - Slow mean reversion with H = 0.5 gave a log-vol s.d. of 1.6. That is unrealistic, and on
     calm days the proxy was swamped by noise.
   - Fix: choose κ per dataset so that the stationary s.d. of X is 0.39–0.53 (timescales of
     36–1000 days).
4. **5-minute data is not informative enough.** The Whittle spread was 0.045–0.07. Moving to
   **one-minute** data with realistic noise (ω ≈ 1–2e-4) cut it to about 0.025.
5. **Intraday weighting.** Integrated variance weights the open and close more heavily (the
   U-shape). The boxcar transfer function biased H by +0.03 to +0.08 on true IV, so the
   reference uses the estimated intraday weights. On the noisy proxy, boxcar and weighted fits
   agree, so this is not a discriminating trap.
6. **10 → 15 years.** The 10-year calibration (6 × 40 replicates) gave a reference s.d. of about
   0.03, with 0.04 at H = 0.5. The tolerance would have had to be about 0.11 to be safe. Moved
   to 3780 days.
7. **Price-level bug.** A driftless 15-year random walk took prices down to $8.78, where the
   one-cent tick exceeds a one-minute move (found by the blind trial, §4). Starting prices were
   raised to $264–595; all datasets now stay at or above $55.

## 3. Build

- `authoring/provenance/generate_data.py`:
  - exact fGn (Davies–Harte), fOU via the exact AR(1) recursion;
  - U/J intraday profile, compound-Poisson jumps, overnight returns;
  - iid noise and rounding to the cent;
  - gzip CSV with `mtime=0`, so output is deterministic.
- `solution/estimate.py`:
  - proxy: one-minute RV with jumps truncated (bipower + intraday profile), minus 2nω² (pooled
    first-order autocovariance);
  - Whittle: aliased (±60) intraday-weighted fOU spectrum plus white noise; free H, η, κ, s²;
  - about 8 s per dataset.
- `tests/test_state.py`: the hardened harness from #381730 (runner user, in place, no symlinks,
  private workdir, kill all runner processes). Output contract: exactly `{"hurst": number in
  (0, 1)}`. Check: `|ΔH| ≤ TOL_H` on each of 6 hidden datasets.
- `authoring/evidence/variants.py`:
  - flawed estimators: `gjr_rv5`, `gjr_robust`, `whittle_point`, `whittle_nonoise`;
  - positive variants: `whittle_box`, `whittle_rk` (a Parzen realized-kernel proxy).
  - A least-squares variogram variant was dropped: it failed hidden sets 2 and 6 on efficiency
    grounds.
- `controls.py` / `run_controls.py`: 16 controls through the real verifier image.

## 4. Blind expert trial (proxy for a frontier agent)

An Opus agent got an internal test brief built only from the facts checklist, plus the dev data.
It ran in an isolated sandbox and was asked to validate by simulation.

- **Result:** it found both biases itself. Its method used 30-minute blocks, the exact
  block-averaged fOU spectrum and Whittle on differences, with a parametric noise model.
- **Hidden-set errors:** +0.006, −0.001, 0.000, −0.013, −0.018, −0.021, so it **passes**.
- **Conclusion:** a model that self-simulates the stated model can solve the task. Every
  textbook or partial method fails in 100% of calibration replicates.
- **Follow-up tried:** volatility-dependent microstructure noise. It does not bite: the blind
  estimator's worst error was 0.065. Not adopted.
- **Decision (author, 2026-10-06):** ship the current design and let pass5 decide. Fallback if
  no model is broken: the multi-factor redesign. H becomes the *small-scale* exponent, and a slow
  second volatility factor makes daily-frequency fOU fits biased ("rough vs multi-factor"
  debate).

## 5. Final calibration (2026-10-06/07, home PC)

- Checked first that the 27 replicates already in `calibration_runs.jsonl` come from the current
  code: hidden 1, rep 0 reproduces in the verifier image (−0.01971 vs −0.01973).
- Extended to **60 replicates × 6 hidden sets × 7 estimators** (360 fits per estimator) in the
  verifier image (pinned numpy 1.26.4 / scipy 1.13.1), 2 workers, about 95 min.
  - `calibrate.py` now resumes (skips finished (spec, rep) pairs). This mattered: Docker Desktop
    restarted the container once mid-run, and nothing was lost.
- Result:
  - reference worst |error| 0.081 and `whittle_box` worst 0.085, both on hidden 6 (H = 0.5,
    s.d. 0.036);
  - every flawed method fails ≥ 1 hidden set in 100% of replicates, and its smallest error on
    its biased set is ≥ 0.120.
- **`TOL_H = 0.10`** (was a 0.08 placeholder; the reference fails 0.08 in 1 of 60 replicates).
  The realized-kernel variant passes 96.7% (2 misses on hidden 6, ≤ 0.109).
- Oracle on the actual hidden files: +0.025, +0.016, +0.016, −0.003, +0.001, +0.011.
- Data check: 8 of 9 shipped files are byte-identical to a Linux regeneration. In hidden 4, 21
  prices differ by one cent (rounding ties, Windows vs Linux libm). The reference agrees to
  1e-6, so the data was left unchanged and the difference is documented in DATA_PROVENANCE.md.
- README Difficulty: the no-noise Whittle undershoots by −0.10 to −0.17 (was "−0.12").

## 6. pass5RewardValidation failed (run #21290, 2026-10-07) → redesign (v2, v3)

v1 was uploaded with `TOL_H = 0.10`. Every rollout of `openai/gpt-6-sol [max]` and
`anthropic/claude-opus-5-5 [low]` reached reward 1. The cause was the same as #381730 v1–v3: a
fully stated model whose natural estimator (Whittle on a noisy, integrated RV proxy) is
correct. The author asked for a thorough fix.

What was tried, in order (all prototypes in `.calib_tmp/`, not in git):

1. **v2: smooth multi-week component Z** (X = Y + Z; H = small-scale roughness; Bennedsen,
   Lunde & Pakkanen 2022 decouple roughness from large-scale behaviour).
   - Full-band methods are biased +0.1 to +0.6. A band-limited block Whittle reference
     (> 0.5 rad/day) works.
   - Blind trial A (quick Opus) **passed**: told that Z is smooth, it added a `C k²` term and
     used short lags.
   - Lesson: an announced feature gets modelled.
2. **OU-type (Markov) second factor.** It breaks the quick program (+0.15 to +0.2) but is only
   weakly identified against rough Y for H ≥ 0.1. The reference with an OU term was off by up
   to −0.18, and model selection by likelihood ratio could not separate the cases (LR 3–8 vs
   0–1). Dropped as ill-posed.
3. **Day-to-day varying microstructure noise** (v3).
   - One-minute pipelines with a pooled, rolling or per-day noise level are biased by about
     +0.5: the correction error is shared by every block of the day.
   - A per-day noise estimate from one-minute autocovariances has about 70% relative error.
   - Lognormal day-to-day variation was too heavy-tailed (references unstable). Bounded
     log-uniform variation with half-width 0.35 works.
   - Combining both traps in one dataset made every estimator unstable, so each hidden set
     now carries one trap.
   - The band-limited Whittle reference was unstable on noise sets (day-level proxy errors live
     below one cycle per day). The **new reference is a small-scale variogram fit**: 30-minute
     blocks from sparse 2–6 minute returns, pooled noise level, exact block-averaged fBm
     variogram + noise at lags of 30 minutes to 1 day, WLS. About 5 s per dataset.
4. **Final calibration** (50 replicates × 6 hidden sets × 10 estimators):
   - reference worst error 0.072;
   - `vario_15min` worst error 0.083, passes 100% at 0.09; `vario_hourly` passes 88%;
   - the first quick trial's program passes 6%; the v1 careful program 0%; GJR 0%.
   - **`TOL_H = 0.09`.**
   - Oracle on the actual hidden files: |err| ≤ 0.033.
5. **Blind trials on the final statement** (`authoring/evidence/blind_trials.md`):
   - quick C passes (errors ≤ 0.061; cross-variogram of interleaved halves, per-day
     multiplicative noise correction);
   - careful D fails hidden 6 at 0.09 (+0.094, systematically high).
   - Three of the four agent programs written for this task family fail v3.
   - Agent D force-killed all python processes during its run (no data lost).
6. **Option 2** (also grade vol-of-vol η, for a stated-model-but-natural-estimator-wrong trap)
   was offered: about 6–8 h with a go/no-go. **The author chose option 1**: upload v3.

`instruction.md` changes made by Claude (**the author must rewrite them in their own words and
disclose them**):
- the model paragraph: `X = Y + Z`, Y fOU, Z smooth multi-week (unknown, may be negligible),
  H = small-scale roughness exponent;
- the noise sentence: "The size of the noise is not constant: its variance changes from one
  trading day to the next."

The facts are in `instruction-facts-checklist.md` §B.

## 7. Status / next steps

- [x] v3 design, data, reference, variants, calibration (`TOL_H = 0.09`), docs.
- [x] Controls (20) through the verifier image: all as expected (agent C's program passes,
      agent D's fails hidden 6). Harbor oracle ×5 = 5/5 (job 2026-10-08__03-25-59), nop = 0,
      offline: build 128 s, solve 8 s, no leaks. `runs.md`, README Verification written.
- [x] Author rewrote the model paragraph and the noise sentence in their own words (2026-10-08).
      Claude only joined them in: ended the intraday-pattern sentence after "same on every trading
      day." (adding "and" before `s`). Disclose on the form that the model and noise passages were
      first drafted with AI help and then rewritten by the author. `conventions.md` aligned with the
      new wording (Y is no longer called stationary; irrelevant for H).
- [ ] Commit (task paths only), push, build `uploads/task-381774.zip`, upload, then validator,
      auto-review and pass5.

### 7.1 Auto-review "Writing quality and form" FAIL (Check 1, expert voice)

The reviewer flagged narration and repetition. The reviewed text also contained a realized-variance
paragraph, `$$` equations and κ_i / η_i that are **not** in the repo's instruction.md: that copy
was edited outside the repo. Fixed in the repo version by deleting sentences only (no new prose):
- "In other words, one trading day runs from 09:30 to 16:00, while the overnight period does not
  advance the volatility clock." (repeats the volatility-clock sentence);
- "Treat these as properties of the recorded data." (filler);
- "There is no partial credit." (repeats the pass/fail rule);
- "Do not rely on information that is not available through the supplied data or files under
  /root/estimator/." (repeats the "must not depend on files outside ..." sentence).

### 7.2 Auto-review: "Writing quality" Check 7(d) and "Genuine solution" FAIL

- **instruction.md:** math was written as inline code. Converted to `$ ... $` and two `$$` blocks
  (σ_t definition, fOU SDE). No wording changed; names, paths, the command and the `hurst` key
  stay as code.
- **solution/estimate.py:** `fit_hurst` had a constant fallback (`best else 0.25`), which is
  forbidden even if unused. Replaced by non-negative least squares over the H grid when no H
  admits an unconstrained fit. It never triggered: the six calibration rows with H_hat = 0.25
  all had admissible fits (0.25 is a grid point), and the oracle outputs on the hidden files are
  identical. The oracle control scores reward 1.

### 7.3 Project-wide reviewer rules applied (2026-10-08, from #381730's human review)

Brought in line with the rules learned on #381730 (see `docs/task-381730/PROJECT_LOG.md` §6.9), on the
author's request:

- **`authoring/` → `dev/task-381774/{evidence,provenance}`** (git mv, history kept; never
  uploaded). Paths fixed: `generate_data.py` writes `dev_truth.json` next to itself and defaults
  to `tasks/task-381774`; `run_controls.py` uses its own folder; `variants.py` finds the reference
  in `tasks/task-381774/solution/` (only when that path exists: inside `/root/estimator` there are
  too few parent directories, which first crashed every staged control with an `IndexError`;
  fixed and re-graded). The moved generator reproduces the shipped files: 10 of 12 data files
  byte-identical on Windows; hidden 1 differs in 7 of 1,477,980 prices by one cent (rounding ties,
  Windows vs Linux libm, as before), and only the informational `sd_log_iv` differs (1e-12).
  Every graded H is identical.
- **No personal information in `task.toml`** (`authors = []`, author fields and
  `relevant_experience` empty).
- **Caches and a stray `task-381774.zip` inside the task folder** deleted (untracked).
- **Reward path:** `tests/test.sh` is now the protected script from #381730; `test_state.py`
  locks `/logs/verifier` before any submitted code runs and kills runner processes in a
  `finally`. `write_reward` now plants `reward.json` too; new exploit `reward_daemon`.
  `run_controls.py` emulates Harbor (world-writable log dir, `reward.json` first).
- **Re-verification:** 21 controls all `as_expected` (both reward exploits 0, no `reward.json`
  left; failed-check counts unchanged); Harbor oracle ×5 = 5/5 (job 2026-10-08__11-08-59,
  oracle 6–14 s, verifier 55–77 s), nop = 0 (job 2026-10-08__11-14-52). The agent environment
  did not change, so the earlier offline run stands.
- README: `authoring/` paths removed, "Reward path" paragraph and the two reward-exploit rows
  added, run line updated. `tools/make_upload.py 381774` → `uploads/task-381774.zip`.

## 8. Environment notes (this machine)

- `.venv` (Python 3.11, pinned stack) for local runs; Docker Desktop for the verifier image.
- Another Claude Code process repeatedly cleans this project's temp folder, which wiped sandboxes
  and background-task output files. Keep long-running outputs inside the repo, or in
  `.calib_tmp/` (gitignored); `run_controls.py` honours `CONTROLS_TMP`.

## Port to the 2026-10-17 rules (L2 reviews of #381730 / #382876; auto review of this task)

Earlier auto review (Writing quality 7d: math as code; Genuine solution: `return best[1] if best else
0.25`) was already fixed in commit 1b7ee43 (math markup; NNLS fallback that always computes). Both are
now enforced for every task by `tools/make_upload.py` (math-in-code lint, constant-fallback lint).

Port (this session):
- Stale untracked `tasks/task-381774/authoring/` (a subset of `dev/task-381774/evidence`) moved out of
  the upload folder.
- Dockerfiles pinned by digest, one `RUN pip install` of exact pins per line, `requirements.txt`
  removed, pytest pins, runner uid/gid 59999 without home; `test.sh` with literal paths.
- `tests/test_state.py`: one `_contract()` (exact key, JSON number not string/bool, finite, in (0, 1))
  called by the accuracy test before comparing (the old `_hurst` accepted numeric strings); isolation +
  no-network infrastructure ported from #390027 (`tools/port_verifier.py`); 14 checks.
- `task.toml`: schema 1.4 new structure (`turing/rough-volatility-inference`), explicit
  `[verifier.environment]` 2 CPUs / 4096 MB / 10240 MB.
- **`instruction.md` (minimal factual edits by Claude at the author's request, disclose):**
  - "together with occasional price jumps." → "together with price jumps that occur at an average
    rate of at most 0.25 per trading day."; "The data can also contain occasional price jumps." → "The
    data can also contain the price jumps described above." (generator: at most 0.20 per day)
  - Z: "It changes gradually over periods of several weeks or longer; its covariance structure,
    magnitude, and timescale are unknown ..." → "Its standard deviation is at most 0.6, and for every
    lag of $ d $ trading days the correlation between its values $ d $ days apart is at least
    $ 1 - 0.01 d^2 $; beyond that, its covariance structure, magnitude, and timescale are unknown ..."
    (generator: s.d. at most 0.50; (1 − corr)/d² at most 0.0039). Needed for identifiability: a weaker
    "corr ≥ 0.99 within a day" would let a fast smooth wiggle mimic a different H at 30-minute lags.
  - "small independent microstructure noise" → "independent microstructure noise ..., whose standard
    deviation on the log-price scale is at most $ 4 \times 10^{-4} $ on every trading day"
    (generator: at most 2.84 × 10⁻⁴).
  - Execution contract: every per-run cap (600 s, 2 CPUs, 4096 MB, 10240 MB disk), the network
    restrictions, the exit-status rule, the exact between-run reset.
  - Tolerance stated: "A numerical tolerance is used, but its value is not specified here." → "... must
    be at most 0.09." (rule: state the tolerances; equals TOL_H).
- README: Verification rewritten (isolation, offline, contract-first, generator shipped) and a new
  **Identifiability** paragraph (bounds, $ 0.0072 d^2 $, Z share ≤ 0.51% at 30 minutes); evidence
  `identifiability_bounds.py` / `identifiability.txt`.
- Controls added: `string_numbers` (0), `crash_after_output` (0), `state_carry` (1); exit-path
  isolation check; `ship_evidence.py` (new) ships calibration, controls, runs, blind trials as .txt and
  the generator to `tests/generate_data.py`.

## L2 review 496581 (2026-10-27): REJECTED, score 2 -> rework to the 2026-10-27 rules

**What the platform graded.** The 2026-10-08 upload (commit 0042cf9: the review's line numbers, `test_state.py:95-104,
102-115, 120-138`, match that file exactly), NOT the 2026-10-17 port (commit 15b1a22), which was never uploaded because a
completed task can only be re-uploaded on a rework request. Reconstructed with `git archive 0042cf9:tasks/task-381774`
into `uploads/submitted/task-381774.zip` and registered, so `--check` audits it (15 current rules broken).

**Findings.** (1) Reference-Object Anti-Cheat Isolation and (3) Runtime gate, both on the old `_run`:
`subprocess.run(capture_output=True, timeout=600)` captures stdout/stderr through pipes, so on a timeout it kills the
direct process and can then wait without a deadline for a pipe held open by a detached child; runner cleanup came only
after that call, and a non-zero exit was logged but could still yield a passing answer. (2) Writing quality check 1:
"The data can also contain occasional price jumps" repeats "together with occasional price jumps" (the folder's
2026-10-17 rewrite, "... the price jumps described above.", is the same padding). The judge classed the invocation,
sandbox and library sentences as contract (exempt) and noted, without failing, that the opening paragraph states the
input contract rather than a backstory.

**Changes (2026-10-27, Claude at the author's request).**
- `tests/test_state.py` rebuilt on the infrastructure of `tasks/task-393474` (passed every platform check): `_run` with
  `Popen`, stdin/stdout `/dev/null`, stderr to a file in a root-only directory, `proc.wait(timeout)` on the process
  (never on a pipe), `killpg` + kill of every runner process + purge of every runner-owned file and IPC object on every
  exit path, output used only on exit 0; the `--data-dir` in its own root-owned read-only directory outside the empty
  working directory; output parsed with `parse_float=decimal.Decimal` and the (0, 1) range checked on the exact value;
  `_lock_reward_dir` 0700 + assert; NET_PROBE / `test_graded_offline` requiring exit 0 (every non-local socket refused
  with a permission error, AF_UNIX usable, io_uring refused, fixed public IPs only, no name lookup); ALLOWLIST_GUARD +
  `test_package_allowlist`. 15 checks now (offline, allowlist, presence, two per dataset). `tests/test.sh` copied from
  `tasks/task-393534` (root-only reward directory during pytest, post-pytest runner sweep, 0755 reopen).
- `instruction.md` (DISCLOSE): deleted "The data can also contain the price jumps described above."; "The grader will
  evaluate the program on six hidden datasets ..." -> "The program must handle six additional datasets ..."; the
  execution-contract paragraph rewritten in the requirement form of #393474 (per-run limits, `socket()` / `EACCES` /
  `io_uring_setup()` / `i386` named, no-persistence requirement, exit 0, allowed packages); "read-only during grading" ->
  "read-only during each run"; "For each hidden dataset ... The result is pass/fail: ..." -> "On each additional
  dataset, ... must be at most 0.09. The deliverable must meet every listed bound on each of the six additional
  datasets; meeting only some bounds does not satisfy the task." (variant 12). No model fact changed.
- README Verification: offline / allowlist / no-pipe / data-dir paragraphs, root-only reward path, 15 checks, five new
  control rows (duplicate key, unlisted package, direct dependency, network-dependent, empty-workdir probe), agent C's
  row labelled as the structurally independent correct implementation.
- Controls: `duplicate_key`, `unlisted_package`, `direct_dependency`, `needs_network` (expected 0), `empty_workdir`
  (expected 1) added to `controls.py` / `run_controls.py` (which now grades with `--cpus 2 --memory 4096m`).
- Independent comparator: the README's "informational" band-limited Whittle was NOT usable (24/50 calibration
  replicates pass, worst |error| 0.594). Agent C's program (`blind_trial_quick_final/`, a different author, no sight of
  the reference) is the independent implementation: `variants.py` gained `quick_trial_final` and it is being calibrated
  on the same 300 replicates (`calibration_runs_quickfinal.jsonl`, seeds identical to the main run; merge with
  `merge_quickfinal.py`, then `summarize_calibration.py`, `ship_evidence.py`).
- `tools/make_upload.py`: refuses "also ... described/mentioned above" pointer-back sentences; CLAUDE.md and
  REVIEW_CHECKS A1.1 record the review.

**Pending before upload (Docker unavailable on 2026-10-27: other sessions' fits held the machine at 100 % CPU, under
1 GB free).** (a) DONE 2026-10-27: agent-C calibration 50/50 replicates pass at 0.09, worst |error| 0.081, 0 failed fits (merged into `calibration_runs.jsonl`, README and calibration.md rows added); (b) DONE 2026-10-27: all 29 controls as expected on the ported image (careful agent's program now fails 1 check, hidden_6, not 3), no `reward.json` left; isolation ALL PASS; Harbor oracle 1.0 (0 exceptions, 1 min 46 s), nop 0.0; README caption and runs updated; (c) DONE: zip rebuilt, `--check 381774` clean; (d) ask the platform for the rework upload; (e) `--mark-uploaded
381774`. Disclose every instruction edit above plus the 2026-10-17 ones in the AI-assistance statement.

