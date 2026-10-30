# Project log — TB-Science task #393448 (`batch-plant-alarm-lockout-cascades`)

Built with Claude Code on 2026-10-20 at the author's request: "a new mathematics task (applied mathematics,
formal mathematics, operations research or statistics), exceptionally challenging and research-level,
original, rigorous and objectively verifiable; follow every project and AR requirement (qualityChecks,
pass5RewardValidation); **no blind trials or other model trials** (credit limit, time); static review
instead; do not claim checks that were not run". Another session was building #393445 at the same time
(4 CPU cores shared): calibration and controls wait until the author frees the cores.

Metadata: `mathematical-sciences` / `statistics` / `point processes: self-exciting process inference under
non-paralysable dead time`; schema 1.4 new structure (`turing/batch-plant-alarm-lockout-cascades`).

## 1. Design choice

The difficulty core with the best pass5 record in this repo is kept: #381730's hidden persistent activity
level shared by the types (form not stated; both pass5 models failed #381730 and #390027; #392739 D3
hardening after GPT-6's pooled smoother) and the heavy-tailed truncated power-law kernel. The polled
times / lost codes of #393406/#393413 and the clock offsets of #393445 are NOT reused. The new layer:

**Re-annunciation lockout = non-paralysable dead time per type, with the suppressed events still
propagating.** A batch plant's alarm system suppresses a repeat alarm of the same type for a fixed
lockout after one has been recorded (ISA-18.2 practice against chattering alarms). The suppressed alarms
are real process events: they trigger later alarms of every type. Dead-time corrections are textbook for
Poisson counters; for a self-exciting process they are not: the lost events are latent parents.

Three ways to treat it, measured on the first prototype (dev_1 spec, lockouts 30/45/25 s):
- ignore the lockout: the enforced spacing reads as no self-excitation, diagonal of A fitted at 0.00
  (errors up to 0.30);
- mask (the dead-time correction of the likelihood: each type's own lockout windows removed from its
  observed time): fixes the missing self-pairs but not the lost parents; 15-18 % of recorded alarms
  have a suppressed parent, so their children are read as background or credited to the wrong alarm
  (A[2][2] 0.50 vs 0.32, f[0] 0.18 vs 0.32, kernel exponent pinned at its bound);
- impute (reference): the suppressed alarms of every lockout window are latent events, re-drawn by an
  independence Metropolis-Hastings move whose proposal is the window's conditional law (Ogata thinning
  given every other alarm, the parameters and a level path drawn by FFBS); the acceptance ratio is then
  the likelihood of everything else (later alarms, other types inside the window, compensators).
  Verified: with every parameter frozen at the truth the sampler reproduces the true suppressed counts
  and the realised fractions (f 0.313/0.395/0.367 vs 0.321/0.399/0.375).

## 2. Identification problem found and fixed (2026-10-20)

With per-type kernels g_j and long lockouts, the stochastic EM drifted from the truth (A[0][0] 0.30 ->
0.20, (c_0, gamma_0) 6/0.5 -> 17/0.9), also with a constant level and no outages, but not with the kernel
frozen at the truth (A[0][0] stayed at 0.27-0.28). Cause: a lockout hides every short same-type lag,
where the power law has most of its mass, so A_jj trades off against the shape of g_j. Shorter lockouts
(10-18 s) remove the ridge but weaken the crux (mask then misses by only 0.095 / 0.071). Fix tested next:
**one delay density shared by all triggering types** (stated), so that the cross-type pairs, which the
lockouts never hide, pin its shape.

**Shared kernel adopted (v1).** On the long-lockout dev_1 spec with one shared (c, gamma): reference from
the truth 0.058 / 0.051 (A / f), mask 0.133 / 0.122. The generator now draws every delay from one density
per dataset (stated in the instruction: "the same for every pair of types").

## 3. Speed and determinism

- `masses_j` inside the kernel optimiser dominated: replaced by per-iteration region offsets
  (`region_offsets`, `masses_off`).
- The lockout-window sweep dominated next (0.66 s per sweep): shifts are 16 h apart, beyond the 600-s
  support, so the sweep runs in parallel over shifts (`prange`), each shift seeded `seed + 7919 * shift`;
  two runs give byte-identical output.
- Schedule: 15 masked-likelihood warm-up iterations (plain EM on the recorded alarms drives every A_jj to
  0, because the lockouts hide all short same-type lags), then stochastic EM with 2 complete-data EM
  updates per sweep during the burn-in, 1 during averaging.

## 4. Prototype r0 (v1 specs, lockouts 20-60 s)

Reference: hidden_1 0.033 / 0.043, hidden_2 0.085 / 0.058 (rho +0.106), hidden_3 0.068 / 0.023,
hidden_4 0.072 / 0.024 (A / f). Off-diagonal entries within 0.03; the misses are the diagonal entries of
types whose lockout is 40-60 s with a short kernel (CDF(tau) ~ 0.8: A_jj is extrapolated from the 20 %
of the self-kernel beyond the lockout).

Exit-path isolation check in the verifier image: ALL PASS (ok, crash, no output, invalid JSON, timeout).

## 5. v2 specs (2026-10-20)

30 shifts (was 20) and lockouts 15-40 s (was 20-60): at most ~70 % of the self-kernel hidden by a lockout;
7,608-11,167 recorded alarms per hidden set (#393413 had 7,877-12,275), 11-18 % with a suppressed parent.

## 6. instruction.md provenance (DISCLOSE in the AI-assistance statement)

Derived from the author's #393413 instruction (itself derived from #393406) by substitution of domain terms
(alerts -> alarms, trading system -> batch plant's control system, trading sessions -> production shifts,
market-activity level -> process-disturbance level, alert-log outages -> alarm-historian outages, file and
column names `alarms.csv`, `shifts.csv`, `shift`, type labels). Sentences written or changed by Claude
(minimal, factual; the author may reword them):
1. removed: the polling, poll-gap, unmapped-code and `polls.csv` sentences of #393413 (no polling here);
2. new: the `lockouts.csv` sentence with the recording rule ("an alarm of type $ i $ that occurs at time
   $ t $ is recorded if and only if $ t $ lies in a shift and outside every outage and no alarm of type
   $ i $ was recorded in $ [t - \tau_i, t) $") and "Alarms that are not recorded do not start or extend a
   lockout, and the lockout of one type does not affect the other types.";
3. changed: the kernel sentence now states one delay density $ g $ "the same for every pair of types" with
   $ 3 \le c \le 30 $ and $ 0.4 \le \gamma \le 0.9 $ (was $ g_j $ per triggering type);
4. changed: "in the true alarm times, recorded or not"; the outage sentence became "Alarms that occur during
   an outage or are suppressed by a lockout are not recorded, but they may trigger later alarms of every
   type.";
5. changed: endogenous-fraction clause ("whether that triggering alarm was recorded or not");
6. changed numbers: shape ratio 2.1 within one hour (measured 2.003); hidden-set sentence ("same format,
   shift hours, three types, recording rule, and 30 shifts", "Their lockouts are between 15 and 40
   seconds", counts and ratio); the tolerance values.

## 7. v3 lockout assignment (2026-10-20)

v2 prototype: hidden_2 A[2][2] +0.088 (c = 4, gamma = 0.45, 35-s lockout), hidden_1 0.051 / 0.043. Beyond the
lockout the only direct evidence of self-excitation is the kernel tail, and a heavy tail at 35-600 s
overlaps the level's regime persistence, so a long lockout on a strongly self-exciting type is weakly
identified. Rule (v3): types with A_jj >= 0.25 get 15-25 s lockouts; 30-40 s only for weakly self-exciting
types, several of them with strong cross-excitation (hidden_4 and hidden_6: type 1 -> type 0 at 0.20 /
0.26), where the suppressed alarms parent many recorded alarms of other types. Recorded alarms per hidden
set 8,615-11,131 (dev 9,333-11,010).

v3 prototype r0 (`dev/.../logs/proto_v3.*`): reference hidden_1-4, 6: 0.042 / 0.043 / 0.029 / 0.038 / 0.062 (A),
f <= 0.074; masked shortcut 0.119-0.200 (A), rho +0.177..+0.258 on all six sets: it credits the children of the
suppressed alarms to the alarm that opened the lockout, so the diagonal is overestimated (hidden_1 A[2][2]
+0.20, A[0][0] +0.14).

## 8. Review-rule ports (#393445 Task Data Validation AR, 2026-10-20)

- `_run`: the inputs go to a separate root-owned directory (`bpalarmdata_*`), the working directory stays
  empty; control `empty_workdir` (expected 1).
- `_contract`: output parsed with `parse_float=decimal.Decimal`, ranges checked on the exact written values;
  control `negative_zero` (expected 0).
- Noticed (not our task, reported to the author): #393445's `_probe` calls `shutil.rmtree(data, ...)` in a
  `finally` where `data` is undefined (NameError in the offline / allowlist probes).

## 9. Window-sweep cache

The acceptance ratio recomputed every affected alarm's full excitation; now each alarm's excitation is
cached at the start of the sweep and updated by the window's old/new contribution on acceptance (exact,
not an approximation). Frozen-truth validation repeated on v3 dev_1: imputed suppressed counts ~2,200 /
2,430 / 1,700 vs true 2,301 / 2,440 / 1,655; fractions 0.33 / 0.40 / 0.396 vs 0.35 / 0.422 / 0.411 (the
~0.02 shortfall is the outage alarms, whose children the model reads as background; not imputed).

## 10. Final calibration and checks (2026-10-20)

- Calibration (3 replicates x 6 hidden sets, `dev/.../evidence/calibration_runs.jsonl`, table in
  `calibration_table.md`): reference 18/18, 3/3 joint (0.076 / 0.097 / 0.101); MMPP comparator 18/18, 3/3 joint
  (0.084 / 0.058 / 0.077). Rule tolerances: A 1.25 x 0.0838 -> 0.11, rho 1.25 x 0.0973 -> 0.13, f 1.25 x 0.1014
  -> 0.13. Shortcuts, joint passes 0/3 each: mask 1/18 sets (0.301 / 0.296 / 0.094), session level 0/18, mask +
  session 0/18 (errors add: 0.603 / 0.910 / 0.543), ignore 0/18, GPT-6 smoother 1 and 1.5 min 0/18 each.
- Reference on the shipped hidden sets: worst 0.074 / 0.077 / 0.072.
- Bug found by the session-level control: the level log-sd estimate collapsed to 0 (one level per shift) ->
  division by zero -> NaN -> infinite thinning loop. Fixes: log-sd floored at 0.05; a proposal with a
  non-finite intensity bound (or > 20,000 thinning steps) keeps the old content. Reference output unchanged
  (byte-identical on dev_1). The oracle and mmpp controls were graded before the fix; Harbor's oracle run used
  the final code.
- Docker: buildx hung calling Windows git.exe through WSL interop when two streams built at once; stream B
  restarted with SKIP_BUILD=1; harbor.sh strips /mnt/c from PATH.
- Harbor (final code): oracle 1.0, 0 exceptions, 25 min 16 s; nop 0.0.
- Isolation check ALL PASS; regeneration byte-identical (sha256 3319f234...257e23e4).
- Not run (author's decision): blind agent trials / any model trials. Open risk: pass5 unproven.

## 11. Final instruction edits (static review, 2026-10-20; disclose with section 6)

7. recording rule boundary: "no other alarm of type $ i $ was recorded at a time in $ (t - \tau_i, t] $" (was
   $ [t - \tau_i, t) $; the generator records an alarm whose gap to the last recorded same-type alarm is >= tau,
   and with millisecond times and whole-second lockouts an exact tie is possible);
8. "in the true alarm times" (", recorded or not" dropped) and "Alarms that occur during an outage or are
   suppressed by a lockout still trigger later alarms of every type." (the "are not recorded" half restated
   the recording rule: Writing quality check 1).

## 12. L2 review rejection (2026-10-30, score 4.73, Scientific validity 1) and v1.1 rework

Feedback (all other dimensions 5): protected zero on every verifier failure path; task name too long; README claim
"correlation beyond 600 s can only come from the level" incorrect; the full-likelihood description needs a
qualification (outage alarms not imputed); add references, generation details, justified expert time; supply the
second defensible alternative and final-version validation (repeated hidden-run intermediates, recorded offline
oracle run). Root cause: the README followed the repo budget, not the platform documents in `docs/resources/`
(Trainer guidelines: 3-word names, offline oracle run; Data Quality checks 25 / 27 / 28). Lesson recorded in
`docs/LESSONS_LEARNED.md`, CLAUDE.md, REVIEW_CHECKS B1.8; `make_upload.py` now refuses every task missing these.

Changes (v1.1):
- `tests/test.sh`: root-only 0700 directory (port from #393474), `reward.txt = 0` written before pytest, `EXIT`
  trap rewriting it, pytest in the background under `timeout --kill-after=20 3900` (so SIGTERM reaches the trap),
  reward 0 for every status but 0. `_lock_reward_dir`: 0700 + assert + protected zero. New `diagnostics.json`
  (per-dataset values and errors, never read by Harbor).
- `task.toml` name `turing/alarm-lockout-cascades` (was batch-plant-alarm-lockout-cascades); README title,
  generator and verifier docstrings.
- Outage approximation measured from the generator's parent labels (`outage_facts.py`): 11-39 recorded alarms
  per hidden set (0.1-0.4 %) have a parent in an outage; reading them all as background lowers a fraction by at
  most 0.004. Correction: §9 attributed the ~0.02 frozen-truth fraction shortfall to outage alarms; they explain at
  most 0.002 of it on dev_1 (15 of 11,010 recorded alarms).
- Second correct alternative `solution/evidence/full_imputation_variant.py`: also imputes the outage alarms
  (30-s latent windows per type, same MH move, compensators over whole shifts). Dev_1: errors 0.031 / 0.019 / 0.036,
  reference 0.032 / 0.021 / 0.033, difference 0.010 (A) / 0.007 (f), 262 s under load.
- `solution/estimate.py`: comment-only fix of the header (one shared kernel; outage approximation stated).
- README: lag-correlation claim corrected (multi-generation cascades, Hawkes 1971); outage approximation; expert
  time 16 h with breakdown; references; data-generation paragraph; protected-zero reward path; final-version
  validation (below).

instruction.md edits (rule ports, DISCLOSE with sections 6 and 11; the author may reword them):
9. "Evaluation uses six hidden datasets ..." -> "The program must handle six additional datasets from the same
   family, with different parameters, ..."; "Each hidden dataset" -> "Each additional dataset" (Evaluation framing);
10. time-limit sentence -> "Each run, one per additional dataset, must finish within 600 seconds wall-clock using at
    most 2 CPUs, 4096 MB of memory and 10240 MB of disk storage.";
11. sandbox sentence -> "In every run, `socket()` fails with the permission error `EACCES` (`PermissionError` in
    Python) for every address family other than the local `AF_UNIX` and `AF_NETLINK`, and so do `io_uring_setup()`
    and every 32-bit system call (`i386`)." (Writing quality check 7);
12. "After each run, ..." -> "The program must not rely on processes or files persisting between runs: after each
    run, ..."; "A run counts only if the program exits with status 0." -> "The program must exit with status 0 on
    each run."; "read-only during grading" -> "read-only during each run"; "not be available during grading" ->
    "not be available in these runs";
13. accuracy paragraph -> "Each `branching_matrix` entry and the output matrix's spectral radius must be accurate
    relative to the true matrix, ... Absolute error must not exceed 0.11 for each matrix entry, 0.13 for the spectral
    radius, and 0.13 for each endogenous fraction. The task is solved only if the deliverable meets every listed bound
    on each of the six additional datasets; meeting only some bounds does not satisfy the task." (variant 13).
No tolerance, data or model change. Not run (author's decision): blind / model trials.

### 12a. RESUME POINT (paused 2026-10-30 ~12:40 at the author's request: CPU taken by the #393534 session)
Done: every folder/doc change above; variant smoke-tested on dev_1; `outage_facts.py` run (`logs/v11/`).
Not yet run (nothing about them may be claimed until they are):
1. `powershell -File dev/shared/docker_precheck.ps1` READY, `bash dev/shared/docker_wait.sh`.
2. In WSL, two streams in parallel (max two verifier streams): `bash dev/task-393448/evidence/final_validation.sh A`
   and `... B` (call via a script file / `MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/.../final_validation.sh A`).
   A = offline oracle run + 5 verifier runs on the oracle artifact; B = full_imputation, mmpp, nop, write_reward,
   reward_daemon, crash_after_output, read_truth (control_results_v11.json), 4 reward fault probes, isolation, regen.
3. `python dev/task-393448/evidence/summarize_final.py` -> `logs/v11/final_validation.txt`.
4. README: replace the placeholder `OUTAGE_DIFF` (max |variant - reference| on the hidden sets); confirm the
   claim "the full-imputation variant meets every tolerance on the six hidden sets" or remove it; add the
   Controls row for `full_imputation` (state that it shares the reference's code except the outage imputation);
   add a "Final-version validation" paragraph (offline oracle run, "five verifier runs" with identical rewards and
   diagnostics.json, fault probes, re-graded mmpp) and update Runs/Harbor/Evidence lists; ship `outage_facts.txt`,
   `final_validation.txt`, `full_imputation_variant.py` and the updated `control_results.json`/`runs.txt` in
   `solution/evidence/` (via `ship_evidence.py`; fix runs.txt title/§9 outage sentence).
5. `make_upload.py --check 393448`, REVIEW_CHECKS walk, build zip, commit only 393448 paths + tools/docs/CLAUDE.md.

### 12b. Final-version validation (2026-10-30, resumed at the author's request, two streams in parallel)
All in the real images, final code and verifier (`dev/task-393448/evidence/logs/v11/`, shipped summary
`solution/evidence/final_validation.txt`):
- offline oracle run (agent image, `--network none`, `solve.sh`): exit 0, 335 s, artifact sha256 = solution/estimate.py;
- five verifier runs on that artifact: reward 1 each, 27/27 checks, identical pytest outcomes and CTRF test
  outcomes, byte-identical diagnostics.json (sha256 6f0440fb...); 610-1421 s per run of six sets (the long ones
  overlapped a second stream). Reference errors on the hidden sets (final code): worst 0.085 / 0.083 / 0.073
  (hidden_2 A, hidden_2 rho, hidden_4 f); the 2026-10-20 local numbers in runs.md were from older code, replaced;
- second alternative `full_imputation`: reward 1, 0 failed, 629 s; differs from the reference by <= 0.065 (A,
  hidden_6) / 0.025 (f, hidden_5), mostly MC/seed variation; `mmpp`: reward 1, 817 s;
- every one of the 26 v1.0 controls re-graded on the final verifier: all as expected, identical failed-check counts;
- reward fault probes: collection error (exit 2), session time bound (exit 124), SIGTERM (143), SIGKILL (137):
  reward.txt = 0 by root on each, no reward.json; after SIGKILL the dir stays 0700 with the zero inside;
- isolation ALL PASS; regeneration byte-identical (ground_truth sha256 3319f234...).
- Incident: first control step hit a SyntaxError in run_controls.py (an edit turned \n escapes into newlines);
  fixed (WRAPPER constant) and re-run. CTRF lists 7 test functions (parametrized checks grouped); the 27 checks are
  compared from pytest -rA lines.
- Last verifier edit after the runs: `_write_diagnostics` no longer uses json.loads (make_upload's duplicate-key
  check flags every plain json.loads); re-checked with one more oracle run + nop (logs/v11/recheck.log).

### 12c. Independent checklist review and pass 2 (2026-10-30)
A read-only reviewer subagent walked REVIEW_CHECKS against the folder. Fixed from its findings:
- test.sh: the protected zero and the EXIT trap now come first (before chown/chmod); reward.txt is never deleted
  after that, only overwritten with the literal `echo 0/1 > /logs/verifier/reward.txt` (the static validator
  matches the literal); `_lock_reward_dir` replaces it atomically (temp file + os.replace).
- README ranges corrected to the data: masked lockout largest diagonal overestimate 0.08-0.30 per fit and rho
  +0.12..+0.30 (hidden_5 is the weak set: the shipped file misses by 0.010 / 0.016); one level per shift f
  0.33-0.51, rho +0.28..+0.38; frozen-truth sampler 96-103 % of the suppressed alarms, fractions 0.015-0.022 low
  (unattributed beyond the <= 0.002 of outage parents). Removed the unbacked sibling-task clause and the "earlier
  design" sentence; the MMPP comparator is now described as independent in the level model only.
- New negative control `permuted` (correct answers, labels relabelled 0->1->2->0): reward 0, 8 failed.
- Shipped: `solution/evidence/determinism/run_1..5/` (diagnostics.json, ctrf.json, pytest -rA output, reward) and
  `solution/evidence/scripts/` (controls.py, run_controls.py, smoother_core.py, facts.py, outage_facts.py,
  summarize_final.py).
- instruction.md edit 14 (DISCLOSE): added "The outage times are independent of the alarms and of the
  process-disturbance level." (joint law of the outages, REVIEW_CHECKS A3.2; true in the generator).
- REVIEW_CHECKS C4 updated to the protected-zero rule; v1.0 platform copy registered (`--mark-uploaded 393448
  --on 2026-10-20`, zip built 2026-10-20 21:03).
Pass 2 (final verifier, everything re-run; up to four streams): five runs on the oracle artifact reward 1, 27/27,
identical outcomes, diagnostics.json byte-identical (same sha256 6f0440fb... as pass 1), 784-979 s per six sets;
28 controls all as expected (26 of v1.0 with identical failed-check counts + full_imputation 1 + permuted 0);
fault probes exit 2 / 124 / 143 / 137 all with reward.txt = 0 and no reward.json; isolation ALL PASS;
regeneration identical. Pass-1 records kept in dev logs/v11/pass1/.
Incidents (both mine): (1) a stop script matched processes by name and killed the #393534 session's stream B
(25/29 of its controls saved; lingering_process, state_carry, empty_workdir, negative_zero and its later steps
need a re-run by that session); memory `shared-machine-process-kills` updated. (2) ending a parent WSL script
killed its child determinism run 4; runs 4-5 were re-run as separate WSL sessions.
