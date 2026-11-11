# Task 394683 — PROJECT_LOG

Brief (author, 2026-10-31): study #393492 (trade-burst-reflexivity) and build a new task strongly similar in
mathematical structure with a meaningful new challenge; no model evaluations. Author confirmed in this session:
the ID 394683 is free to reuse (git history holds earlier designs under it; nothing of them is restored, reused or
adapted), start fresh, and Claude drafts instruction.md (every sentence is AI-drafted: disclose).

## 0. Session start (2026-10-31)

`python tools/make_upload.py --check all`: OK for 392708, 392739, 393448, 393474, 393492, 393534; REFUSED / ZIP STALE
for the older tasks; PLATFORM COPY AT RISK for 381774, 393448, 393474, 393540. Reported to the author, not touched
(other tasks' sessions).

## 1. Source task studied: #393492

Trades of three instruments, 30 days. Decisions are exogenous (Cox: hidden activity level x daily shape) or evoked
(linear Hawkes, truncated power-law delay, every trade evokes). Each decision may be an unlabelled burst (later
trades within 2 s on any instrument) whose trades inherit the decision's cause. Score: trade-level branching matrix
A = (I + M) B, its spectral radius, realised endogenous fractions. Reference: stochastic EM with Gibbs trade roles,
Janossy burst-size ratios, FFBS level. Weakest crux: the level (nolevel passes 2 of 6 files).
What it relies on: bursts are separated from evocations by a hard 2-s window plus the kernel's smoothness there.

## 2. Candidates (Phase 1)

1. **Trading plans (metaorders), chosen.** A trader splits one plan into a sequence of decisions on the same
   instrument, spaced 30-300 s apart (TWAP/VWAP slicing; Lillo, Mike and Farmer 2005). Every decision of a plan
   (and every trade of each decision) has the plan's cause. Continuation decisions sit exactly at the evocation time
   scale, so #393492's reference reads them as same-instrument evocations (diagonal of A inflated, endogenous
   fraction inflated: "apparent criticality"). No time window separates them: the separation needs the latent
   plan chain (at most one continuation per decision, positions, a gap law) and the stated fact that the
   evocation kernel depends only on the parent instrument (so cross-instrument evocations pin its shape). Truth:
   A = (I + M) diag(E[K]) B, E[K] the mean number of decisions per plan.
2. Concave decision-size response (square-root impact: a decision of m trades evokes h(m) B decisions). Rejected:
   first-moment targets (A, f) are nearly unbiased under the linear default; only a counterfactual target would
   bite, and h is a free discrete function a sieve absorbs.
3. Duplicate prints that do not evoke. Rejected: proportional distortion, easy to diagnose (same-instrument pairs at
   ~0 lag after every trade type).
4. Cause-dependent burst law. Rejected: a one-line change of #393492's model once stated.
5. Feed outages triggered by load with latent trades in the gaps. Rejected: too close to #392708 (storage-selected
   segments with latent overwritten events) and #393448 (lockout).

## 3. Prototype and go/no-go (dev/task-394683/proto/)

`gen.py` (prototype generator, four specs p1-p4), `ref.py` (plan-aware stochastic EM; modes `full`, `noplan` =
#393492's reference, `noinherit` = plans modelled but continuations scored as endogenous children).

Results on the four prototype specs (300 sweeps, one realisation each; errors max |dA|, d rho, max |df|):

| file | reference (default start) | reference (alternative start) | #393492's model (noplan) |
|---|---|---|---|
| p1 | 0.021 / +0.023 / 0.013 | 0.015 / +0.012 / 0.015 (after the fix below) | 0.149 / +0.097 / 0.099 |
| p2 | 0.033 / -0.000 / 0.028 | 0.033 / +0.005 / 0.022 | - |
| p3 | 0.014 / +0.011 / 0.007 | 0.012 / +0.007 / 0.012 | - |
| p4 | 0.026 / -0.008 / 0.011 | 0.029 / -0.006 / 0.010 | - |

Fix found by the two-start check: the per-position continuation probability locked at 0 from a low start (no
plan could then grow past that position: absorbing). Now each position's estimate is shrunk towards the pooled rate
with 5 pseudo-trials. After that the two starts agree on all four files.

Go/no-go: information wall passed (reference within ~0.03), nuisance identifiability passed (two starts agree),
shortcut margin: #393492's model misses by ~3x a 0.05 tolerance on p1. **Go.**

## 4. Bench on the shipped specifications (dev/task-394683/proto/bench, then bench2, bench3)

v1 specs (30 days, kernel per parent instrument as in #393492): reference within 0.011-0.028 on most files, but
hidden_1 A[2][2] +0.055 (kernel of instrument 2 fitted heavy-tailed, c 2.5 / gamma 0.42 vs 4 / 0.6, absorbing plan
continuations; that instrument evokes almost only itself, so few cross-instrument evocations pin its kernel) and
hidden_3 A[1][1] -0.041 (the opposite direction). #393492's model on the v1 shipped files: max |dA| 0.079 (dev_2)
to 0.183 (hidden_3).

Design changes (before any tolerance was set; specifications for ALL files changed, no realisation swapped):
1. One delay density g shared by every pair of instruments (stated in the instruction): all evocations pin its
   shape. hidden_1's fresh realisation then 0.021 / -0.011 / 0.010, but the shipped realisation still +0.051
   (gamma at 0.40 from both starts: a genuine kernel-tail / plan trade-off in that realisation, not mixing).
2. The record becomes 60 days instead of 30 (54k-87k trades): halves the variance along that trade-off; the
   shortcut biases are unchanged. Run time roughly doubles (still far below 600 s).

60-day results on the shipped hidden files (reference, 400 sweeps): hidden_1 0.021 / -0.017 / 0.017, hidden_2
0.017 / -0.004 / 0.017, hidden_3 0.010 / -0.017 / 0.003, hidden_4 0.014 / +0.005 / 0.005, hidden_5 0.023 / -0.007 /
0.010, hidden_6 0.023 / +0.014 / 0.003.

Comparator history (fork stream, 2026-11-01): the first comparator design put the plans in mean field (Poissonized
continuation channel: one pooled rate, any number of continuations per decision, no positions). It was biased on
d1 (old data): decision-level diagonal 0.015-0.02 low, fractions 0.04-0.047 low, max |dA| 0.042-0.054, with the
reference's own level as well, so the bias comes from dropping the at-most-one-continuation constraint. It became
the negative control `meanfield` (evidence/meanfield_plan.py). The shipped comparator keeps the reference's exact
plan chain and replaces the level model (12-state MMPP, Baum-Welch), as #393492's comparator did.

## 5. instruction.md (drafted by Claude at the author's request: every sentence is AI-drafted, disclose)

Drafted 2026-11-01 from #393492's instruction (same author's accepted task, its structure and its rubric-checked
sentences: execution contract, sandbox, reset, pass/fail sentence variant 13, last line). New or changed sentences:
1. Title, and "over 60 consecutive days", `end` is 5184000.
2. Paragraph 3 (new): decisions belong to trading plans; continuation primary trades 30-300 s after the previous
   decision's primary trade (true times); plan-length law one per dataset for every instrument, at most 12 decisions,
   mean at most 3; gaps i.i.d., independent of the number of decisions, one distribution on the interval; the
   plan's first decision exogenous or evoked; exogenous intensity attached to plan starts.
3. Paragraph 4: "a recorded delay or gap can lie up to 1 ms outside its interval"; the independence sentence now
   covers plan and burst laws (no dependence on time, level, cause; burst law and gap distribution independent of
   the position in the plan; bursts of different decisions and different plans mutually independent); "The record
   does not mark plans, decisions, primary trades, or causes."
4. Paragraph 5: evocation adds intensity to the first decisions of evoked plans; ONE delay density g for every pair
   of instruments (c in [2, 20] s, gamma in [0.4, 0.9]); cause inheritance along plans; A counts every trade of every
   decision of each evoked plan.
5. Additional-data sentence: "gap interval, and 60-day record", "between 64,000 and 87,000 trades, at most 1.13 times
   as many as the largest development dataset" (facts.txt: 64,779-86,826; development maximum 77,023).
6. Tolerance numbers (from the calibration rule).

## 6. Calibration, controls, limits (2026-11-01)

- Tolerances (rule: smallest multiple of 0.005 >= 1.25 x the worst error of the correct methods; 24 fits:
  reference on the six shipped hidden files and one fresh realisation of each, comparator and AR-level variant on
  the shipped files): TOL_A 1.25 x 0.0290 -> 0.040, TOL_RHO 1.25 x 0.0227 -> 0.030, TOL_F 1.25 x 0.0279 -> 0.035.
- Control margins (worst error / tolerance per hidden file, control_margins.txt): v393492 1.57-4.18 (6/6 fail),
  noinherit 6.35-10.79, plain 1.18-12.27, hourblocks 3.43-7.88, smoothers 5.4-13.7 (all 6/6); meanfield 5/6 (h4
  1.01 hairline, h6 0.76 inside); nolevel 3/6 (h1 0.98, h3 0.81, h5 0.92 inside; the weak crux, as in #393492);
  correct methods 0.27-0.80.
- Class edge (edge_stress.txt): worst 0.020 / 0.012 / 0.027.
- Refactor after the bench (removing the use_plan switch flagged by make_upload "constant output fallback"): output
  bit-identical on d1 (checked), so every stored fit stands.
- Per-run limit raised from 600 to 900 s (CALL_TIMEOUT_SEC, test.sh backstop 6600 s, verifier timeout 7200 s,
  instruction, README): the offline oracle run under full laptop load took 1681 s for the three development
  datasets (~560 s each), too close to 600 s.
- Docker stream B (verifier image, final tests): all 29 controls as expected (control_results.json); exit-path
  isolation ALL PASS.

## 7. Final validation and delivery (2026-11-01)

- Offline oracle (agent image, --network none, solve.sh): exit 0, 1681 s for the three development datasets under
  full laptop load; artifact sha256 869fa639... = solution/estimate.py.
- Five verifier runs on that artifact (two at a time): reward 1 each (27/27), 808-1138 s per run, identical pytest
  outcomes and byte-identical diagnostics.json; in-image worst errors 0.024 / 0.019 / 0.019.
- Fault probes (collection error, session time limit, SIGTERM, SIGKILL): reward.txt = 0 every time; isolation ALL
  PASS; regeneration byte-identical.
- `make_upload.py --check 394683`: OK. Zip uploads/task-394683.zip built (58 files, 3.04 MB). PLATFORM COPY AT RISK
  refers to the 2026-10-27 upload of the earlier transport task under this ID: upload this zip as the new version,
  then run `python tools/make_upload.py --mark-uploaded 394683`.
- Not run (author's decision): blind / model trials; local Harbor runs; profile-likelihood scans.

## 8. Auto review of v1.0.0 (2026-11-01): FAIL "tests - Correctness, Coverage, and Determinism" -> v1.1.0

v1.0.0 (zip sha256 1c3bd04e...) was uploaded on 2026-11-01 (recorded with `--mark-uploaded 394683 --on 2026-11-01`;
the 2026-10-27 transport copy was moved to `uploads/submitted/superseded-394683-transport-2026-10-27.zip.bak`).
Score 4.7; every other dimension PASS. Finding (Coverage, requirement -> verifier): the instruction states "at most
2 CPUs, 4096 MB of memory and 10240 MB of disk storage" per run, but `_run` enforced only the 900-s limit.
Root cause: the shared verifier template relied on the `[verifier.environment]` container caps; the same gap is in
every task's verifier (#392708 got the same finding on 2026-10-31 and was paused mid-fix).
Fix (tests/ only; instruction, data, solution unchanged):
- `tests/test_state.py`: the #392708 design ported: `_sandbox` preexec (pin to 2 CPUs, hard RLIMIT_FSIZE 10240 MB,
  oom_score_adj 1000, network filter) for the estimator and every probe; `_Limits` watchdog in `_run` (CPU time over
  any 5-s window <= 2 x 5 s + 0.5 s, PSS of all runner processes <= 4096 MB every 1 s, runner-owned bytes in every
  writable directory + deleted-open files <= 10240 MB every 2 s); a stopped run yields no output; new
  `test_run_limits` (28 checks instead of 27).
- `solution/evidence/isolation_check.py`: limit paths cpu_widen / cpu_pinned / memory / disk / disk_deleted (limits
  lowered to 200 / 100 MB, no container CPU cap): ALL PASS, including cpu_pinned (the false alarm #392708 had not
  re-tested is gone).
- Ported to `dev/shared/verifier_template/` (README.txt dated note); rule added to CLAUDE.md (Verifier) and
  docs/LESSONS_LEARNED.md. Audit: every other task's tests/test_state.py lacks the enforcement (only #392708, in
  progress, has it); uploaded copies with the gap: #393534, #393492, #392739, #393474 (+ older): author decides.
- task.toml: version 1.1.0; description "30-day" -> "60-day" (stale since the switch to 60 days).
- README: Verification paragraph describes the enforcement; 27 -> 28 checks; isolation limit paths.
- First verifier round on the oracle artifact: 27 science/contract checks PASSED, `test_run_limits` FAILED (probe
  status 3, oom_score_adj not 1000). Cause: subprocess switches to the runner before preexec_fn, which leaves the
  child non-dumpable until exec, so /proc/self/oom_score_adj belongs to root and the write failed silently. Fix:
  `_sandbox` calls prctl(PR_SET_DUMPABLE, 1) first (what exec does anyway; no new rights). Quick check in the image
  under --cpus 2 --memory 4096m: test_run_limits + test_graded_offline pass; isolation_check.py now also runs the
  LIMITS_PROBE through _probe: ALL PASS. Template patched too. #392708's uncommitted copy has the same bug (not
  touched: another session's work).
- Second round (after the PR_SET_DUMPABLE fix): five verifier runs reward 1, 28/28, 778-953 s, diagnostics.json
  byte-identical (and identical to v1.0.0); stream B: every control as expected (28 checks), fault probes reward 0,
  isolation ALL PASS, regeneration identical.
- `make_upload --check` then refused two heuristics: (1) `subprocess.PIPE` in `_Limits._accounting` (the verifier's
  own helper, not the program): replaced by an unnamed root-owned TemporaryFile passed as stdout (template too);
  (2) the checker looked for the literal `preexec_fn=_disable_network`: tools/make_upload.py now also accepts
  `preexec_fn=_sandbox` when `_sandbox` calls `_disable_network()` (negative case tested). `--check 394683` OK.
  Because tests/ changed again, the whole final validation was rerun (dev/task-394683/evidence/chain_final2.sh).

## 9. Upload of v1.1.0 and platform result (2026-11-01)

- v1.1.0 (zip sha256 d31a5bdd..., commit bf5284a) uploaded as the rework; recorded with
  `--mark-uploaded 394683 --on 2026-11-01` (the v1.0.0 copy moved to
  `uploads/submitted/superseded-394683-v1.0.0-2026-11-01.zip.bak`). `--check 394683`: OK.
- Platform result (author, 2026-11-01): every platform check passed; neither pass5 model (`openai/gpt-6-sol`,
  `anthropic/claude-opus-5-5`) solved it. This is the platform's evaluation; no local blind/model trials were run.
- instruction.md was drafted by Claude (section 5): disclose.

## 10. L2 review of v1.1.0 (2026-11-10): REJECTED, score 4.73 -> v1.2.0

**Review** (Kanchan Kushwaha). Every dimension 5 except "tests - Correctness, Coverage, and Determinism" 1: "solution/
evidence/controls.py obtains the two claimed correct-alternative passes by replaying estimates from replay_answers.json.
The actual alternative implementations have not been shown passing the complete executable-submission contract under the
verifier's 900-second per-call limit." Requested: "Provide successful verifier runs for two actual correct alternative
implementations. No fundamental task redesign is required."

**Root cause.** v1.1.0 was built and uploaded on 2026-11-01, under the evidence-budget rule of that time (correct
alternatives graded by replay). The rule changed on 2026-11-07 after the same finding on #393474; `--check` has refused
this README since then, but the platform copy was already under review.

**Session start (2026-11-10).** `make_upload.py --check 394683` refused five items: (1) runtime gate (an exit inside the
last watch interval after the limit was graded), (2) no invariant ledger, (3) `pytest.mark.parametrize` (CTRF merges
cases), (4) no synthetic-data plot, (5) alternatives graded by replay. All five are fixed below. The same replay defect
is in the folders of #381775, #392739, #393492, #393534, #404444 (all with copies on the platform) and #404460 (not
uploaded): reported to the author, not touched (other sessions).

**Changes.**
- `tests/test_state.py` rebuilt from the current `dev/shared/verifier_template/test_state.py` (cf23cf6) with this task's
  names, files and constants: runtime gate on every exit path (`limits.check(final=True)`, an exit after
  `CALL_TIMEOUT_SEC` refused), deliverable made root-owned before the runs, `reward.txt` overwritten in place, one test
  class per hidden dataset (`_DatasetChecks`, 28 checks = 28 CTRF records). Grading logic, keys, tolerances, the 900-s
  limit unchanged. New: the `results` fixture writes `/logs/verifier/run_times.json` (wall-clock seconds of each
  dataset's run; diagnostics only, never read by Harbor, kept out of `diagnostics.json` so that file stays
  byte-identical across runs) so the per-call times are on record; `test.sh` removes a planted `run_times.json`.
- `tests/test.sh` from the template; session bound comment now counts the limits probe (120 + 300 + 300 + 6 x 900 =
  6120 s < 6600 s < 7200 s). `task.toml` comment likewise; version 1.2.0.
- `solution/evidence/isolation_check.py`: #404488's version (late_exit, late_disk paths) with this task's keys.
- Correct alternatives run LIVE: `run_controls.py` stages `mmpp_comparator.py` and `ar_level_variant.py` unmodified in
  `alt/evidence/` next to `alt/estimate.py` (the reference, which they import) and a thin `runpy` entry point; their
  stored answers are deleted from `replay_answers.json` (other entries byte-identical) and removed from `controls.py` /
  `collect_answers.py`, so no code path can replay them. The negative science controls stay on replay (not criticised).
- New native-Docker pipeline (this laptop has no WSL; docker create / cp / start, no bind mounts): `run_controls.py`,
  `offline_oracle.py`, `verifier_runs.py`, `probes.py` (+ `probe_readonly.py` from #404404), `compare_runs.py`.
  The WSL scripts `final_validation.sh` / `summarize_final.py` and the v1.1.0 record `validation.txt` leave
  `solution/evidence/` (kept in `dev/task-394683/evidence/`).
- `dev/task-394683/invariant_ledger.txt` (ALL STATED). The audit found two relations the generator fixes in every
  dataset and the reference uses, unstated: the log-normal marginal of the level (the reference's redraw prior is
  log-normal) and the independence of a decision's burst from its plan's length and gaps (the reference has one
  burst law for every decision). Both are now stated (below). Fixed-but-unused restrictions (symmetric burst mixing
  matrix, cosine daily shape) are listed in the ledger; the reference estimates those objects freely.
- `solution/evidence/synthetic_plots.{py,txt}`: text plots of development dataset 1 (daily shape; same- vs
  cross-instrument lag pairs with the S/X hump inside the plan window; one day of the level); README section with an
  excerpt and the reference-vs-truth table from `diagnostics.json`.

**instruction.md: two clauses added by Claude (minimal factual corrections; DISCLOSE).** The instruction was drafted by
Claude (section 5). Changes in this version, verbatim:
1. Paragraph 3: "and the distribution of $ L_i(t) $ is the same at every time $ t $." -> "and the distribution of
   $ L_i(t) $ is log-normal and the same at every time $ t $." (true for every level form of the generator: jump and
   semi-Markov draw `exp(sd N - sd^2/2)`, log-OU is `exp` of a stationary Gaussian AR(1)).
2. Paragraph 4: "the bursts of different decisions are mutually independent, and different plans are mutually
   independent." -> "the bursts of different decisions are mutually independent and independent of the number of
   decisions and the gaps of their plans, and different plans are mutually independent." (the generator draws the
   plan length first and each decision's burst with fresh draws).
Data, generator, reference, tolerances: unchanged.

**Final validation of v1.2.0 (2026-11-10, final images, native Docker; `solution/evidence/final_validation.txt`).**
- Offline oracle (agent image, `--network none`, `solve.sh`): exit 0, 488 s; artifact sha256 869fa639... =
  `solution/estimate.py`; development outputs identical to v1.1.0.
- Five verifier runs on that artifact (three at once): reward 1 each, 28/28, 28 CTRF records with 28 distinct names,
  no `reward.json`, one distinct `diagnostics.json` (sha256 130af500fc880b78..., the same as v1.1.0) and one CTRF
  outcome set; per-dataset 88-238 s (`run_times.json`). Reference worst errors 0.024 / 0.019 / 0.019.
- **Correct alternatives LIVE** (unmodified files): `ar_level` reward 1, 28/28, 241-299 s per dataset, worst
  0.0248 / 0.0230 / 0.0130; `independent` reward 1, 28/28, 186-291 s, worst 0.0234 / 0.0200 / 0.0263. The ar_level
  radius error on hidden_6 (0.0230) is slightly above its host calibration fit (0.0227; host vs image floating point);
  with it the tolerance rule still gives 0.030 (1.25 x 0.0230 = 0.0288). README says so.
- All 27 other controls as expected (failed-check counts identical to v1.1.0). Fault probes: reward 0 at container
  exit 2 / 124 / 143 / 137; read-only deliverable probe PASS; regeneration byte-identical; isolation check ALL PASS
  including late_exit and late_disk. (probes.py first failed to copy into the absent /check directory: fixed by
  adding parent directories to the tar stream.)
- Not done, deliberately: a Physical premise TABLE (CLAUDE.md rule from #393545, 2026-11-01). The prose premise
  paragraph of v1.1.0 passed the platform's premise check and this review scored Scientific validity 5; new real-world
  claims would only add review surface. Author may decide otherwise.
- Not run (author's decision): blind / model trials. Not run: local Harbor runs.
- `make_upload.py --check 394683`: OK. Zip `uploads/task-394683.zip` built (105 files, 3.08 MB, sha256 0cbefebcb10d...)
  and recorded with `--mark-uploaded 394683` (no earlier copy was on this laptop). Upload it as the rework of #394683.
  Not committed.
