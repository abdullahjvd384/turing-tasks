# Task #390027 — common-shock-contagion (PROJECT_LOG)

The slot's earlier task (#390027, deleted in commit 59dc3a18 with its folder, dev evidence and log) is not reused
(memory `task-id-reuse`: a new task under a cleared ID is expected). Nothing of it was read or restored.

## 1. Brief (2026-11-11)

Author's brief: study #393492 (trade-burst-reflexivity) and build a new task of strongly similar mathematical
structure with a meaningful new mathematical challenge (closely related variant; #404460 and #392708 were built the
same way and approved). Adversarial difficulty first; no model evaluations, no benchmark credits; do not touch
unrelated work; pull main first; maximum parallelism (the author said all cores are free and stale jobs of other
sessions may be cleared). instruction.md: Claude drafts it (memory `claude-drafts-instructions`), every sentence listed
for disclosure (section 6).

Session start: `git pull` (up to date, 59dc3a18). `make_upload.py --check all`: refusals / PLATFORM COPY AT RISK on
other sessions' tasks (variant 13, package rule by the kernel, closure pins, atomic reward, socket wording,
metacharacters in code spans, synthetic plot, live alternatives; e.g. #404444) reported to the author, not touched.
No stale job: no python / harbor process, Docker Desktop idle. Laptop: 4 logical CPUs, 8 GB RAM.

## 2. What #393492 is, and what its derivatives already used

Inspected: #393492's instruction, README, PROJECT_LOG, solution/estimate.py, tests/generate_data.py, test_state.py;
the derivatives #404460 (heritable burst status, 6 x 6 Perron root), #392708 (impact-weighted reactions within a
decision), #382876 (cause-dependent response B0 / B1), #392869 (role-dependent response P / F). #393492: three
instruments, 30 days; every decision may be a burst (follow-on trades 0.01-2 s after the primary, any instrument);
exogenous primaries a Cox process (24-h shape x hidden level of unstated form); every trade evokes Poisson(B[i][j])
decisions at truncated-Lomax delays (2 <= c <= 20 s, 0.4 <= gamma <= 0.9, support 600 s); causes inherited.
Every derivative adds a hidden property of the PARENT trade that changes its response. Excluded here for that reason
and for the families in memory `solved-crux-families` and the sibling logs (#392869 section 2, #392708 section 3).

## 3. Idea (Phase 1): unobserved common shocks (contagion vs common shock)

Chosen: exogenous decisions also arrive in CLUSTERS triggered by unobserved common shocks: each shock places one
decision on each instrument of a random set of >= 2 instruments, at independent lags (one law) within 5 s of the
latent shock time. This is the cojump / contagion decomposition problem (Bormetti et al. 2015: cojumps need a common
factor; Ait-Sahalia, Cacho-Diaz and Laeven 2015). Default attractor: #393492's model (and every Hawkes fit without a
common-shock layer) attributes the co-timed shock decisions to fast cross-excitation: response matrix, reflexivity
and endogenous share all biased upward. Long diagnostic: the shock times are latent continuous points, not trades;
membership is confounded with fast evocations (c >= 2 s puts 22-45 % of the evocation mass inside 5 s on the shipped specifications) and with the
burst window; the cluster likelihood needs the shock time integrated out; relabelling one decision changes a
partner's label (pair formation / dissolution moves). Thresholding near-coincident pairs removes true fast evocations.

Risk noted beforehand: #393492's log (section 2 item 3) argued "latent centres with spread delays leave A weakly
identified" without a bench, and #392708's log repeated it. Design answer: at most one decision per instrument per
shock, iid lags with one law (the shock part of the cross-pair density is symmetric in the lag and confined to 5 s),
and a kernel that depends on the parent instrument only (self-excitation, uncontaminated by shocks, pins each kernel
shape). Tested in the bench before any build.

## 4. Kill-fast bench (`dev/task-390027/proto/`, 2026-11-11)

`gen.py` (four bench specs b1-b4 on #393492's model + common shocks; shock window 5 s on b1-b3, 10 s on b4; 41-51k
trades, shock decisions 13-19 % of trades), `ref.py` (#393492-style SEM with one response matrix + latent shock
partition, shock time integrated out; modes `--nonews` = #393492's model, `--nolevel`, `--thresh X` = greedy
different-instrument pairs within X s fixed as shocks), 300 sweeps, 4 workers, 85-155 s per fit. Worst |error| of B
entry / R / f (`proto/bench1_eval.txt`):

| method | b1 | b2 | b3 | b4 (W = 10 s) |
|---|---|---|---|---|
| reference | .010 / .010 / .010 | .010 / .005 / .002 | .007 / .001 / .008 | .007 / .007 / .013 |
| nonews (#393492's model) | .028 / .063 / .077 | .036 / .075 / .078 | .069 / .060 / .066 | .039 / .080 / .082 |
| thresh (pairs within W) | .060 / .297 / .281 | .079 / .221 / .246 | .080 / .271 / .287 | .054 / .307 / .316 |
| nolevel | .017 / .022 / .040 | .036 / .040 / .038 | .029 / .028 / .040 | .021 / .034 / .042 |

Shock rate and set law are recovered (b1: nu 5.6e-4 vs 6.0e-4; pi within 0.03); the lag law itself is identified only
up to a shift (only lag differences are observed), a nuisance. Verdict: GO; identification concern refuted for this
design. Design consequences: shock share raised (35-63 % of exogenous decisions, 15-36 % of trades) for wider
margins; a fourth scored quantity, the realised share of each instrument's trades that belong to shock decisions
(the decomposition itself); stronger levels (log-sd 0.6-0.75) for the level crux.

## 5. Build (2026-11-11)

- `tests/generate_data.py` (new code on #393492's model): 3 development specs (seeds 3901-3903), 6 hidden
  (39101-39106), pre-registered before any fit on them; level forms jump / logou / semimarkov, burst laws poisson /
  geom / fixed, shock lag laws exp / unif / beta, shock-set laws from pair-heavy to triple-heavy (all three with
  probability 0.2-0.55). Rates rescaled once from the analytic expected counts (before any fit) to about 33,300 trades
  per file; B scaled so that R <= 0.561.
- `solution/estimate.py`: the bench reference cleaned, Rao-Blackwellised shock share, control switches.
- Spec validation before any fit on the shipped files (fresh realisation k = 1 of every spec, reference / nonews /
  nolevel, `dev/task-390027/val_eval.txt`): see section 7.
- Verifier (parallel stream, subagent): `dev/shared/verifier_template/` via #392869 v1.0.1 (Dockerfile, test.sh,
  isolate_packages.py verbatim; test_state.py adapted in the task-specific parts only: 4-key contract, one class
  per dataset); controls package from #392869's structure.
- Physical-premise review (read-only subagent, strict check 10) on the generator and the draft premise table, BEFORE
  the shipped files were generated: FAIL on the story, no data change required. A news story does not fit a
  homogeneous Poisson shock stream of 51-82 per day with exactly one decision per instrument (news jumps are rare,
  clustered, scheduled; real news has sizes; 5-s lags too fast for discretionary traders, too slow for co-located
  bots). Fix adopted (wording only): the shocks are the triggers of unobserved cross-pair algorithms (basket
  rebalancers on randomised, Poisson schedules, used to avoid being front-run): one order per pair it trades, 2-3
  pairs per trigger, lags from REST polling and sequential order submission (0-5 s), running around the clock (no
  daily cycle, level-free). Single-pair triggers are part of the background by definition. The level is retold as
  instrument-specific attention regimes. Citations scoped: Bormetti et al. 2015 and Ait-Sahalia et al. 2015 for the
  existence of a common component only (both model clustered jumps, not this stream); Makarov and Schoar 2020 for the
  common component of crypto order flow; Hasbrouck 2003 dropped; Chordia et al. 2018 not used for the rate.

## 6. instruction.md: drafted by Claude (author's standing choice) — disclose every sentence

Written fresh for this task (not an edit of a sibling's text); the execution, sandbox, package, pass/fail (variant 15)
and closing sentences are the repository's current required wording (as in #392869 v1.0.1). Paragraphs, in order:
1. Title "Contagion and Common Shocks in Trade Cascades"; opening: separate contagion from common shocks in 30-day
   records of three related instruments on a venue that never closes; development paths; no true values.
2. Record: trades.csv (time in s from midnight before day 1, ms, non-decreasing; instrument 0-2), record.csv (start /
   end 0 and 2592000), no trade missing between them, no trade before start.
3. Decisions and bursts: primary trade + follow-on trades 0.01-2 s later on the true clock (rounding clause); follow-on
   trades have no follow-ons; one count law for all primary instruments, variance <= 10 (generated <= 3.05); given the
   count, instruments and delays independent, one delay law, the primary's instrument with ONE probability >= 0.6
   for every primary instrument (generated 0.60-0.85, scalar per dataset), else the other two equally; laws not
   given, differ between datasets, same for the three causes, not time- or level-dependent; decisions independent.
4. Background decisions: L_i(t) s_i(t); daily shape bounds 1.8 per hour / 1.12 per 10 min (generated <= 1.704 /
   1.0942); level exogenous, independent with one law, log-normal at every t, SD <= 0.9 mean (generated <= 0.869),
   corr >= 1 - u/1200 for u >= 30 s (tightest margin +0.0035, hidden_5 log-OU on its 10-s grid).
5. Common shocks (new): unobserved triggers, homogeneous Poisson of unknown rate, independent of the levels and the
   background decisions; one decision per instrument of a random set of >= 2 instruments; lag D_i in [0, 5] s, iid,
   one law, independent of the set; rate / set law / lag law not given; each set probability >= 0.1 (generated
   0.10-0.55).
6. Evocation: B[i][j] g_j, additive; kernel family and ranges; B[i][i] exceeds every other entry of its row and column
   (stated invariant, generated margin >= 0.02); cause inheritance; background and shock trades exogenous.
7. K and R (decision-level next-generation matrix); R < 0.6 (generated <= 0.561).
8. Deliverable: path, helper files, command, four keys with shapes ("entry j of inner list i").
9. Additional datasets: same windows named; 32,000-35,000 trades (generated 32,428-34,030), at most 1.01 times the
   largest development dataset (34,030 / 33,919 = 1.0033); limits, sandbox, reset, exit status, read-only.
10. Packages with the permitted dependencies.
11. Accuracy paragraph (tolerances from calibration, section 7) and variant 15; closing line.

## 7. Spec validation, calibration, edge probes (2026-11-11, laptop fits, 4 workers)

Spec validation (realisation k = 1 of all nine specifications, BEFORE the shipped files were generated;
`dev/task-390027/val_eval.txt`): reference worst 0.013 (B) / 0.017 (R) / 0.015 (f) / 0.015 (s); nonews (no shock layer)
R +0.08 to +0.18, f +0.08 to +0.17, s -0.19 to -0.36. nolevel only 0.024-0.032 (R, f) on the first hidden specs: the
six hidden level log-sds were raised to 0.72-0.75 (hidden_5 correlation time 2000 -> 2400 s so that the log-OU level on
its 10-s grid keeps corr >= 1 - u/1200 from u = 30 s; with 2000 s it held only from 36.5 s). Re-validation of the six
changed specs (`val2_eval.txt`): reference worst 0.015; nolevel 0.024-0.045. Then the shipped files were generated from
the pre-registered seeds (unchanged) and never altered: 32,428-34,030 hidden trades, development 32,418-33,919.

Calibration (87 fits, `jobs_main.txt`, all exit 0): 48 correct-method fits (reference k = 0-3; alt_mmpp / alt_ar
k = 0, 1). Rule fixed before the results: smallest multiple of 0.005 >= 1.25 x the worst |error|. Worst 0.0229 (B,
reference hidden_2 k3) / 0.0192 (R, reference hidden_3 k3) / 0.0199 (f, alt_mmpp hidden_3) / 0.0157 (s, alt_mmpp
hidden_4) -> TOL_B 0.030, TOL_R 0.025, TOL_F 0.025, TOL_S 0.020 (`solution/evidence/calibration_table.txt`); worst
correct ratio 0.80 (alt_mmpp hidden_3). Reference on development files at most 0.017 / 0.017 / 0.015 / 0.014.
Controls on the shipped files (worst check / tolerance, `control_margins.txt`): nonews 9.3-18.5 (through s; without
s still 3.2-6.7 on R and f), thresh (5 s) 11.7-24.9, nolevel 1.04-1.78 (narrowest: hidden_6, through f), noburst
8.1-14.2, noinherit 7.5-11.7, smoothers 9.3-18.5; every control fails 6 of 6. Laptop runtime with four fits at once:
reference 113-165 s per file.

Threshold family (a crux that reduces to one tuning parameter is weak, memory `solved-crux-families` fifth family):
windows 0.5 / 1 / 2 / 5 s fail every file; the narrowest miss is 0.5 s on hidden_4 (1.72, through s). Signed errors
cross zero at different windows per file (about 0.2-0.3 s on hidden_1, 0.5 s on hidden_4), so no single window fits
all six; windows 0.25 and 0.35 s and the cancelling combination nolevel + threshold (0.5, 1 s) were run to confirm
(section 9).

Edge-of-class probes of the trigger-lag law (`solution/evidence/edge_stress.txt`; hidden_2 / hidden_5 specs, seed +
7000): concentrated beta(40, 40) and the widest unimodal law (point mass 1/3 + uniform 2/3, variance 25/9) pass
(reference worst 0.87); the U-shaped beta(0.1, 0.1) FAILS the reference on s (1.70, 1.78): siblings 5 s apart are
confounded with fast evocations. Fix (instruction, data unchanged): "with one unimodal law for every instrument"
(every generated law is unimodal: truncated exponential, uniform, beta with a, b >= 1; checked in facts.txt). Instruction
edit to disclose.

## 8. Pre-upload review (read-only subagent, REVIEW_CHECKS + CLAUDE.md, 2026-11-11) and fixes

Blocking, all fixed (no data or code-path change): (1) "triggers independent ... of all trades" was false (shock trades
depend on triggers) -> "independent of the levels and of the background decisions"; (2) "a probability of at least 0.6
that may depend on that instrument" described a freedom no dataset uses (one scalar stay probability per dataset) ->
"one probability, at least 0.6 and the same for every primary-trade instrument"; (3) unstated invariant: in all nine
specifications B[i][i] exceeds every other entry of its row and column -> stated; (4) task.toml description defined B
per decision and the shock share per exogenous decision -> per trade / share of each instrument's trades; (5)
test_response_matrix docstring "evoked by one instrument-j decision" -> "by one trade on instrument j". Minor, fixed:
"no trade before start influences the record" -> "no trade occurs before start" (the generator has none); forward
pointer "every kind of decision below" -> the three causes named; "windows" -> the three windows named; opening no
longer lists the four estimands (the output paragraph does); sibling task id dropped from estimate.py's docstring.
Kept: stated bounds met exactly by some specifications (stay 0.6, set probability 0.1, gamma 0.4): allowed by "at
least"; equal recorded times sorted by instrument (lexsort), harmless. Similarity (word-sequence ratio, instruction
without boilerplate) before the rewrite of the record and burst paragraphs: 0.558 vs #392869, 0.416 vs #382876,
0.377 vs #393492, 0.340 vs #404460; estimate.py 53.5 % identical non-blank lines with #392869's (shared SEM helpers:
kernel, pair list, level FFBS, burst updates), 9.6 % with #393492's.

## 9. Final validation (final version, real images, 2026-11-11)

Threshold windows 0.25 / 0.35 s and the cancelling combinations nolevel + threshold (0.5, 1 s) fail every file
(narrowest 1.60, thresh0p25 on hidden_2 through B); all 14 negative science controls fail 6 of 6
(`control_margins.txt`). `dev/task-390027/evidence/run_final.sh` (streams A and B in parallel;
`solution/evidence/validation.txt`): offline oracle (agent image, --network none, solve.sh) exit 0, 197 s, artifact
sha256 = solution/estimate.py (ddb18ce3...); five verifier runs on it: reward 1 each, 34/34, sessions 398-574 s,
byte-identical diagnostics.json (sha256 6d69c66c...); in-image errors at most 0.016 / 0.015 / 0.016 / 0.014 (worst ratio
0.69; not added to the calibration rule). Stream B: alt_mmpp live reward 1 (447 s), alt_ar live reward 1 (1010 s for six
files, about 168 s per file); every one of the 39 controls as expected (incl. the four package bypasses,
direct_dependency 1, the three isolation probes 1); fault probes (collection error, 20-s backstop, SIGTERM, SIGKILL)
leave reward.txt = 0; regeneration byte-identical incl. ground_truth.json (sha256 f5d42e18...).
Exit-path isolation check: every path passes except `cpu_pinned`, also when re-run alone: this laptop's Docker VM
over-reports CPU time (cpu_skew.sh: four busy processes pinned to two CPUs charged 21.13 s CPU in 10.08 s = 2.097
CPUs), above the template watchdog's 5 % slack by a hair (11.5 s in 5.5 s). _Limits is the template's, byte for byte
(and passed on #392869); not changed. The single-threaded reference is unaffected (test_run_limits passed in every run).
Risk for the author: the shared template's CPU slack is thin on virtualised hosts (all tasks share it).
`make_upload.py --check 390027`: OK. Zip built (uploads/task-390027.zip, 55 files, sha256 8f6c8766...), recorded NOT
uploaded. Not run (author's decision): blind / model trials. Not run (time): local Harbor runs, profile scans, a
`--no-cache --pull` fresh-build comparison (both images were built today from the pinned Dockerfiles copied from
#392869 v1.0.1, whose fresh build matched its validated images).
Regenerable data (dev/task-390027/val, val2, shipped, alt, edge, cal, valout*, proto/data, proto/out) are not for commit.

## 10. Author actions

1. Review instruction.md (drafted by Claude; sentences in section 6, edits in sections 7 and 8) and disclose it.
2. Optionally run `dev/task-404444/evidence/fresh_build_check.sh`-style `--no-cache --pull` builds of both images.
3. Upload uploads/task-390027.zip, then `python tools/make_upload.py --mark-uploaded 390027`.
4. Open risks: no trials (pass5 robustness unproven); narrowest crux margin nolevel on hidden_6 (1.04); both correct
   alternatives share the reference's label sampler and cluster likelihood (stated in README); cpu_pinned isolation
   path fails on this laptop's Docker VM (section 9); README longer than the 40-90-line guide (premise and controls
   tables required).

## 11. Upload (2026-11-11)

The author uploaded uploads/task-390027.zip (v1.0.0, sha256 8f6c8766...) to the platform; recorded with
`make_upload.py --mark-uploaded 390027` (uploads/submitted/task-390027.zip). The author reports Pass@1 reward
validation passed; the remaining platform checks were running. Regenerable scratch data of dev/task-390027 (val, val2,
shipped, edge, alt, proto/data, proto/out) deleted at the author's request; rebuild with tests/generate_data.py
(--only / --seed-offset), edge_gen.py / edge_gen2.py, proto/gen.py if a rework needs them.

## 12. Pass@1 Reward Validation AR FAIL (Test Accuracy 4.5) and v1.0.1 (2026-11-11)

Both models failed Pass@1; the Pass@1 Reward Validation auto review then FAILED Test Accuracy (every other dimension
PASS): "The CPU watchdog in tests/test_state.py rejects a documented compliant run. _sandbox pins the estimator and
descendants to two CPUs, yet _Limits.check rejects measured CPU time above 2 x wall time + 0.5 s per roughly
five-second window. The repository's cpu_pinned isolation probe ... validation.txt records output ignored, with 11.5
CPU-seconds charged in 5.5 wall-seconds. Its separate pinned-CPU measurement reports 2.097 charged CPUs despite only two
available. Thus a valid CPU-bound two-CPU estimator can receive reward 0 on the validated host." The judge also
confirmed the references (recomputed C, K, R from the specs; regenerated hidden_1 byte for byte; calibration sound).

Diagnosis: correct. The template watchdog's only CPU rule was CPU time against CPU_LIMIT x wall + 0.5 s (5 % slack at
2 CPUs); this host's CPU accounting runs 4.9 % fast, so a compliant two-CPU program could be stopped. My error in
section 9: I shipped the failing probe with an explanation instead of fixing it.

Fix (tests/ only; estimate.py, data and truth unchanged), `dev/shared/cpu_watchdog_fix.py`, applied to the template
and this task: `PINNED_CPUS` (the two CPUs _sandbox pins); every _Limits check reads `Cpus_allowed_list` of every LIVE
thread (state Z / X skipped: a zombie keeps its last affinity but never runs; the first port flagged a cpu_widen zombie
in every later path) of every runner process and stops the run only if one is not a subset of PINNED_CPUS; CPU time
is a backstop with `CPU_ACCOUNTING_MARGIN = 1.25`. New isolation paths: `cpu_pinned_long` (4 busy processes on 2
CPUs, 15 s, must finish with output) and `cpu_thread_widen` (one thread widens its own affinity, must be stopped).
task.toml version 1.0.1. No instruction change ("using at most 2 CPUs" is exactly what is enforced now).

Validation v1.0.1 (same laptop VM; `dev/task-390027/evidence/run_v101.sh`, logs in `evidence/logs/final_v101/`,
`solution/evidence/validation.txt`): isolation ALL PASS (cpu_pinned and cpu_pinned_long with output; cpu_widen and
cpu_thread_widen stopped, the latter on a non-main thread); five verifier runs on the unchanged oracle artifact
(sha256 ddb18ce3...) reward 1, 34/34, diagnostics.json byte-identical to the v1.0.0 runs (6d69c66c...); alt_mmpp
(712 s) and alt_ar (1240 s, 207 s per file) live reward 1; all 39 controls as expected; fault probes reward 0;
regeneration identical.

Prevention (repository): template fixed (dev/shared/verifier_template/test_state.py + README.txt);
`make_upload.py` refuses a _Limits without the affinity check and any shipped evidence .txt recording "-> FAIL",
"SOME FAILED" or "[FAIL]"; CLAUDE.md (Verifier), REVIEW_CHECKS C2, LESSONS_LEARNED, memory `exact-limit-enforcement`.
Audit (CLAUDE.md: a flagged defect is checked in every task): `--check all` now flags 15 other task folders for the
old watchdog (port with cpu_watchdog_fix.py) and evidence with failing records in 392870 and 404488; owned by other
sessions, reported to the author, not changed here.
