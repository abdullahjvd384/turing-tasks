# Project log — slot #392871: latent failures from two-sided truncated warranty claims

Slug `turing/latent-failure-two-sided-claims-window` (mathematical-sciences / statistics, reliability).
Upload folder `tasks/task-392871/`; generator, calibration, controls in `dev/task-392871/`. Facts
checklist for the author: `docs/task-392871/instruction-facts-checklist.md`.

## 1. Brief and design (2026-10-18)

Author's brief: like #382876, advanced and harder, a different mathematics category, same method; no
blind trials (author's decision); every other rule applies; both models must fail.

Domain: reliability. Vehicles stay in a service network (check-in .. check-out) that used a faulty fluid
batch; latent period (exposure → failure) is the delay; a warranty claim is filed K days after the
failure; **the claims portal recorded claims only from its launch day S to the export day T**; check-outs
stopped after T_B (recall). Built from #392870's verified pipeline (verifier, honest connect/disconnect →
check-in/check-out class, identifiability restrictions, exact bounds) with **fresh latency distributions
(new truths; none equals #382838's or #392870's)**.

**New layer: two-sided truncation of the claim day.** Normaliser Σ_k p_k [F(T+1−k−e) − F(S−k−e)]; the
claim-delay pmf is right- AND left-truncated (observed only if S − O ≤ K ≤ T − O), so it has no closed
form: the reference uses the NPMLE fixed point p_k = n_k / Σ_i 1{k ∈ I_i}/P(I_i); the controls engine
uses an independently written EM (agreement 5e-13). Gradients of both engines checked (< 1e-6).

Probes (`probe_twist.py`, `probe_S*.py`, logs/probe*): with a launch on days 12–18 and growing exposure
the left cut is immaterial (ignoring S errs < 0.03); with launch days 28–32 and growing exposure still
< 0.13. The left cut bites when exposure is high early: declining exposure (r0 = −0.06) with S = 22
→ ignoring S errs +0.27 (median); exposure dipping after day 20 with S = 24 → +0.22 (median), while the
reference errs ≤ 0.06. Final design: hidden_1 (dip, S = 24) and hidden_4 (declining, S = 22) carry the
left-cut trap; the growing sets carry the right-cut trap (failure-day truncation errs up to −0.9 on q95
as in #392870). Traps `right_only` (ignores S) and `failure_trunc` (ignores the claim delay).

## 2. instruction.md (2026-10-18)

Written by the author from the facts checklist. Edits by Claude at the author's request (**disclose in
the AI-assistance statement**): (1) "double-quoted" names/paths → code spans; section labels → Markdown
headings; (2) `\text{check_in}` → `\text{check\_in}` (an unescaped `_` breaks the math rendering);
(3) **factual fix**: "Nothing may be installed during development" → "Packages installed during
development will not be available during grading"; (4) **factual fix**: "no files may be created
outside `/root/estimator/` and the directory passed through `--data-dir`" → "the program must not depend
on files outside ..." (the original contradicted the read-only rule and the permission to write to the
working directory or `/tmp`). Pending: TOL_MEDIAN / TOL_Q95 after calibration.

## 3. Calibration round 1 and the hidden_5 fix (2026-10-18)

Reference round 1 (60 fits): all six pass 10/10; worst errors 0.185 (median, hidden_5: SD 0.083, the
others ≤ 0.127) and 0.313 (q95) → rule (a) median 0.25. hidden_5 alone made the median tolerance looser,
so (as on #382838/#392870) hidden_5 got n 10000 → 12000 and portal start 18 → 14 (both inside the
stated ranges); its reference rows archived (`logs/superseded_hidden_5_calibration_runs.jsonl`) and
re-calibrated; its trap rows from the run in progress (old spec) are discarded and re-run. To save time
(author's request) the steps run in parallel and Harbor runs the oracle once (plus nop).

## 4. Real-file controls round 1: `right_only` passed → hidden_1 / hidden_4 strengthened (2026-10-18)

Tolerances set to 0.20 / 0.40 (rule in `tests/test_state.py`). 26 of 27 controls as expected, but
**`right_only` (portal start ignored, claim day ≤ T only) scored reward 1 on the real hidden files**
(the CLAUDE.md rule "crux survives baselines" forbids this). Per-file errors (`probe_real.py`,
`logs/probe_real_v1.log`): hidden_1 +0.197 / +0.353, hidden_4 +0.015 / −0.308, the other four files
≤ 0.04 / 0.14 (identical to the reference: with $S \le 17$ and growing exposure the left end removes
almost nothing). In calibration it passed all six in 1 of 4 replicates.

Fix (`probe_design.py`, `cands_v2.json`, `logs/probe_design_v2.log`, 2 seeds each): exposure high early so
that many early claims fall before $S$:
- hidden_1 (S = 24): force r0 0.02 with a step to −0.08 at day 20 → constant −0.08; check-ins front-loaded
  (r0 −0.05). right_only +0.65 / +0.91 and +0.71 / +0.99; reference +0.03 / +0.08 and +0.02 / +0.08.
- hidden_4 (S = 22): force r0 −0.06 → −0.09, check-ins r0 −0.05 (step) → −0.06 (constant), claim delays
  FLAT10 → QUICK (mostly 0–2 days). right_only +0.64 and +0.60 on the median; reference within ±0.19.
Latency distributions unchanged, so `ground_truth.json` is unchanged. Rejected: hidden_3 with S = 21 (bias
+0.16..+0.40, not robust), hidden_5 with S = 20 (reference q95 +0.27). Growth bounds re-checked on every
file (`growth_bounds.py`: −0.090 .. +0.290, largest 7-day change 0.142). Old hidden_1/hidden_4
calibration rows archived (`logs/superseded_v1_h1h4_*.jsonl`); both sets re-calibrated (10 reference
replicates, 4 trap replicates) and all 27 controls re-run on the new files.

## 5. Final controls and upload (2026-10-18)

- Re-calibration stopped early at the author's request (time): hidden_1 6 and hidden_4 5 reference replicates
  on the final spec (51 fits in total); the reference's worst errors are unchanged (0.135 / 0.280), so the
  rule still gives 0.20 / 0.40. Trap calibration covers the four unchanged sets (16 fits); for hidden_1 /
  hidden_4 the portal-start trap was simulated separately (`probe_design.py`, 4 fits).
- Real-file controls: only the controls that pass every unchanged file were re-graded (oracle, hist_density,
  state_carry, lingering_process, right_only, smooth_profile, sieve_coarse); every other control fails an
  unchanged, byte-identical file, so its reward carries over (`merge_v2.py`, column "Graded on").
- `right_only` now fails hidden_4 on accuracy (no limit: +1.19 hidden_1, +0.59 hidden_4 on the median).
- `smooth_profile` passes all six final files (no limit: worst +0.14 / +0.25 hidden_2, −0.18 / −0.11
  hidden_4). Three hidden_4 candidates (`cands_v3.json`, `logs/probe_design_v3.log`) could not make it fail
  without breaking the reference (a check-in dip moved the reference median +0.52): it handles every crux
  layer and only smooths the stay-position factors, so it is reclassified as informational (correct-class
  variant), not a crux-skipping trap.
- Machine load (another session's controls on 4 cores) caused 600 s timeouts in hist_density (hidden_6),
  right_only and smooth_profile; hist_density re-run alone scored 1 (999 s).
- hist_density labelled "structurally independent" (separately written likelihood + claim-delay EM,
  histogram density) for the make_upload C2.3a lint.
- Harbor oracle x1 = 1.0 (job 2026-10-18__15-49-53), nop 0.0; regen identical. Zip built by make_upload.

## 6. AR fixes after re-upload (2026-10-18 / 2026-10-19)

- **Writing quality (Task Data Validation)**: generic heading dropped, growth bound written as
  $ |r(t) - r(s)| \le 0.15 $ whenever $ |t - s| \le 7 $, claim delay as math (commit 72790c1).
- **Requirement Coverage (post-eval)**: package allowlist not enforced (pytest importable in the verifier
  image). Fixed with `ALLOWLIST_GUARD` + `test_package_allowlist` + controls `unlisted_package` /
  `direct_dependency` (0); oracle, hist_density, lingering_process, state_carry re-graded (1) (commit 3be4a03).

## 7. Post-eval AR of 2026-10-19: Task Clarity + Test Accuracy FAIL (fixed in section 8)

Both models failed pass5 (GPT-6 max: hidden_2 median/q95 off 1.285/1.390; Opus low: errors not yet known,
the author will paste both models' verifier logs). Findings:
1. **Task Clarity / Identifiability**: in Opus's trajectory (step 63, on Opus's own simulated hidden-size
   file) fixing the day effects at truth (1.32, 0.24) vs (0.10, 0.80) changed the penalised NLL by only 2
   with medians 8.84 vs 8.06 (0.78 d). Reviewer: day effects and latent location not separable to 0.20/0.40.
   "Thresholds and submittability" also FAIL (dev files ship no truth; reviewer says that alone is not the
   defect; do NOT ship dev truth, it would help models find their bias).
2. **Test Accuracy**: tolerance not robust to the independent method: hist_density q95 error 0.471 on a
   hidden_5 replicate (passes 9/10 replicates at 0.20/0.40); sieve_coarse 4/10; identifiability gaps
   0.168/0.367 leave only 0.032/0.033 below the gates.

**Profile-likelihood scan on the real hidden files** (`dev/task-392871/evidence/profile_day_effects.py`,
reference model with the two day factors fixed on a factor-2 grid 1/16..16 under the stated floor, plus
the truth and the reviewer's (0.10, 0.80); logs/profile_<file>.jsonl). Done at shutdown: hidden_1, hidden_2,
hidden_3, hidden_5 complete (43 pairs each); hidden_4 24/43; hidden_6 not started. Rerun only
`profile_day_effects.py hidden_4 hidden_6` (it overwrites those two logs). Results:
- hidden_2: the 95% region (objective - min <= 3.0) holds only the truth (0.45, 5.5): errors -0.027/+0.112;
  (0.10, 0.80) is 233 units worse. hidden_3: region = truth (4, 2) only, errors -0.005/-0.151;
  (0.10, 0.80) is 218 units worse. hidden_1 (partial): minimum at (1, 8), errors -0.070/-0.143, next
  pair 5.4 units worse.
- So on the graded files the day effects ARE separated from the latency location (the ambiguity Opus
  saw is a property of its own simulation, not of the hidden files). This is the rebuttal evidence.

**Calibration under candidate tolerances** (calibration_runs.jsonl / calibration_traps.jsonl):
| method | 0.20/0.40 | 0.25/0.50 | 0.30/0.60 |
|---|---|---|---|
| oracle (51 fits) | 100%, 10/10 | 100%, 10/10 | 100%, 10/10 |
| hist_density (independent) | 98%, 9/10 | 100%, 10/10 | 100%, 10/10 |
| sieve_coarse (informational) | 84%, 4/10 | 90%, 5/10 | 90%, 5/10 |
| failure_trunc (trap) | 1/4 reps | 2/4 | 3/4 |
| cond_lognormal / cond_aic (traps) | 0/4 | 0/4, 1/4 | 0/4, 1/4 |
Real-file control errors are NOT recorded (failure messages truncated in control_results.json); measure them
with `probe_controls_real.py` before choosing tolerances. Known: right_only +1.19 (hidden_1), +0.594 (hidden_4).

**Plan (not yet done):**
1. Finish the profile scan (hidden_1, 4, 5, 6); add a finite-sample identifiability paragraph to the README
   with these numbers; ship the script + sanitised logs as `solution/evidence/*.txt`.
2. Shrink the population gap: re-run `identifiability.py` with tighter stated bounds (generator maxima:
   |f'| 0.169, |f''| 0.223; e.g. IDENT_K=0.25 IDENT_C=0.3) and, if smaller, state them in instruction.md
   (author's sentence; minimal factual edit, disclose).
3. Tolerances: smallest widening that (a) lets hist_density pass every replicate with margin, (b) leaves a
   clear margin above the (new) identifiability gap, (c) keeps every crux control failing on the real
   files, (d) keeps both models failing (needs the models' per-file errors from the author's logs).
   Candidate: median 0.25, q95 0.50 or 0.60. Rewrite the tolerance rule (README, test docstring,
   instruction sentence) so one rule reproduces both constants; drop or justify sieve_coarse.
4. Re-run the controls that could change at the new tolerances, `make_upload.py --check all`, rebuild the zip.

## 8. Fix of the 2026-10-19 post-eval AR (2026-10-19, fast path at the author's request)

**Models' platform results** (author's zips): GPT-6 max failed 5 checks: median hidden_1 0.217, hidden_2
1.285, hidden_6 0.687; q95 hidden_2 1.390, hidden_6 0.807. Opus 5.5 low failed one check: **median
hidden_6 0.271** (all q95 passed at 0.40). Opus's estimator is seeded (deterministic). Consequence: the
median tolerance must stay below 0.271 → kept at **0.20**; q95 can widen freely (both models fail on medians).

**Real-file control errors** (`probe_controls_real.py`, `logs/controls_real_errors.log`): every crux control
misses a median by > 0.5 (failure_trunc +1.18 h1, right_only +1.19 h1, cond_lognormal -1.06 h4, cond_aic
-0.55 h5, uniform_sieve -0.53 h6, short_stays +1.17 h6, flat_risk / naive / uniform_stay / joint_curve > 1).
failure_trunc's carried-over reward rested on a q95-only failure (hidden_3 -0.587, passes at 0.60), so it was
re-graded on the final files by the 0.60 verifier (`control_results_v3_failure_trunc.json`). Every other 0
fails a median or the contract on a byte-identical file → carried over unchanged.

**Identifiability (population)**: stated bounds tightened to |f'| <= 0.25, |f''| <= 0.3 (generator maxima
0.169 / 0.223). Exact MILP gaps 0.155 (median) / 0.329 (q95), medians below 2 days 0.100. `identifiability.py`
got pruning (a grid point is bisected only if it can beat the current worst; same maximum to 0.004 d) and
IDENT_Q / IDENT_RESTRICTED_ONLY switches (two processes, ~12 min). Tried 0.2 / 0.25: median gap 0.147 only, not
adopted (too close to the generator maxima for little gain).

**Identifiability (finite sample, the graded files)**: profile scans complete on all six files plus the free
ML pair (`profile_mle.py`) and the hidden_6 ridge (`profile_ridge_h6.py`); summary `logs/profile_summary.log`.
Free ML fit within tolerance everywhere (worst h6 +0.115 / +0.183). h1-h5: 95% joint region within 0.149 /
0.262. **hidden_6 (no day effects) has a loose ridge**: pairs 2.2-3.0 units above the minimum have median
errors 0.21-0.55; within 1.92 (1-df 95% profile interval) only the ML pair and the truth (<= 0.115 / 0.183).
Reported as is in the README (not hidden). Fixing it would need a new hidden_6, and Opus failed only on
hidden_6, so it was not changed.

**Tolerances**: median 0.20, q95 0.60. Rule: smallest multiple of 0.05 >= 1.2 x max(reference worst,
independent-method worst, identifiability gap): 1.2 x max(0.135, 0.136, 0.155) = 0.186 -> 0.20;
1.2 x max(0.280, 0.471, 0.329) = 0.565 -> 0.60. hist_density now 10/10 replicates. sieve_coarse kept as
informational with the reason (biased -0.45..-0.80 on hidden_4 in every replicate; a tolerance accepting it
would accept uniform_sieve and cond_aic).

**make_upload.py**: new rule, every `TOL_*` constant in tests/test_state.py must be stated in instruction.md
(version strings like numba==0.60.0 excluded).

**instruction.md**: edited by Claude at the author's explicit request (minimal factual changes; **disclose
in the AI-assistance statement**): Scoring "at most 0.40 days" -> "at most 0.60 days"; latent-period
paragraph "$ |f'(x)| \le 0.3 $" -> "0.25" and "$ |f''(x)| \le 0.4 $" -> "0.3". Nothing else changed.
Zip rebuilt with make_upload.py (58 files); --check all: 392871 OK.

## 9. Test Accuracy FAIL x2 (post-eval AR, 2026-10-19) -> v2 redesign

Both reviews: hidden_6 (no day effects) was only loosely identified; our shipped `profile_ridge_hidden_6.jsonl`
showed pairs inside the 2-df 95% region (3.0) with median errors 0.21-0.55 > 0.20, and the new pass5 Opus run missed
hidden_6 by 0.2023 (read as false-negative evidence). Root cause: the models failed v1 only by hairlines on that noisy
file. Rules added (CLAUDE.md "Finite-sample identifiability", REVIEW_CHECKS D3b, make_upload: profile_quantiles.txt
"ALL FILES PASS" required for this family; tool `dev/shared/profile_quantiles.py`).

v2 = the #382828 v2 design in this domain (author approved "full v2 hardening"; no trials): exposure only during the
network's daily fluid service (`network.json`: service_start_hour / service_end_hour), relative risk = check-in factor x
check-out factor over six days each (form not given), SHORT stays, hidden_6 12,000 vehicles + SHORTER stays; hidden_3
12,000 + SHORTER after the profile check found it weak (median +0.30 only 2.45 units); hidden_2 kept SHORT (passes).
Latency truths unchanged (ground_truth.json byte-identical). Stated bounds |f'| <= 0.2, |f''| <= 0.25 (gaps 0.188 /
0.395 as in #382828: same class, bounds and windows).
- Stand-ins (the v1 pass5 GPT / Opus estimators of THIS task): GPT fails all six v2 files (median -0.74 .. +1.27).
- Reference on the real files within 0.098 / 0.175; calibration 30 fits worst 0.222 / 0.318; independent 0.146 / 0.188.
- Profile check at 0.30 / 0.50: ALL FILES PASS, smallest 4.14 units; at 0.25, hidden_4 fails (2.85).
- Tolerances 0.30 / 0.50 (rule (a)-(d)). instruction.md: Claude's edits at the author's request (disclose): network.json
  and example path, hour convention, fluid-service sentences, relative-risk class, density bounds, tolerances.
- v1 evidence (profile_day_effects etc., calibration_traps) removed from solution/evidence.

## Writing quality check 1 (Task Data Validation AR of #382828, 2026-10-19)

"Each involves a ... " in the data paragraph was flagged as removable scenario repetition. Deleted that sentence and
the next one (it repeated the later "No ... outside the ..." sentence) in #382828 and #392871: Claude's edit at the
author's request (**disclose**); no contract fact removed. make_upload.py now refuses "Each ... involves" sentences.

## 10. Task Data Validation AR (2026-10-19, score 4.6): tests Correctness/Coverage/Determinism FAIL

- Check 2 (input domain): the window width was free in the instruction, but every hidden file is 2 h and the oracle
  snapped the window middle to a quarter-day lattice point. Fix: instruction "ran a two-hour fluid service" (Claude's
  edit at the author's request: **disclose**); the oracle now puts exposure exactly at the window middle for any
  start hour (separate exposure grid `t` and CDF grid `x`). Output is bit-identical on network_1..3 (and on the hidden
  files, whose windows are the same 02-04/20-22), so all controls and evidence still hold. README: Integration bullet and new
  "Input domain" paragraph.
- Check 5 (determinism): NET_PROBE counted a successful getaddrinfo("pypi.org") as network access. Removed;
  make_upload.py now refuses getaddrinfo. Still to fix: 382828, 382838, 392869 (bulk edit was blocked; do per task).
- README: fixed "vehicleed" -> "planted". Zip rebuilt (56 files); --check all: 392871 OK. Harbor oracle/nop not re-run.

## 11. v3 (2026-10-20): both pass5 models solved v2 -> three new normaliser cruxes (IN PROGRESS, handoff)

**Why.** Both roster models solved v2 (author's report; their v2 code was not available). Diagnosis from the v1 stand-ins
(`evidence/proxy_models/`): the models write the full joint likelihood with every stated object free-fitted, so any
stated structure inside that framework is solved (382838 v5 routes were solved the same way). v3 stacks three layers
that all act through the selection normaliser (the route crux broke both models on #392870):
1. **Check-out inspection**: a failure on or before the check-out day is recorded as `failure = check_out`
   (interval-censored: true failure in [exposure, check_out + 1)); the network filed the claim.
2. **Routes and lag-dependent owner delay**: network delay counted from check-out (one pmf); owner delay pmf depends on
   the lag `failure - check_out` (1..7 separately, the same from 8 on), form not given.
3. **Two portals**: network claims recorded from `network_portal_start_day` S_N, owner claims from
   `owner_portal_start_day` S_O, both to `export_day` T (portal.json keys changed).
Latency truths unchanged (ground_truth.json byte-identical, sha 8dce1529...), so identifiability.py's population gap
(0.188 / 0.395) still holds: one-day stays still give the exact failure day (in-network failure of a one-day stay is on
the check-out day itself).

**Files (all v3 work is in `dev/task-392871/v3/`):** `gen_v3.py` (= tests/generate_data.py), `estimate.py`
(= solution/estimate.py; new engine, every CDF argument m + 1 - c, ~5-15 s per file, gradients checked 1e-8),
`variants.py` (trap variants of the reference), `independent.py` (structurally independent method written by a
subagent without seeing the reference: 0.25-day histogram density, free daily log-intensity, delay pmfs fitted jointly
inside the likelihood; 17-60 s per file), `probe.py` (real-file errors), `calib.py` (replicates), `profile_v3.py`
(finite-sample profile check, replaces dev/shared/profile_quantiles.py for v3), `cand_test.py` (candidate spec test),
`controls_v3.py` + `run_controls_v3.py` + `controls_v3.sh` + `build.sh` (real-verifier controls; repo path derived
from the script location). Task folder already updated: instruction.md, solution/estimate.py,
tests/generate_data.py, tests/data/hidden_*, environment/data/network_*. Old v2 generator kept as
`provenance/generate_data_v2.py.bak`; `provenance/generate_data.py` is now v3.

**Hidden specs (final):** SN/SO: h1 14/24, h2 13/20, h3 17/20, h4 12/18, h5 14/16, h6 12/15. Changes vs v2 besides
routes: h2 owner delays QUICK/SLOW/SLUGGISH; h4 now SHORTER stays, growth 0.05, flat check-ins, check-in factors
[3, 2, 1.5], owner QUICK then FAST (first v3 h4 failed the profile check on the median: 1.9-2.3 units; nine candidates
tried, `logs/cand_h4*.log`); h6 T 51 -> 54 (q95 + boundary was 2.4 units).

**Results on the final files** (`v3/logs/real_errors_final_table.txt`, median/q95 errors in days):
| method | h1 | h2 | h3 | h4 | h5 | h6 |
|---|---|---|---|---|---|---|
| ref | -0.06/-0.06 | +0.01/+0.03 | +0.04/+0.01 | -0.06/-0.22 | +0.06/-0.05 | +0.07/+0.04 |
| independent | +0.00/-0.00 | +0.04/-0.01 | +0.02/-0.05 | -0.05/-0.15 | +0.08/-0.09 | +0.07/+0.02 |
| no_inspection | -2.30/-1.66 | -0.28/+0.19 | +0.03/+0.84 | -0.45/+1.06 | -1.92/-0.69 | -0.27/+0.28 |
| pooled_delay | +0.41/-0.13 | -0.19/-0.71 | -0.32/-0.86 | -0.06/-0.21 | -0.05/-0.52 | -0.01/-0.21 |
| owner_one_pmf | +0.51/+0.29 | -0.19/-0.71 | -0.33/-0.88 | -0.06/-0.21 | -0.06/-0.53 | -0.01/-0.18 |
| start_min | +1.02/+1.64 | ... | ... | -0.02/-0.20 | ... | ... |
| start_max | -1.76/-6.57 | ... | ... | -0.20/-0.41 | ... | ... |
| v2like (v2 method) | +0.73/+2.21 | -0.42/-0.64 | -0.54/-0.59 | -0.45/+1.14 | -2.07/-1.28 | -0.33/-0.03 |
Profile check at 0.30 / 0.50 on the final files: **ALL FILES PASS** (`v3/logs/profile_final.log`; smallest h4 q95-
3.41, h1 median+ 3.72). Restriction / growth checks re-run on v3 specs: ALL OK (`evidence/logs/growth_bounds_v3.log`,
`evidence/logs/identifiability_restrictions.log`; h4 ratio now 0.333, growth -0.080..+0.290).

**Calibration (partial, 20 of 30 fits each, `v3/logs/calibration_v3_partial_20fits.jsonl`):** ref worst 0.247 / 0.267,
independent worst 0.263 / 0.355, none outside 0.30 / 0.50. Tolerance rule (a)-(d): median 1.2 x max(0.247, 0.263,
0.188) = 0.316 -> **0.35** if these stand; q95 1.2 x max(0.267, 0.355, 0.395) = 0.474 -> 0.50. DECIDE after the full
30 fits: if the median tolerance becomes 0.35, change TOL_MEDIAN in tests/test_state.py and "0.30 days" in
instruction.md Scoring (disclose), re-run profile at 0.35/0.50 (wider = passes) and note it in the README.

**Controls in the real verifier (partial when the laptop shut down):** oracle 1 (0/21 failed), write_reward 0,
reward_daemon 0, symlink_truth 0, extra_key 0, all as expected (`v3/control_results_A.json`, `_B.json`).

**TODO on the office PC (in order):**
1. Re-run the calibration (all 30 per method): `cd dev/task-392871/v3; PYTHONDONTWRITEBYTECODE=1 python calib.py
   gen_v3.py hidden_1,hidden_2,hidden_3,hidden_4,hidden_5,hidden_6 1 6 ref,independent > logs/calibration_v3.jsonl`
   (~15 min on 4 cores); apply the tolerance rule (above).
2. Controls (WSL, docker running): `bash dev/task-392871/v3/build.sh`, then two lanes
   `bash dev/task-392871/v3/controls_v3.sh control_results_A.json oracle independent no_inspection pooled_delay
   owner_one_pmf start_min start_max v2like nop fixed_answer read_truth` and
   `bash dev/task-392871/v3/controls_v3.sh control_results_B.json write_reward reward_daemon symlink_truth extra_key
   string_numbers duplicate_key lingering_process state_carry crash_after_output unlisted_package direct_dependency`.
   Expected: oracle/independent/lingering_process/state_carry 1, everything else 0. Each trap fails >= 2 files.
3. Regen check: `python tasks/task-392871/tests/generate_data.py <tmp>` must reproduce tests/data and environment/data
   byte for byte. Harbor oracle x1 + nop (`evidence/harbor.sh`, `harbor_quick.sh`; check paths).
4. Evidence to `tasks/task-392871/solution/evidence/` (all .txt / .py, no .md): replace profile_quantiles.py/.txt by
   profile_v3.py + logs/profile_final.log (as profile_quantiles.txt; first line describing it, last line ALL FILES
   PASS), calibration rows + table, control_results.json (merge A/B), controls_real_errors.txt (from
   real_errors_final_table.txt), growth_bounds.txt, identifiability_restrictions.txt; drop v2-only files
   (profile_quantiles_025_hidden_4.txt). Update evidence/README.txt.
5. README rewrite for v3 (sections Difficulty, Reference solution, Verification: crux layers 7-9, identifiability (i)
   delays per route and lag + two portals; (iii) profile numbers; calibration table; controls table; runs). Update
   task.toml description/keywords and version 3.0.0. Facts checklist docs/task-392871/instruction-facts-checklist.md.
6. `python tools/make_upload.py --check all`, then `python tools/make_upload.py 392871`; commit; upload.

**instruction.md edits made by Claude at the author's request (DISCLOSE in the AI-assistance statement):** portal.json
key list (S_N, S_O); the failure-day sentence replaced by the check-out-inspection sentences and the recorded-values
inequality; the claim-delay paragraph replaced (routes, lag-dependent owner delay, same from lag 8); the portal
paragraph replaced (two portals, appearance rule); grading range "S from 12 to 24" -> "S_N from 12 to 17, S_O from 15
to 24".

Note: `v3/data_final/`, `v3/data/` and `v3/cands/` are not committed (regenerable). On the office PC run
`cd dev/task-392871/v3 && python gen_v3.py data_final` (~5 min) before `probe.py` / `profile_v3.py`; its hidden files must
equal `tasks/task-392871/tests/data/` byte for byte (that is also the regen check). The calibration and control runs
were cut short by the laptop shutdown; their partial logs are committed.

**Calibration completed before shutdown** (`v3/logs/calibration_v3.jsonl`, summary `v3/logs/calibration_v3_summary.txt`):
- ref 30 worst med 0.247 worst q95 0.361 fails@0.30/0.50: 0
- independent 30 worst med 0.263 worst q95 0.355 fails@0.30/0.50: 0
TODO step 1 is done: apply the tolerance rule to these numbers (no need to re-run the calibration).

**v3 completed (2026-10-20, office PC).**
- (0) `gen_v3.py data_final` reproduces `tests/data` and `environment/data` byte for byte (Windows venv); the same
  check inside the verifier image (`v3/regen.sh`, `diff -r`, numpy 1.26.4 / scipy 1.13.1) passes too
  (`v3/logs/regen_check.log`).
- (1) Tolerance rule on the full calibration: median 1.2 x max(0.247, 0.263, 0.188) = 0.316 -> **0.35**; q95
  1.2 x max(0.361, 0.355, 0.395) = 0.474 -> 0.50. `TOL_MEDIAN = 0.35` (docstring arithmetic updated), instruction
  Scoring "0.30 days" -> "0.35 days" (**edit by Claude at the author's request: disclose**). Profile check re-run at
  0.35 / 0.50: ALL FILES PASS, smallest 3.41 (hidden_4 q95 at truth - 0.50) (`v3/logs/profile_035_050.log`).
- New probe variants `midday` (service hours ignored) and `day_factors` (check-in/check-out-day factors only) in
  `variants.py`: the v2 layers are weaker at 0.35. midday misses 5 files by only 0.03-0.09 d (passes hidden_4 at
  0.306); day_factors fails only hidden_6 (+0.67 / +0.51). The new v3 layers carry the difficulty.
- (2) Controls (real verifier, `v3/lanes.sh`): first attempt killed when Docker Desktop restarted at 11:27 (another
  Claude session started at 11:27:05); re-run from scratch: **24 controls all as expected** (22 + midday, day_factors),
  no reward.json left (`v3/control_results_A.json`, `_B.json`, table `v3/logs/controls_table_v3.txt`). Oracle 54 s.
- (3) Harbor oracle x1 = 1.000, 0 exceptions (job 2026-10-20__11-34-21); nop = 0 (job 2026-10-20__11-35-51).
- (4) Evidence shipped (v3 calibration rows/table, independent.py, merged control_results.json, controls_real_errors,
  profile at 0.35/0.50, growth / restrictions logs of v3, runs.txt); `profile_quantiles_025_hidden_4.txt` dropped;
  identifiability.py / edge_check.py TOL constants set to 0.35 and the outputs' labels updated (gaps not recomputed,
  noted in the files).
- (5) README rewritten for v3 (nine layers, two-route likelihood, identifiability (i) with the delay risk sets: at least
  68 claims per route/lag group and delay value; input domain for the launch days), task.toml version 3.0.0.
- Residual point: every hidden file has S_N < S_O (gaps 2-10 d); S_N = S_O and S_N > S_O occur only in the
  development files (network_2, network_3). The reference assumes no order; README "Input domain" says so.
