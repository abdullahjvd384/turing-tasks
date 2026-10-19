# Project log — slot #382828: plant-disease latent period from a two-sided surveillance window

Slug `turing/plant-disease-latency-surveillance-window` (mathematical-sciences / statistics, survival
analysis). Upload folder `tasks/task-382828/`; generator, calibration, controls in `dev/task-382828/`.

**History of the slot.** The slot first held a Tully–Fisher task (dropped, commit 2eb60e1), then the
rainfall tail-shape design (sessions 1–4, 2026-10-13..15). That design was not finished: in session 4 a
generic free-transition HMM matched the oracle on every coupled replicate (the hidden storm-type
coupling was representable), no data, calibration, controls or instruction existed, and one oracle fit
took 7–17 minutes. Its log and code are archived, not deleted: `docs/task-382828/rainfall_v0_PROJECT_LOG.md`,
`docs/task-382828/rainfall_v0_instruction-facts-checklist.md`, `dev/task-382828/rainfall_v0/`.

## 1. Decision and design (2026-10-18)

Author's brief (2026-10-18): update #382828 to every current project rule, complete it quickly, both
pass5 models must fail, no blind trials, take the approved tasks as the model.

Chosen: port the machinery of #392871 (the newest task of the #382876 family, built under every current
rule) to a new domain, with fresh latency truths and new seeds. Evidence that the family breaks both
models: #382876 approved with both pass5 models failing; #382838 reached the post-eval review (which runs
only when both models fail). #392871 adds the two-sided window on top, so this task is at least as hard
as #382838.

Domain: plant pathology. Plants stay in a nursery (arrival .. dispatch) whose irrigation supply carried a
waterborne pathogen; infection risk = the nursery's exposure intensity × a relative risk with its own
values on the arrival day and the dispatch day; latent period = infection → symptoms; a disease report
is filed 0–14 days after the symptom day; the surveillance database recorded reports only from its start
day S to the export day T; dispatches stopped after T_B (quarantine order). Files `reports.csv`
(`plant_id, arrival, dispatch, symptom, report`) and `surveillance.json` (`surveillance_start_day`,
`export_day`, `last_dispatch_day`); development folders `/root/data/nursery_1..3`.

Same as #392871: verifier (isolation, offline seccomp, duplicate-key rejection, contract first), the
stated class and its restrictions (relative-risk floor 1/20, growth rate in [−0.1, +0.3] with 7-day
change ≤ 0.15, latency ≤ 21 d, unimodal, |f'| ≤ 0.3, |f''| ≤ 0.4 on [1, 20]), exposure / arrival /
stay / delay / window specifications of the six hidden sets (they were tuned on #392871 so that every
crux layer bites), resources (2 CPUs, 4096 MB, 10240 MB, 600 s per run).

New: seeds (dev 382828301–303, hidden 382828401–406, calibration base 3,828,000), the latency
distribution of every file (none equals #392871's; hidden truths median / q95: 5.917/11.796,
5.298/9.512, 4.936/8.945, 5.799/9.460 (see §4), 4.146/7.938, 6.500/10.645), the domain, the
`duplicate_key` control (missing from #392871's control set; the rule comes from #382838's review).

## 2. instruction.md (2026-10-18)

The author's final #392871 instruction with 16 domain substitutions made by Claude (**disclose in the
AI-assistance statement**); sentence structure, numbers, bounds, limits and the closing line are
unchanged. Substitutions: faulty fluid batch / vehicle failure → waterborne pathogen / symptoms in
nursery plants; incidents → outbreaks; `network_k` → `nursery_k`; `claims.csv` / `portal.json` →
`reports.csv` / `surveillance.json`; columns `claim_id, check_in, check_out, failure, claim` →
`plant_id, arrival, dispatch, symptom, report`; `portal_start_day` / `last_checkout_day` →
`surveillance_start_day` / `last_dispatch_day`; vehicle(s) → plant(s); exposure → infection (for the
plant's own risk/probability); recall / repaired → quarantine order / destroyed; warranty claim → disease
report; claim delay → report delay; claims portal / launch day → surveillance database / start day;
claim file → report file; check-in volumes → arrival volumes; "Incident and reporting process" →
"Outbreak and reporting process".

## 3. Checks and runs (2026-10-18)

- Restrictions on all 9 generated files (`identifiability.py --restrictions-only`): all pass; smallest
  relative-risk ratio 0.082, max |f'| 0.158, max |f''| 0.170 (final data), all unimodal. Growth bounds: −0.090 ..
  +0.290, largest 7-day change 0.142. Part 2 of `identifiability.py` (the exact worst case) reads only the
  stated class, which is identical to #392871's, so its result (0.168 / 0.367 d; 0.145 d for medians
  below 2 d) is carried over, as #392871 carried it over from #392870.
- One-day stays per hidden file: 105, 55, 197, 96, 143, 10 (final data).
- Reference vs surveillance-start trap on the real hidden files, no time limit (`probe_real.py`,
  `logs/probe_real_v1.log`): reference worst |error| 0.158 (median, hidden_4) and 0.287 (q95, hidden_4);
  ignoring S errs +1.04 / +1.14 (hidden_1) and +0.72 / +0.23 (hidden_4).

## 4. hidden_4 latency changed (2026-10-18)

First calibration replicates with hidden_4 = Weibull(shape 2.6, scale 7.2): reference −0.35 / −0.45 and
−0.08 / −0.19, and −0.16 / −0.29 on the real file: the long tail under that file's declining exposure and
early export (T = 51) is too much extrapolation for 0.20 / 0.40. Probe (`cands_h4.json`, `probe_design.py`,
`logs/probe_h4.log`, 3 seeds each; reference "window", surveillance-start trap "right"):

| candidate | reference median / q95 | ignoring S, median / q95 |
|---|---|---|
| Weibull(2.6, 7.2) (old) | +0.06/−0.13, −0.16/−0.27, +0.03/−0.04 | +0.74/+0.19, +0.73/+0.27, +0.79/+0.24 |
| Weibull(3.0, 6.5) | +0.11/−0.02, −0.09/−0.15, +0.00/−0.03 | +0.57/+0.15, +0.49/+0.14, +0.51/+0.14 |
| **log-logistic(median 5.8, shape 6.0)** | +0.08/+0.13, −0.06/−0.07, +0.04/+0.13 | +0.56/+1.05, +0.46/+0.91, +0.54/+1.02 |

Chosen: log-logistic(5.8, 6.0) (truth 5.799 / 9.460): the reference is tight and the trap fails on both
quantiles. Restrictions re-checked (max |f'| 0.131, |f''| 0.160, unimodal). Only hidden_4 changed (the other
eight files are byte-identical on regeneration). Old hidden_4 calibration rows archived in
`dev/task-382828/evidence/logs/superseded_hidden_4_calibration_runs.jsonl`; controls re-run from scratch on the
final data (`logs/controls_v2.log`).

## 5. Calibration, tolerance and controls (2026-10-18)

- Reference calibration: 10 replicates × 6 hidden sets = 60 fits (`calibration_runs.jsonl`). Worst absolute
  errors 0.202 (median, hidden_3 rep 1) and 0.255 (q95, hidden_6 rep 2); reference passes all six sets in
  10/10 replicates at the final tolerances. Rule (unchanged from the family): larger of (a) smallest multiple
  of 0.05 ≥ 1.2 × worst error (0.243 → 0.25; 0.305 → 0.35) and (b) smallest multiple of 0.05 above the
  identifiability gap (0.20; 0.40) → **median 0.25 (was 0.20 on #392871), q95 0.40**. `TOL_MEDIAN = 0.25` in
  `tests/test_state.py`; the instruction's scoring sentence changed from 0.20 to 0.25 days (Claude's factual
  edit, **disclose**).
- Independent comparator `hist_density`: one replicate of every set (6 fits, `calibration_runs_hist.jsonl`),
  worst −0.13 / −0.22, all six pass.
- Trap calibration by simulation not run (author asked for speed); the binding evidence is the real-file
  controls. `sieve_coarse` (informational) was dropped from the final control set (its only run used the
  0.20 verifier and failed hidden_4 on both quantiles; `logs/controls_v2.log`).
- Final hidden_4, no time limit (`logs/probe_real_v2_hidden_4.log`): reference +0.000 / −0.175; surveillance
  start ignored +0.491 / +0.773. hidden_1 (unchanged): +1.039 / +1.142 vs reference −0.025 / −0.032.
- Controls on the final verifier in two lanes (`logs/controls_v3.log`, `logs/controls_v3b.log`; merged by
  `merge_lanes.py`). Another session's `calibrate.py` processes shared the CPU during these runs.
- Informational controls `exp_sieve`, `three_positions`, `smooth_profile` were skipped in the final run (made to
  exit at once in `controls.py`, author asked for speed) and are not in the final table.
- Both lanes were terminated from outside (SIGTERM) at about 23:10 while another session ran its own verifier
  containers (load average 12 on 4 cores); `right_only`, `onset_trunc` and `hist_density` were re-run in a third
  lane (`logs/controls_v3c.log`, `control_results_c.json`).
- Harbor oracle x1 = 1.0 (job 2026-10-18__21-27-42), nop 0.0 (job 2026-10-18__22-17-02); regen identical
  (`logs/regen.log`); isolation probe all five paths pass (`logs/isolation_check.log`).

## 6. v2 hardening after both pass5 models solved v1 (2026-10-19)

The author reported that both pass5 models solved v1 (no run folders available). No blind trials (author's
decision, credits exhausted). Stand-ins for the models: their own estimators for #392871 (same family; GPT-6
max and Opus 5.5 low pass5 runs, `dev/task-382828/evidence/proxy_models/`), run unchanged on renamed files.
On the v1 hidden files the GPT stand-in is within 0.19 / 0.30 on all six and the Opus stand-in within
0.10 / 0.09 on the three it finished (`proxies_on_v1_hidden.log`): they reproduce "both models solved v1".
Both hard-code the stated v1 class (arrival-day and dispatch-day factors only) and exposure spread uniformly
within the day (tent kernel).

**Design probes** (`dev/task-382828/design_v2/`, `probe_v2.py`, logs `probe_*.log`):
- (i) infection only during a stated daily irrigation window: an irrigation-aware reference is exact
  (-0.003, -0.027, +0.044), uniform-within-day estimators shift by about -0.375 (02-04) / +0.375 (20-22):
  reference-without-irrigation -0.40 / +0.33 / -0.35, GPT stand-in +0.26 / +0.35 / -0.49.
- (ii) relative-risk profile over the first / last six days, form not given: GPT stand-in +0.5 .. +1.6;
  greedy BIC forward search failed (stopped at no profile), the full 6+6 free-factor fit works.
- (iv) a separate report-delay distribution after dispatch: <= 0.15 effect, dropped.
- Long stays + full profile: reference -0.20 systematic on hidden_1 (not the ridge penalty: PEN_K 0.02 gives
  the same). Fixed by many short stays (stay distribution SHORT, ~12% one-day): hidden_1 -0.044 / -0.057.
- Biases of (i) and (ii) cancelled for estimators that miss both when signs differ (hidden_3 / hidden_5 GPT
  passed with 02-04 irrigation): irrigation aligned so both biases add (hidden_1 dispatch ramp: 02-04; the
  five arrival-side profiles: 20-22).
- hidden_6 lagged peak [1, 3, 4.5, 3, 2, 1.4] gave reference +0.31 / -0.15 (variance); peak on day 1
  [3, 4.5, 3, 2, 1.4] chosen (reference -0.13, -0.04, +0.01 over 3 seeds; GPT +1.27 .. +1.39). 20% one-day
  stays made the GPT stand-in pass (+0.24) and was rejected.

**Identifiability with the irrigation kernel** (`identifiability.py` IDENT_WIN): at |f'| <= 0.25, |f''| <= 0.3 the
median gap is 0.207 (window 20-22), so the stated bounds were tightened to |f'| <= 0.2, |f''| <= 0.25
(generator max 0.158 / 0.170): gaps median 0.188 (20-22) / 0.153 (02-04), q95 0.395 / 0.273, medians below 2
days 0.089 / 0.070. Tolerances follow the #392871 rule (1.2 x max(reference, independent method, gap)):
median 0.25, q95 0.50 (pending calibration).

**Final data**: latencies, seeds, windows, exposure curves unchanged; new: `nursery.json` (irrigation hours),
six-day profiles, SHORT stays; dev files get the same structures. Truths unchanged (ground_truth.json
byte-identical). Real hidden files: reference within 0.112 / 0.245; GPT stand-in fails all six
(median -0.85, +0.90, +0.63, +0.80, +0.64, +1.26); Opus stand-in -0.72, +0.22, +0.49 on the first three.

**Verifier**: ported #392871's (ALLOWLIST_GUARD, test_package_allowlist) and stages `nursery.json`.
**instruction.md**: edits by Claude at the author's explicit request (**disclose**): nursery.json and its example
path; hour convention; irrigation sentences; the relative-risk sentence (product of arrival and dispatch factors,
1 from 6 days on, values and form not given); density bounds 0.2 / 0.25; nursery.json in the deliverable;
"irrigation hours" in the grading section; scoring tolerances.
**Controls**: new uniform_day, edge_only, model_gpt, model_opus (stand-ins), unlisted_package, direct_dependency;
informational sieve_coarse / three_positions / smooth_profile / exp_sieve dropped.

## 7. v2 completion (2026-10-19)

- hidden_6 needed a second change: with 10,000 plants its reference calibration erred +0.28 / +0.36 in 2 of 4
  replicates (multi-start: same optimum, so genuine finite-sample spread). Final hidden_6: 12,000 plants and the
  SHORTER stay distribution (18% one-day); reference calibration -0.16 .. +0.07, GPT / Opus stand-ins +1.18 / +1.06.
- Calibration (5 replicates x 6 sets = 30 reference fits, 6 independent-method fits): worst reference errors
  0.248 (median, hidden_4 rep 4) / 0.228 (q95); independent 0.160 / 0.197. Rule 1.2 x max(reference, independent,
  gap): median 1.2 x 0.248 = 0.298 -> **0.30**, q95 1.2 x 0.395 = 0.474 -> **0.50** (instruction updated: Claude's edit).
- At 0.30 two variants pass and were reclassified as informational: `short_stays` (one-day stays identify the
  latency; still needs irrigation, both window ends, delays) and `uniform_sieve` (uniform intensity within the stay
  WITH the full profile: the profile absorbs within-stay trends). The README's separate "intensity within the stay"
  layer was folded into the profile layer. `cond_aic` fails only hidden_1 q95 (-0.509 vs 0.50).
- Verifier: strict offline probe ported from #392869 (make_upload rule added by another session).
- Controls: 4 verifier lanes (another session's verifier jobs shared the machine earlier); every expected reward
  matched; reference and independent method score 1; GPT stand-in 0.
- Harbor oracle 1.0 (job 2026-10-19__13-56-15, final verifier), nop 0.0; regeneration byte-identical.

## 8. Finite-sample check (new rule after #392871's Test Accuracy failures, 2026-10-19)

`dev/shared/profile_quantiles.py` on the v2 files: hidden_2's 95th percentile was too weakly determined (pinned at
truth - 0.50 only 1.83 units below the best fit). hidden_2 got the SHORTER stay distribution (472 one-day stays);
re-calibrated (5 reps, reference and independent), real-file reference -0.107 / -0.173, GPT stand-in +0.79, Opus +0.18
(it still fails five files). Profile check now ALL FILES PASS, smallest 3.86 units. Controls that must pass (oracle,
hist_density, lingering_process, state_carry) and the informational variants re-graded on the final files (lane G);
expected-0 controls keep their reward only if they fail a file unchanged since their grading (merge_v2.py).

## Writing quality check 1 (Task Data Validation AR of #382828, 2026-10-19)

"Each involves a ... " in the data paragraph was flagged as removable scenario repetition. Deleted that sentence and
the next one (it repeated the later "No ... outside the ..." sentence) in #382828 and #392871: Claude's edit at the
author's request (**disclose**); no contract fact removed. make_upload.py now refuses "Each ... involves" sentences.
