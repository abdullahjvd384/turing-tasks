# Project log — slot #382838: spoilage latency from truncated cold-store reports

Slug: `turing/spoilage-latency-truncated-reports`. Upload folder `tasks/task-382838/`; generator,
calibration, controls and evidence in `dev/task-382838/`. Facts checklist for the author:
`docs/task-382838/instruction-facts-checklist.md`.

## 1. Brief and design decision (2026-10-17)

Author's brief: a new task highly similar to #382876 (which passed pass5: both GPT-6 max and Opus
5.5 low failed; Pass@1 and every auto-review dimension passed), same method, moved to a different
mathematical domain where exactly the same pattern occurs; **no blind trials** (AI credit and time
limits; author's decision), every other project rule applies.

Domain: food-safety recall analytics (`mathematical-sciences` / `operations-research`). A cold
store becomes contaminated; product lots stay in it from intake to dispatch (1–21 days); a lot is
contaminated at the store's contamination intensity × a relative risk depending only on the day's
position in the stay (form hidden; in the data, intake-day and/or dispatch-day factors up to 7×,
one flat set); the latent period (contamination → spoilage) has a hidden family; a lot is reported
only if it spoiled by the data cutoff $ T $; dispatch stopped after $ T_B $ (recall order), lots
still inside are destroyed. Intake volumes are not provided. Every layer of #382876 maps one to
one: right truncation; the store's intensity vs the report curve; the hidden within-stay relative
risk; the extrapolated upper tail.

Built in from the start (rules learned on #381730/#381775/#382876/#390027): schema 1.4 new
`task.toml`; verifier = #390027 infrastructure (no pipes, exit-0 rule, `os.killpg`, purge of every
runner-owned file/IPC object on every path, runner uid 59999 without home, seccomp no-network
filter + `test_graded_offline`) + #382876 contract and tests; script-validation literals; evidence
as `.txt`; the three identifiability restrictions (relative-risk floor 1/20; latency density
unimodal, $ |f'| \le 0.3 $, $ |f''| \le 0.4 $ on days 1–20) and every per-run cap (600 s, 2 CPUs,
4096 MB, 10240 MB storage) in the checklist.

## 2. Data

New seeds (3828383xx dev, 3828384xx hidden) and new parameter sets of the same difficulty as
#382876 (five sets with intake/dispatch-day factors, intake/dispatch sums far from 1 to avoid the
factor-swap confounding; one flat set with a sharp intensity bend). Truth medians 4.48–5.46 d,
q95 8.25–13.35 d. Hidden files 10,000–12,000 reports, dev 1,300–1,800. Every set satisfies the
restrictions (`dev/task-382838/evidence/logs/identifiability_restrictions.log`): smallest
relative-risk ratio 0.09, max slope 0.206, max curvature 0.246, all unimodal. One-day stays per
hidden file 8–184. Generator renames (vocabulary only) verified byte-identical on all files.

## 3. Verification so far (2026-10-17)

- Verifier image: oracle 20/20 checks (incl. offline), nop 1/20 (offline only).
- Exit-path isolation check: ok / crash / no output / invalid JSON / timeout all clean.
- Identifiability Part 2 (MILP worst case) is data-independent; result lines reused from the
  2026-10-17 run (median 0.168 d, q95 0.367 d; medians < 2 d: 0.145 d), with a note in the log.
- Calibration (10 reps reference + 2 variants, 4 reps 8 traps) and the 23 other controls running.

## 4. instruction.md (2026-10-17)

Written by the author from the facts checklist. Edits by Claude at the author's request (**disclose in
the AI-assistance statement**): (1) "double-quoted" names and paths turned into code spans (Writing
quality check 7); (2) the title made a `#` heading; (3) "Its density $ f $" → "Its density $ f(x) $
(per day, for a latent period of $ x $ days)", so the derivative bounds have units. Pending: the two
tolerances (TOL_MEDIAN, TOL_Q95) after calibration, and the curvature bound 0.4 if the q95 tolerance
falls below the identifiability worst case 0.367 d. `make_upload.py --check 382838`: OK.

## 5. Calibration round 1 and the hidden_1 redesign (2026-10-17)

Round 1 (60 reference fits): worst reference error 0.182 d (median, hidden_1 rep 0) and 0.278 d
(q95, hidden_6) → by the rule median 0.25, q95 0.35. Two problems:
- **Median 0.25 is looser than #382876's 0.20** and lets `three_positions` pass all six sets in one
  of three replicates; `smooth_profile` (the careful-agent approach) failed every replicate only by
  0.25–0.31. Cause: hidden_1 alone (gamma mixture, q95 13.35 d) has a median SD of ~0.09 for all
  three good estimators (data noise, not method). Without hidden_1 the worst is 0.148 → 0.20.
  **Fix:** hidden_1's latency → lognormal mixture (0.84, 4.6, 0.30) + (0.16, 9.2, 0.26) (median 4.94,
  q95 10.56; unimodal, slope 0.169, curvature 0.182). Only hidden_1 and ground_truth.json changed
  (checked byte by byte); its old calibration rows archived in `logs/superseded_hidden_1_*.jsonl`.
- **q95 0.35 < the identifiability worst case 0.367 d.** A tighter curvature bound was probed
  (`curv_probe.py`): 0.3 still allows ≥ 0.33; 0.25 would work but hidden_3 has 0.246 (no margin).
  **Tolerance rule extended** to: each tolerance = max(smallest multiple of 0.05 ≥ 1.2 × the
  reference's worst error over its 60 fits, smallest multiple of 0.05 above the identifiability
  worst case [0.168 → 0.20; 0.367 → 0.40]). A tolerance below the class's intrinsic ambiguity would
  fail correct answers.

Note: three Python workers seen during this step belonged to another session's task (#392708) and
were left alone; they share the CPU.

## 6. Final calibration, controls and the hardening probe (2026-10-17)

- Calibration (hidden sets only; hidden_1 redesigned): worst reference error 0.148 (median) and
  0.278 (q95) → rule (a) 0.20 / 0.35; identifiability floor (b) 0.20 / 0.40 → **0.20 / 0.40**.
  Reference all six 10/10, variants 9/10 and 10/10. Traps all-six 0/4 except the free three-day
  table (2/4; it contains the true structure → informational).
- Controls on the final verifier (`logs/controls_final.log`): all as expected except two
  correct-structure methods that pass the real hidden files: `three_positions` (informational) and
  `exp_sieve` (stay-conditional, position factors and a flexible density, one exponential growth
  rate; its worst error on the real files is 0.12) → reclassified as informational: neither omits
  the crux (stay conditioning + diagnosed position structure); they simplify a nuisance.
- **Margin of the main crux on the real files is thin:** `smooth_profile` fails hidden_4 (+0.204)
  and hidden_5 (+0.214) only (hidden_2 −0.199 passes). Probe of stronger dispatch-side factors on
  the real seeds (`probe_specs.py`, logs/probe_hidden_*.log): hidden_4 8× → +0.232, hidden_5 (0.5, 6)
  → +0.173, hidden_2 (0.4, 6) → +0.200: factor size does not drive the smooth profile's error, so no
  redesign was made. #382876's own smooth_profile control also failed only 3 checks; its flat set
  (hidden_6) caught three_positions / exp_sieve / smooth_profile on the real file, partly by the
  realisation (its calibration errors there are −0.24 … +0.01). Seeds were NOT re-drawn to make
  traps fail (that would cherry-pick the test data). **pass5 risk: somewhat higher than #382876**
  (author informed; no trials by the author's decision).

## 7. Final verification and upload zip (2026-10-17)

- Generator reproduction in the verifier image: all 12 hidden files and ground_truth.json identical
  (sha256 a5e9762d…1991). Harbor oracle ×5 = 1 (5/5, job 2026-10-17__17-33-01), nop = 0.
- Controls 25/25 as expected (two informational), none left a reward.json; isolation check clean.
- README complete (Identifiability, calibration table, controls table, runs); evidence shipped
  (14 files, .txt/.py/.json/.jsonl); `make_upload.py 382838` OK → `uploads/task-382838.zip`.
- **Author to disclose (AI-assistance statement):** the three instruction edits of §4 and the two
  tolerance numbers (0.20 / 0.40) inserted by Claude.
- Open risk (no trials, author's decision): the smooth-profile method misses by only ~0.004–0.014 d
  on two hidden files (§6); pass5 risk somewhat higher than #382876.

## 8. Auto review 4.6 — Correctness/Coverage check 2 (input domain) FAIL (2026-10-17)

Finding: the instruction leaves the stay-position relative risk of unknown form, but all six hidden
sets vary only the intake/dispatch days and the oracle fits only the first two / last two days, so "a
solver hard-coding ordinary risk at interior positions can score 1 without handling ... doubled risk
on the third day of a long stay". (#382876 has the same latent gap; its review did not flag it.)

Attempted fix: widen the suite + oracle (nested free factors for the first/last k days, k = 0,1,2,3,5).
Probes on the real hidden seeds (`probe_interior*.py`, `probe_ref.py`, `probe_forced.py`, logs/probe_*):
- third day after intake ×3: oracle +0.035 (selects k=3), but a travel-day-only solver also passes (+0.07);
- ×6 / ×4 on days 3–4 / ×5 alone: oracle +0.73 … +0.94 (mis-selects), shortcut solver −0.02 … +0.28;
- day before dispatch ×3: oracle −0.51 (selects k=1); block 2nd–3rd day before dispatch ×2.5: −0.197.
**Interior position effects are not estimable at 10,000–12,000 reports** (a bump on day k trades
against day k−1 plus a one-day-longer latency); only intake/dispatch-day effects are. Widening is
therefore not viable; all files restored to commit 60a34b9. Decision needed (author): narrow the
stated class, or a deeper redesign (e.g. sets with many short stays that identify interior effects).

### 8.1 Decision (author): narrow the stated class (2026-10-17)

`instruction.md` line 15, **minimal factual edit by Claude at the author's request (disclose)**: "its
form is unknown" → "It takes one common value on every day of a stay except possibly the intake day
and the dispatch day, whose own values are unknown; on a one-day stay, where the intake day is also
the dispatch day, the two effects multiply." The tests, reference, data, calibration and controls are
unchanged (they already cover exactly this class: no effect, intake only, dispatch only, both raised,
raised + lowered). README Difficulty rewritten (layer 3 = the sizes and directions of the travel-day
effects); the probe record ships as `solution/evidence/interior_probes.txt`.
**pass5 risk now high**: the location of the structure is disclosed; remaining difficulty is the
truncation, the intensity vs report curve, the size/direction of the travel-day effects (constant
risk is off by up to 0.94 d) and the latency family (best parametric family off by up to 0.9 d q95).

## 9. Auto review 4.6 — Writing quality check 6 FAIL (2026-10-17)

"Its log-growth rate stays approximately between −0.1 and +0.3 per day and changes by no more than
about 0.15 per day over any seven-day period" has two readings (hard vs soft bounds). The generator
satisfies exact bounds (growth −0.04 … +0.29; largest 7-day change 0.142, hidden_5). **Instruction
(minimal factual edits by Claude at the author's request, disclose):** "approximately"/"about" removed
→ "stays between −0.1 and +0.3 per day, and any two of its values at most seven days apart differ by
at most 0.15 per day"; the vague "The risk was small" → "A lot's probability of being contaminated
is proportional to its total risk over its stay" (exactly what the generator does). Prevention:
`make_upload.py` refuses hedge words (approximately, roughly, nearly, small, low, about N, around N);
the audit shows 381730, 390027, 392708, 392739 use "about N" and 382876 "approximately"/"low".

## 10. pass5RewardValidation run #95655 (2026-10-17 22:54): invalid Opus rollout — platform issue

- GPT (openai/gpt-6-sol) ran normally and **failed the task** (reward 0: the intended outcome).
- anthropic/claude-opus-5-5 [low], harbor_trial_2 (trial 6794028_27435585__task__CQNGYrc, started 22:08,
  completed 22:24): reward "—", "trajectory has no agent/assistant step". Cause in the platform's own
  warning: `litellm.BadRequestError: AnthropicException - invalid_request_error: "You have reached your
  specified workspace API usage limits. You will regain access on 2026-11-01 at 00:00 UTC."`
  (request_id req_011Cg8BLSg9XD2A7i7s8tHED). The platform's Anthropic workspace was out of quota, so
  the agent's first model call was refused and the agent never acted. **Not a task defect**: no
  command touched the task; same class as #392708 run #93940 (depleted credits).
- Action: do not re-upload or change the task. Report the quota error to the Turing PM/support with
  the request_id; re-run the evaluation for the Opus model only after they confirm the workspace limit
  is lifted (a re-run before that hits the same limit and may use up an attempt; Pass@1 shows 4 of 6
  remaining).

## Post-eval auto review 2026-10-18 (Task Clarity FAIL x2, Requirement Coverage FAIL x1) and fixes

- Task Clarity: "Its log-growth rate stays between -0.1 and +0.3 per day, and any two of its values at most
  seven days apart differ by at most 0.15 per day": "its" could be the rate or the intensity. GPT-6 (max)
  capped the growth rate at +0.15 and failed only hidden_6 (median 0.642, q95 0.620); the other five files
  passed. A dispute was drafted (the reference with GPT's cap enforced still passes hidden_6: -0.151 / -0.047,
  `probe_slope_cap.py`), but because hidden_6 was GPT's only failure the wording was fixed instead:
  "Its log-growth rate $ r(t) $, the derivative of the logarithm of the intensity at day $ t $, stays between
  $ -0.1 $ and $ +0.3 $ per day, and $ |r(t) - r(s)| \le 0.15 $ per day whenever $ |t - s| \le 7 $ days."
  Generator re-checked under this reading (`growth_bounds.py`: -0.035..+0.290, largest 7-day change 0.142),
  shipped as evidence.
- Requirement Coverage: "temporary files must go in the working directory or /tmp" was a location rule no
  test enforced (the purge silently deletes a /var/tmp file). Now a permission: "temporary files may be
  written in the working directory, in `/tmp` or anywhere else the unprivileged user can write" (same edit in
  every task's instruction except 392739/392762, whose sentence was already a permission).
- `make_upload.py` lints both defects. C2.3a: hist_density labelled "structurally independent".
- **pass5 risk:** with the clear sentence, GPT-6 may now pass hidden_6 too and therefore the whole task.

## v4 attempt (2026-10-18/19): precision hardening — FAILED, withdrawn

After both models solved v3 (pass5), tried tightening instead of a new crux: hidden files 28,000-30,000
reports, |f''| <= 0.2, median tolerance 0.15 (reference worst 0.084 / 0.158 over 18 fits; identifiability
gap 0.133 at |f''| <= 0.2). Real-verifier controls showed every careful approximation (smooth profile, free
three-day factors, coarse sieve, one exponential intensity) passing all six files: more data makes the
approximations more accurate too. **Lesson: precision does not separate careful methods; only a new crux
does.** Archived in `dev/task-382838/v4_archive/`.

## v5 (2026-10-19): two reporting routes + two-sided reporting window

New crux on top of v3: each report is filed K = report - spoilage days after spoilage (0..14); store staff
report lots that spoiled on or before dispatch, customers report the rest, each route with its own unknown
delay distribution (from #392870); a lot is in the file only if S <= report day <= T (two-sided window, from
#392871). Ported from #392870's code (`port_382838_v5.py` in the session scratchpad): reference reporting
matrix C(b, o) = P_route(o)(S - o <= K <= T - o), per-route NPMLE delay pmfs (fixed point; independent EM in
the controls agrees to 1e-12). Fresh latency truths (different from #382876/#392870/#392871). Design probe
(`logs/probe_v5_s7101.log`, one replicate per hidden set): reference within 0.10 / 0.19; own_route up to
-1.39, pooled_delay -1.68, right_only +0.52, spoilage_trunc -3.87 / -8.09 days. Density bounds back to
|f'| <= 0.3, |f''| <= 0.4 (gap 0.168 / 0.367), 10,000-12,000 reports. Author rewrites instruction.md from
`instruction-facts-checklist-v5.md`. Reduced evidence at the author's request (time): calibration 5
replicates (reference + independent method), required controls only; contract/isolation controls carried
over (verifier code unchanged); optional variants skipped.

## v6 (2026-10-19): washdown-time exposure + six-day intake/dispatch profile (both pass5 models solved v5)

Both roster models solved v5 (author's report). No AI trials (credits exhausted, author's decision); difficulty
evidence = real-verifier controls on the final hidden files + stand-ins (the roster models' own #392871
estimators, `proxy_models/`, run with the input format renamed). Two new crux layers, ported from #392871 v2:
(1) contamination only during a stated daily washdown window (`washdown_start_hour`/`washdown_end_hour` in
`store.json`; lattice cell (start+end)/2/24*M, M = 4); hidden windows 02:00-04:00 (hidden_1) and 20:00-22:00
(others), each aligned with the profile side so the timing and the profile biases add; (2) relative risk =
intake factor(days since intake) x dispatch factor(days until dispatch), both 1 from day 6 (12 free log
factors, ridge 0.5, no model selection in the reference). Density bounds |f'| <= 0.2, |f''| <= 0.25: exact MILP
gap 0.188 / 0.395 (edge 0.089 / 0.070). Short stays (SHORT/SHORTER stay mixes) keep the latency identified.

Finite-sample check (`dev/shared/profile_quantiles.py`, rule from #392871): first v6 data failed on hidden_2,
hidden_4, hidden_6 (boundary points within 3.0 units) -> redesign, not wider tolerances: hidden_2 and hidden_6
get a declining intake profile, hidden_4 more one-day stays (`cand_profile.py`, logs `cand_h*.log`); final
data ALL FILES PASS, smallest boundary difference 3.70 (hidden_5, median + 0.30).

Verifier: strict offline NET_PROBE + `test_graded_offline` ported from #392869. Tolerances 0.30 / 0.50.

instruction.md edits made by Claude with the author's consent (to disclose): removed "Each concerns a cold
store handling contaminated lots."; `store.json` key list now adds `washdown_start_hour` and
`washdown_end_hour`; added "Hour $ h $ of day $ d $ is the time $ d + h/24 $."; added the two washdown
sentences ("Contamination reached lots only during the store's daily wet washdown. ..."); "at any moment during
the washdown"; replaced the intake-day/dispatch-day sentence with the six-day intake and dispatch factor
sentence ("... Both factors equal 1 from 6 days on; their values for 0 to 5 days are unknown and their form is
not given."); density bounds 0.3/0.4 -> 0.2/0.25; "washdown hours" added to the list of what differs between
files; scoring 0.20/0.55 -> 0.30/0.50.

### v6 state at handoff (2026-10-19 evening, office PC -> personal laptop) — NOT YET UPLOADABLE

Done and recorded (dev/task-382838/evidence/): calibration 30 reference fits (all within tol) + 6 independent
(hist_density) fits; tolerance rule exact (median 0.226 -> 0.25 by (a)-(c), raised to 0.30 by (d): hidden_5 at
truth+0.25 only 2.16 units, `logs/profile_t025_h5.log`; q95 0.474 -> 0.50); test_state.py docstring updated;
profile check ALL FILES PASS (min 3.70); regen byte-identical; isolation ALL PASS; restriction/growth checks rerun
on final files; Harbor oracle 1.0 (job 2026-10-19__18-02-38), nop 0.0 (18-07-54).
Real-verifier controls (control_results.json, merge_v6.py lanes F/A/A2/A3/A4/P/P2): 28 graded, all as expected (state_carry 1);
oracle 1, hist_density 1. NOT graded yet: `model_opus` (lane P2 was running when the PC was
shut down) -> rerun: `CTRL_OUT=control_results_v6_P2.json bash controls.sh model_opus` in WSL, then
merge_v6.py, controls_table.py > controls_table.md, fill_readme.py (fills STAND_INS from model_opus), ship_evidence.py,
`python tools/make_upload.py 382838`. Dropped as optional: uniform_sieve, short_stays, lingering_process.

OPEN WEAKNESS (author chose "ship now" at 18:50, to be fixed later): four hidden latency truths are standard
two-parameter families (hidden_2 log-logistic, hidden_3 gamma, hidden_4 Weibull, hidden_6 lognormal), so
`cond_aic` (best of lognormal/gamma/Weibull/log-logistic, everything else right) fails only hairline:
hidden_1 q95 abs error 0.510 > 0.5. Also narrow: edge_only (hidden_6 median 0.356 > 0.3), own_route (hidden_6 q95
0.538 > 0.5), pooled_delay (hidden_6 q95 0.684 > 0.5). Fix = give all six hidden files non-standard unimodal latency
shapes (e.g. lognormal mixtures with a right shoulder) within |f'| <= 0.2, |f''| <= 0.25 so every 2-parameter
family misses by a wide margin; instruction unchanged; then rerun identifiability --restrictions-only, profile
check (cand_profile.py / profile_quantiles.py), calibration, controls, Harbor, README.

## v6b (2026-10-20): hidden_1 latency with a right shoulder (open weakness of v6, partly fixed)

Goal (author): give all six hidden files non-standard unimodal latency shapes so that every two-parameter family
(control `cond_aic`, which failed v6 only by a hair: hidden_1 q95 0.510 > 0.5) misses widely; instruction unchanged.
Method: `shape_screen.py` (population best fit of each family to a candidate density; the version without an
exponential tilt tracks the real `cond_aic` fit: proxy 2.72 / 1.38 / 1.60 vs real 2.86 / 1.38 / 1.02 tolerance units),
then real probes on the regenerated files (`real_probe.py`, `logs/probe6b/`).

Finding: right-shouldered mixtures (body + a lognormal component at about 2.3 x the body median, weight 0.15-0.25)
make `cond_aic` miss q95 by 1.2-3.7 days on every file, but on five of the six hidden set-ups they also leave q95
unidentified to +-0.5: the profile-likelihood check (`dev/shared/profile_quantiles.py`) puts truth + 0.50 within
0.02-2.8 units of the best fit (q95 near 14: all of hidden_2..6; q95 near 12.5-13: hidden_2/3/5/6 still fail; logs
`logs/probe6b/g*_profile.log`, `logs/superseded_v6shoulder_profile_quantiles.log`), and the reference's calibration
error grows to +0.47 / +0.68 (`logs/superseded_v6shoulder_calibration_v6_oracle.jsonl`). A wider q95 tolerance does not
help (0.5 units at +0.50 on q95~14 data). Left-skewed shapes are matched by the Weibull (proxy miss ~0.5) and break
unimodality. Only hidden_1 (S = 23, dispatch-side profile) passes everything with a shoulder.

Decision (author, "Hybrid"): hidden_1 latency = 1.0 x LN(4.898, 0.271) + 0.234 x LN(11.249, 0.274) (median 5.302, q95
13.262; |f'| 0.166, |f''| 0.186, unimodal); hidden_2..6 and the development files unchanged (byte-identical to v6),
so their v6 calibration, profile and control records stay valid. hidden_1 evidence: 5 reference calibration fits
(worst q95 0.353) + 1 independent fit, profile check (q95 boundaries +6.48 / +8.87, median +16.55 / +10.58), real-file
errors (reference +0.010 / -0.061; GPT stand-in -0.994 / -1.440; uniform_day -0.362 / -0.430). Tolerance rule still
exact: median 0.226 -> 0.25 raised to 0.30 by (d) (hidden_5 unchanged); q95 1.2 x max(0.353, 0.229, 0.395) = 0.474 ->
0.50. Re-graded on the final files: oracle, hist_density, state_carry, cond_aic, right_only, model_opus (lanes B1-B3);
every other control keeps its v6 grade because it fails a check on an unchanged file (merge_v6.py CHANGED_AFTER).
README counts recomputed from the shipped files (one-day stays 671-1815, at least 706 lots per route in [S, T - 14];
the old 409-1793 / 740 were stale). Still open: hidden_2..6 latencies remain closed-form families (log-logistic, gamma,
Weibull, generalised gamma, lognormal); `cond_aic` now fails hidden_1 only, but by a wide margin. edge_only /
own_route / pooled_delay on hidden_6 unchanged (a stronger hidden_6 intake profile widened them but failed the
profile check, `logs/probe6b/h6orig_profile.log`).
Verifier port (make_upload refusal, rule from #392871 Determinism FAIL): the offline probe `NET_PROBE` no longer
does a name lookup (getaddrinfo of pypi.org; a hosts file or resolver cache can answer it offline); copied
verbatim from tasks/task-392871/tests/test_state.py. It can only make `test_graded_offline` pass where it passed
before; `nop` and `cond_aic` re-graded on the final verifier (lane B4). Timeouts: under load (two lanes + Harbor +
host probes on 4 cores) right_only and cond_aic hit the 600 s limit on hidden_1 (lanes B3/B1); right_only keeps
its v6 record (fails unchanged hidden_4) plus a no-limit hidden_1 probe (+1.08 / +1.23), cond_aic re-graded alone.

## Auto review 2026-10-20 (score 4.6): tests Correctness/Coverage check 2 (input domain) FAIL, fixed

Finding: the washdown window was unrestricted in instruction.md (any start/end hour), but every graded window is two
hours long (02:00-04:00 hidden_1, 20:00-22:00 hidden_2..6) and the reference collapses each window to one midpoint
lattice cell (M = 4: 03:00 / 09:00 / 15:00 / 21:00), so a conforming wider or differently placed window was neither
graded nor handled exactly. Fix (class narrowed to what is graded, REVIEW_CHECKS C2.0): instruction now says the
washdown ran "either from 02:00 to 04:00 or from 20:00 to 22:00" (Claude's minimal edit at the author's request,
to disclose); development file store_2 moved from 08:00-10:00 to 02:00-04:00 so every shipped file is in the class.
Hidden files, truth, calibration, profile and controls unchanged (the hidden data are byte-identical). Both allowed
windows are graded and both midpoints are lattice points of the reference. Same latent defect in #382828
(irrigation hours) and #392871 (service hours, "two-hour" stated but start unrestricted): same hidden windows,
same dev 08-10 file.
