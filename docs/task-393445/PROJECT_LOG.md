# Project log — TB-Science task #393445 (`theatre-alarm-cascades-clock-offsets`)

Built with Claude Code on 2026-10-20 at the author's request: "a new mathematics task (applied mathematics,
formal mathematics, operations research or statistics), exceptionally challenging, research level, original;
follow every project rule except the blind trials; **no blind or other model trials** (credit limit and
time); essential static review only; do not claim checks that were not run".

Metadata: `mathematical-sciences` / `statistics` / `point processes: mutually exciting event streams recorded
on unsynchronised clocks`; schema 1.4 new structure (`turing/theatre-alarm-cascades-clock-offsets`).

## 1. Design

**Why this family.** The only design family in this repo that both pass5 models failed is the Hawkes
process with a hidden, persistent, shared background level of unstated form (#381730 v5, #390027); GPT-6
solved #392739 v1 with a pooled smoother, which the D3 hardening (log-sd 1.1, mean dwell 4.7-8.5 min,
half the fresh rates) defeats. The truncated-delay family was solved repeatedly (#382828, #382838, #392870,
#392871). So the base is #393406's D3-hardened shared jump-regime level, unchanged, with a NEW second crux.

**New crux: two unsynchronised clocks.** Operating theatre, 20 sessions (08:00-14:30); type 0 = patient-
monitor alarms stamped by the monitoring network (the reference clock: sessions and outages are on it),
types 1-2 = syringe- and volumetric-pump alarms stamped by the pump system's own clock = reference time +
an offset that is the same for the five sessions of a week and can differ between weeks, |offset| <= 60 s
(stated; distribution uniform, not stated). Recording is decided in reference time, so pump stamps can lie
outside a session or inside an outage (allowed and stated).
- Ignoring the offsets moves every monitor-pump pair by up to 60 s: knock-on alarms land before their cause
  or at wrong lags; cross-clock matrix entries collapse or swap direction.
- One global offset (the natural "fix" once a cross-correlogram peak is seen) misaligns three of the four
  weeks.
- Identification: the kernel g_j depends only on the parent type, so g_0 is pinned by monitor->monitor
  pairs and g_1, g_2 by pump->pump pairs, which no offset moves; the Lomax mode at 0 makes the offset the
  edge of the cross-clock lag distribution; stamps next to session/outage boundaries add hard bounds.

**Design iterations (all on 2026-10-20).**
1. *Per-session offsets* (20 per dataset): the reference worked on hidden_6 (A err 0.034) but the
   per-session offset likelihood was nearly flat on hidden_4 even at the TRUE parameters (argmax errors up
   to 7.5 s, max - truth ~2 log units; `offset_profile_debug.py`): heavy-tailed kernels (median delay ~12 s)
   leave few sharp cross-clock pairs per session, and level swings add background. Changed the DATA (not the
   tolerance): **one offset per week** (4 per dataset). Pooled over 5 sessions at the true parameters every
   weekly argmax is within 0.7 s and the best wrong mode > 3 s away is >= 25 log units worse.
2. *Reference search.* The joint likelihood in (offsets, kernel) has more than one stationary point: a Lomax
   delay beyond a shift Delta is exactly a Lomax with scale c + Delta, so a too-large offset is absorbed by a
   broader kernel plus a spurious reverse link. On hidden_4 the EM reached offsets +0.4..+2.8 s off (c_0 = 9
   vs 4, A[0][2] = 0.05 vs 0) with full log-likelihood -64665.2, while the EM with the offsets fixed at the
   truth reached -64644.8 (`profile_at_fit.py`; the earlier comparison without the excitation compensator
   was misleading and is not used). Added a "pilot" start (kernels from same-clock pairs only, cross-clock
   entries held at 0 for 25 iterations) next to the generic start; the EM continues from the start with the
   higher full log-likelihood. hidden_4 still lands at -64666 (offsets 1-3 s off in two weeks) but every
   scored quantity is well inside the tolerances; see 3.
3. *Speed.* `offset_table` took 77 of 82 s in a 12-iteration profile; grids changed to 0.5 s over [-60, 60]
   (iterations 0 and 9), 0.02 s within +-1 s, 0.002 s within +-0.04 s; updates every 9 iterations up to 36.
   Reference now 44-160 s per hidden set on this laptop (2 threads, two fits in parallel).

4. *Clock crux too soft with mirrored links* (calibration v1, `logs/calibration_runs_v1_mirrored_specs.jsonl`;
   tolerances by rule from 36 correct fits would have been 0.11 / 0.09 / 0.16). The no-offset control passed
   hidden_2, hidden_3, hidden_5 of replicate 0 and failed hidden_1 only by rho -0.097, hidden_6 by A 0.117;
   only hidden_4 (one-directional monitor->pump link 0.22) failed clearly (0.201). Mechanism: in every week
   one direction of the cross-clock links is only DELAYED by the offset, and a broader kernel absorbs a
   delay (Lomax residual); the other direction's children appear before their parents and are read as the
   reverse link, so with MIRRORED links the transfers cancel. Changed the DATA: four hidden sets get a strong
   ONE-DIRECTIONAL cross-clock link (hidden_1 monitor->volumetric 0.26, reverse 0; hidden_2 volumetric->monitor
   0.26, reverse 0; hidden_4 monitor->volumetric 0.28; hidden_5 syringe->monitor 0.24, reverse 0.04); hidden_3
   and hidden_6 stay mirrored (input-domain coverage). Every shipped hidden set has weekly offsets of both
   signs. Calibration restarted (v2).

**Open limitation (disclosed in README).** The reference does not always reach the global maximum in the
offsets (hidden_4, hidden_5 weeks with weak cross-clock links end 1-10 s off). The weeks where it misses
are the ones whose cross-clock links are weak, so the scored quantities barely move; the calibration
tolerances include this search error, which makes them more generous to agents, not less.

## 2. Files

- `tasks/task-393445/tests/generate_data.py`: generator (seeds 961-963 dev, 971-976 hidden; #393406's
  parameter sets, polling replaced by the weekly pump-clock offset).
- `tests/test_state.py`: #393413's verifier (file names `alarms.csv`, `sessions.csv`, `outages.csv`;
  tempdir prefix `taclock_`; env `TACLOCK_DATA_ROOT`).
- `solution/estimate.py`: reference (`offsets=` "week" | "none" | "global" | "session" for controls).
- `solution/evidence/mmpp_comparator.py`: finite-state MMPP comparator, offsets from the reference's offset
  phase.
- `dev/task-393445/evidence/`: calibrate.py, controls.py, run_controls.py, smoother_core.py (GPT-6's program
  from #392739, file names changed, session lookup widened by 61 s), isolation_check.py, cheap_checks.sh,
  harbor.sh, diagnostics (smoke.py, offset_profile_debug.py, fixed_vs_fit.py, profile_at_fit.py,
  check_hidden.py).

## 3. instruction.md (DISCLOSE in the AI-assistance statement)

Derived from the author's #393406 instruction with domain substitutions (faults -> alarms, hub ->
operating theatre, shift -> session, parcel-flow level -> clinical-activity level, file names, type labels).
The polling sentences were removed. New sentences written by Claude (minimal, factual; facts in
`instruction-facts-checklist.md`; the author may reword them):
1. sessions/outages "both on the monitoring network's clock, which is the reference clock";
2. "Patient-monitor alarms are recorded at their reference time. Syringe-pump and volumetric-pump alarms are
   recorded by the infusion-pump system's own clock: in week w, a pump alarm that occurred at reference
   time t is recorded at time t + delta_w, where week 1 is sessions 0 to 4, ..." plus the offset-range sentence;
3. the recording rule "An alarm is recorded only if its reference time is inside a session and outside every
   outage, so a recorded pump-alarm time can lie up to 60 seconds outside its session or inside an outage";
4. the outage sentence shortened to "During outages, alarms keep occurring and may trigger later alarms." (its
   "not recorded" clause repeated the recording rule: Writing quality check 1);
5. "in reference time" in the model sentence; the hidden-set sentence (clocks, 8,300-14,400 alarms, 1.53);
   the tolerance values.

## 4. Measured facts

- Recorded alarms: hidden 8,369-14,378; dev 8,642-9,431; 14,378 / 9,431 = 1.525 (stated 1.53).
- Offsets (all 9 datasets, 36 weekly values): -55.2 to 56.8 s (stated [-60, 60]).
- Shape: largest one-hour max/min 2.33 (stated 2.4). Level CV 1.534 (bound 1.6), one-minute correlation
  >= 0.807 (bound 0.8). Kernel c 3.5-14 s, gamma 0.4-0.7.
- Regeneration in the verifier image: byte-identical; sha256(ground_truth.json) = `9bf3cff2f789…1c7385a` (spectral radius stored rounded to 10 decimals: Windows and Linux LAPACK differed in the 16th digit).
- Exit-path isolation check: ALL PASS.

## 5. Results

- Calibration v2 (`evidence/calibration_runs.jsonl`, `calibration_table.md`): reference 18/18, 3/3 joint;
  MMPP 18/18, 3/3; worst correct 0.0865 / 0.0637 / 0.1215 (one hidden_6 replicate, both estimators agree)
  -> tolerances by rule **0.11 / 0.08 / 0.16**. no_offsets 7/18 sets, 0/3 joint; global_offset 1/18, 0/3;
  smoother (offsets corrected by the reference) 0/6 at 1 and 1.5 min.
- Reference on shipped hidden sets: worst hidden_4 0.086 / 0.037 / 0.119 (thinnest margin: f 0.119 vs 0.16).
- Real-verifier controls: see README table / `control_results.json`.
- Not run (author's decision): blind/model trials. **Open risk: pass5 unproven.** Further open risks: the
  reference's offset search can stop at a non-global stationary point (README, Known limitation); the no-offset
  control passes some individual sets (hidden_3 always, by design: mirrored links) while failing every
  replicate jointly.

## 6. Task Data Validation auto review (2026-10-20): FAIL 4.3 -> fixed

Two blocking dimensions failed; everything else passed (writing quality, author-chosen items, output
contract, scientific validity, security, similarity, genuine solution, anti-cheat, environment).
- **Execution contract, Checks 5/7:** "runs start with an empty working directory" was false: `_run` created
  `work/data` with the three CSV files and launched with `cwd=work`. Fix (code, instruction unchanged): the
  inputs go to their own root-owned, read-only `tempfile.mkdtemp(prefix="taclockdata_")` directory outside the
  working directory, deleted in the same `finally`. New control `empty_workdir` (exits 3 if `os.listdir(cwd)`
  is non-empty; expected 1).
- **Correctness/Coverage, Check 2 (boundary):** JSON `-1e-324` parsed as `-0.0` and passed `A >= 0`. Fix: the
  output is parsed with `parse_float=decimal.Decimal`; finiteness via `float()`, signs and [0, 1] bounds on the
  exact values; `-1e-324`, `1.0000000000000001`, `-1e-400`, `1e400`, NaN, strings, booleans rejected; a plain
  `-0.0` (zero) accepted (`evidence/contract_edge_cases.py`, `logs/contract_and_isolation.log`). New control
  `negative_zero` (expected 0).
- Slip during the fix: the `rmtree(data)` line was also inserted into `_probe` (NameError in
  test_package_allowlist for every submission); caught by the `empty_workdir` control (26 passed + 1 error),
  removed, re-graded.
- Exit-path isolation re-checked: ALL PASS. `make_upload.py` now refuses both defects for every task; it
  flags #382838, #392871 (float parsing), #393406, #393413 (data inside the working directory): port before
  any re-upload. CLAUDE.md and REVIEW_CHECKS (A6.9, C2.4b) updated.
