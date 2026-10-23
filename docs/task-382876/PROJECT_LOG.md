# Project log — slot #382876: incubation period from a right-truncated, coarsely observed outbreak line list

Slug: `terminal-bench-science/incubation-period-truncated-linelist`. Upload folder
`tasks/task-382876/`, dev material `dev/task-382876/`, scratch `.calib_tmp/inc382876/` (not in git).

## 0. The idea (2026-10-10)

Supplied by the author ("Candidate 3"). An outbreak line list of 800–3000 cases: for each case an
exposure window [L, R] (days) and the onset day O. Cases are listed only if onset ≤ T (the study
end). Estimate the median and the 95th percentile of the incubation-period distribution. The
candidate's crux is right truncation: the textbook doubly interval-censored MLE that ignores it is
biased short (the early-COVID/Wuhan error). The remedy is the truncated likelihood of Reich,
Lessler, Cummings & Brookmeyer (2009, Stat Med 28:2769–2784; R package coarseDataTools).

**Correction to the candidate as written.** In the candidate the truncation is *stated* ("only
cases with onset on or before T are in the file"). Every earlier slot shows that a stated pitfall
is no pitfall (#381730 v1–v4, #381774 v1): a careful frontier agent writes the truncated
likelihood in one pass. The candidate also simulates exposures *uniform* over the study period,
where the standard Reich correction is exact. Two hidden structures were therefore added, both
realistic, both identifiable from the data, and both stated as facts without their form:

1. **The epidemic curve is not given.** Infections follow the outbreak's incidence curve (slow
   start then acceleration, sustained growth, growth then control). The exposure windows are
   coarsened at random, so *given its window, a case's infection time has density proportional
   to the epidemic curve on the window, not a uniform one*. The field default (uniform within the
   window: Reich et al. 2009, coarseDataTools, Lauer et al. 2020) then puts infections too early
   in a growing outbreak and biases the incubation period long; the same curve also enters the
   truncation normalisation. One exponential growth rate (Linton et al. 2020 style) is biased
   when the growth rate changes.
2. **The incubation family is not given** (Weibull, gamma, generalised gamma, log-logistic,
   lognormal and two-component mixtures across the line lists). Under truncation the upper tail
   is only partly observed, so a parametric q95 is largely extrapolation: a lognormal fit to
   Weibull data gives q95 +5 days, and selection among the four textbook families is still off
   by −1.3 days on a lognormal mixture.

## 1. Prototype findings (`.calib_tmp/inc382876/`, 2026-10-10)

`incmodel.py`: an exact midpoint-lattice likelihood (sub-day step 1/m; every incubation-CDF
argument falls on the same lattice, so F is evaluated once per call) with analytic gradients,
checked against finite differences. Discretisation error m = 4 vs m = 10: < 0.01 day.

Prototype sweep (`exp1.py`, 4 outbreak shapes × 4 families × 3 replicates, n = 1500, mixed
windows 1–14 days), mean error median / q95 in days:

| Estimator | grow (r = 0.22) | slowing | control (declining at T) | slow (r = 0.10) |
|---|---|---|---|---|
| truncation ignored | −0.7…−1.7 / −1.3…−3.3 | −0.4…−1.1 / −0.5…−2.8 | 0…−0.6 / −1.3…+0.8 | −0.3…−1.0 / −0.1…−2.0 |
| uniform in window + truncation (field default) | +0.6…+1.3 / +0.2…+10 | +0.3…+0.6 / −0.6…+6.5 | −0.3…+0.2 / −0.6…+2.5 | 0…+0.4 / −0.3…+3.2 |
| correct curve, lognormal | lognormal ok; gamma +1.4, Weibull +7.0, mixture −1.3 on q95 | similar | similar | similar |
| correct curve, best of 4 families | mixture −1.3 / −1.4 / −0.7 on q95 | | | |
| correct curve, flexible sieve | ±0.15 / ±0.4 | | (one replicate +5.5 on q95) | |

**Identifiability of the tail.** Under right truncation, incubation mass beyond T − e is invisible
for every infection at time e: moving mass from the bulk to the far tail changes numerator and
truncation normaliser by the same factor. When almost every infection is recent (sustained
growth), the far tail is free, and the flexible fit pushed ~5% of mass to 33–40 days (q95 off by
+5 to +16 days in individual replicates). Two design consequences:
- the instruction states a **maximum incubation period of 21 days** (the true distributions are
  conditioned on (0, 21]; the quantiles are those of the conditioned distribution);
- every line list has **at least ~8% of listed cases infected more than 21 days before T**
  (slow start then acceleration, sustained moderate growth, or growth then control), so the
  target q95 lies in the identified range. With the bound, the worst replicate went from
  +16.6 to +0.9 days.

## 2. Build v1 (2026-10-10)

- Generator `dev/task-382876/provenance/generate_data.py` (to be shipped as
  `tests/generate_data.py`): growth rate r(t) = sum of logistic steps; infections by inverse CDF
  on a 400k-point grid; incubation by inverse CDF of the conditioned distribution; onset day
  floor(e + s); keep onset ≤ T; random sample of n; window width W from the dataset's width
  distribution, offset uniform on 0..W−1 (coarsening at random), clipped to [0, onset]. Seeds
  382876101–103 (dev), 382876201–206 (hidden).
- Reference `tasks/task-382876/solution/estimate.py`: joint penalised likelihood of a flexible
  log-curve (piecewise linear, 5-day knots) and a 24-component lognormal-mixture sieve truncated
  at 21 days (third-difference penalty on the log-weights, so the default shape is lognormal);
  started from a lognormal fit. Seconds per line list.
- Verifier `tests/test_state.py` (hardened #381730 harness): keys exactly `median`, `q95`, JSON
  numbers, finite, 0 < median < q95; |Δmedian| ≤ TOL_MEDIAN, |Δq95| ≤ TOL_Q95 on all 6 hidden
  line lists (placeholders 0.30 / 1.20 until calibrated).
- Controls `dev/task-382876/evidence/controls.py`, calibration `calibrate.py`.

## 3. Calibration v1a → design v1b (2026-10-11)

**v1a** (hidden n = 1,200–2,800, windows with 7–30% of 1–2-day widths), 10 replicates per spec
(`.calib_tmp/inc382876/calibration_runs_v1a_10rep.jsonl`), tolerances 0.30 / 1.20: reference,
`sieve_coarse` and `hist_density` 100% joint; naive, uniform_window, uniform_sieve, exp_sieve,
spline_lognormal 0%; **spline_aic 70%, narrow_only 40%** (too weak). The reference's worst median
error (0.30, hidden_2) sat on the tolerance. In the real verifier image, `narrow_only` scored
reward 1 on the v1a data.

**v1b** (hidden only; dev line lists unchanged): hidden n = 3,000–4,500; window widths
`MIXED_H` / `WIDE_H` with 3–8% of 1–2-day windows (narrow-only escape starved); hidden_1 mixture
more separated ((0.82, 4.3, 0.30), (0.18, 9.5, 0.25)). 6 replicates: reference median SD
0.05–0.06 (max |err| 0.12), q95 SD 0.12–0.35 (max 0.59); at **0.25 / 1.00** every trap 0% joint,
the reference and both flexible variants 100%. Tolerances set to `TOL_MEDIAN = 0.25`,
`TOL_Q95 = 1.00`; calibration being extended to 20 replicates.

## 4. Blind trial 1 (quick, Opus 5.5 effort low) and an instruction defect it found

Sandbox `C:/Users/abdul/inc_trials/quick` (brief + dev data + isolated venv; 36 min, 12 tool
calls). Approach: joint penalised likelihood, log-B-spline incubation density on (0, 21],
B-spline epidemic curve, **per-window conditional likelihood** P(onset | window, onset ≤ T) with
the curve inside the window. On all cases it got outbreak_2 median 1.11; it noticed that 20–46%
of windows end on the onset day and concluded the windows were cut at onset, **contradicting the
brief's sentence "recording depends neither on ... nor on the incubation period"** (true for the
period of possible exposure, false for the recorded window, whose end is min(end, onset)). It then
fitted only windows ≤ 2 days (widening the cut when fewer than 300). No validation on simulated
data.

**Fix (statement, not data):** the facts now say the period of possible exposure is recorded
independently of the infection time and the incubation period and always contains the infection
time, and the recorded window is that period cut to start no earlier than day 0 and end no later
than the onset day. Under this statement the joint likelihood (reference) is exact; a per-window
conditional likelihood is not (the cut makes the window depend on the onset). The careful trial,
still running, received the erratum as a message from the author.

## 5. Blind trials 2–3 and verification of v1b (2026-10-11) — v1 is too easy

- Controls (19, real verifier image, Harbor reward emulation, v1b data): all as expected
  (`controls_v1b.log`): reference, `sieve_coarse`, `hist_density`, `lingering_process` = 1;
  every trap and exploit 0 (`narrow_only` 4/19 failed, `exp_sieve` and `spline_aic` 1/19).
- Calibration v1b, 20 replicates × 6 hidden specs (`calibration_runs.jsonl`,
  `calibration_table.md`): reference 100% joint (worst 0.19 / 0.92), `hist_density` 100%,
  `sieve_coarse` 95%, all seven traps 0%.
- Generator reproduces all hidden files and `ground_truth.json` byte for byte inside the verifier
  image (sha256 `48709c16…a135`).
- Harbor: `docker info` takes 23–28 s on this machine (15 Docker Desktop CLI plugins), beyond
  Harbor's 10-s preflight timeout ("Docker daemon is not running"). `harbor.sh` puts a wrapper
  on its own PATH that answers the bare preflight `docker info` with a daemon-socket ping.
- **Blind trials** (`dev/task-382876/evidence/blind_trials/blind_trials.md`): careful (high
  effort) **reward 1** (19/19); quick with the corrected brief (low effort, 9 min) **reward 1**
  (19/19). Only the first quick trial (old, defective brief) failed.

**Conclusion.** Under the stated facts the joint flexible likelihood is exact for every hidden
form, so hiding the curve and the family cannot bias it; frontier agents write it quickly. v1
would fail pass5. Prototype of one hardening lever (`.calib_tmp/inc382876/rep_proto.py`):
inclusion by *report* day ≤ T (delay mean 2–4 days) biases the onset-truncation reference by
−0.13 … −0.46 days on the median and −0.2 … −0.7 on q95. Redesign decision pending with the
author.

## 6. Hardening attempts after v1 (2026-10-11)

**Report-date truncation (author's first choice, prototyped only).** Inclusion by report day ≤ T
with onset-to-report delays (mean 2–7 days, changing over time). Ignoring it biases the v1
reference by −0.1 … −0.5 days (median), but modelling the delays as stationary leaves only
−0.1 … −0.2 (inside 0.25): the flexible epidemic curve absorbs a mis-specified reporting curve.
Not built (`.calib_tmp/inc382876/v2model.py`, `rep_proto.py`).

**v2: traveller design (author's choice).** Cases exported from a city X: stays [arrival,
departure] planned independently of the epidemic, infection at X's force of infection λ(t),
arrivals varying over time, a travel ban after day T_B, listed if onset ≤ T. The v1 joint model
(one curve for window weights and truncation) is biased +0.25 … +1.7 days, uniform-in-stay
+0.8 … +1.75; the per-stay conditional likelihood with flexible λ and density is correct.
Blind trial quick_v3 (Opus low, 7 min): wrote exactly the per-stay conditional likelihood;
reward 0 only through one near miss (hidden_3 median +0.27 vs 0.25), i.e. solved. The careful v2
trial was stopped once v3 superseded v2. Lesson: stating the mechanism precisely (required for
fairness) hands the agent the likelihood.

**Author's research conclusions (2026-10-11), adopted as design rules:**
1. A trap inside a fully stated model does not work: the agent simulates the instruction, checks
   its estimator and fixes the bias.
2. Difficulty survives only when the agent's own checks cannot see the error: hidden structure
   (its simulator encodes its own wrong guess), a misleading self-check, or beyond-simulation
   precision.
3. GPT stops early with a model that looks valid; Claude follows plausible defaults. Combine a
   long-diagnostic crux with a default-attractor crux.
4. Turing constraint: state the metric and the threshold, hide only the form of the structure.

**v3: hidden within-visit exposure profile.** A visitor's risk on a day = λ(t) × a relative risk
that depends only on the day's position in the visit (days since arrival, days until departure),
the same for all visitors of a line list; its form is not given. Hidden profiles: departure day
×6 (hidden_1), arrival day ×4 (hidden_2), both ×3 (hidden_3), departure ramp ×4/×2 (hidden_4),
arrival ×3/×2 (hidden_5), flat (hidden_6). Default attractor: risk ∝ λ only (the v2 reference and
the v2 blind trial). Long diagnostic: onsets sit at a fixed lag after departure (or arrival)
whatever the stay length. Prototype (`kappa.py`, n = 3500): flat risk +0.48 … +0.78 (departure
×6), −0.29 … −0.36 (arrival ×4), +0.26 … +0.38 (both ×3); learning arrival/departure-day factors
−0.09 … +0.22, factors recovered. Reference v3: four ridge-penalised log-factors (first two and
last two days), PEN_K = 0.5 (stronger ridge biased large factors: hidden_2 −0.33 at 8).

## 7. v3 results so far (2026-10-11)

- **Blind trial quick_v4 (Opus low, v3 brief):** kept the relative risk constant within stays
  (the default attractor), parametric families, quadratic log-λ; **reward 0, 4/19 failed**:
  median +1.00 (hidden_1, departure ×6), −0.44 (hidden_2), +0.36 (hidden_4), −0.30 (hidden_5).
- **Reference precision problem.** v3 calibration (3 replicates at n = 3,000–4,500): median SD
  0.12–0.24 on four sets (worst 0.40). At n = 10,000–12,000 with long stays: still SD 0.15–0.20
  on hidden_2/5/6; on hidden_6 (true profile flat) one replicate −0.31. Diagnosis
  (`diag6.py`): both optimisation stages converge; the four free factors improve the penalised
  log-likelihood by only ~4 over the true flat profile while the median moves 0.3 — a nearly flat
  ridge trading the position factors against the incubation location (weak identifiability).
- Short stays (1–3 days) anchor the incubation period; at 4–16% of listed cases (`shortmix.py`)
  the reference improves on the spike sets (≤ 0.09) but still drifts +0.23 on the flat set, and
  many short stays would open an unbiased "short stays only" escape.
- Speed: the reference groups identical (arrival, departure, onset) triples (10,000 cases →
  3,646 terms), identical estimates, ~2× faster.
- Decision pending: careful v3 blind trial. If it fails, finalise v3 with a median tolerance
  ≈ 0.45 and 2–3 strong departure-spike sets (flat risk +0.7 … +1.0 there); if it passes, v3
  cannot meet the both-models rule.

## 8. v3b: travel-day profiles, larger hidden sets, data-driven structure selection (2026-10-11)

- Careful v3 trial (Opus high, 6.9 h, 132 tool calls) modelled log r(k, m) = a(k) + b(m) with a
  roughness penalty and **explicitly rejected free arrival/departure-day jumps** after testing
  ~16 profile shapes of its own invention on its own simulator (principle 2: its simulator encoded
  its guess). It also found the identifiability limit itself (median RMSE ≈ 0.10 even with the
  true profile at n ≈ 4,000).
- Design: every dataset's profile is now travel-day only (arrival-day and/or departure-day
  factor; hidden_6 flat); hidden n = 10,000–12,000, all long stays (1–21 days).
- Reference: candidate structures none / travel days / first-two-and-last-two days, each fitted
  with the sieve, chosen by BIC on the unpenalised log-likelihood (parallel on Linux via fork).
  24 fits: correct structure chosen every time; median worst 0.15 (SD 0.03–0.06), q95 worst 0.42;
  39–118 s per set on the loaded Windows host.
- Final-data grades (official verifier, still at 0.25 / 1.00 in `test_state.py`): careful_v3
  **reward 0** (hidden_6 −0.263; others +0.14, −0.23, +0.09, +0.15, −0.02); quick_v4 **reward 0**
  (+0.98, −0.39, +0.55). Calibration of the tolerance running (10 replicates).

## 9. Final design (v3c) and the evidence that breaks careful agents (2026-10-11)

**Why the careful v3 program passes or fails.** Its smooth additive profile flattens sharp
travel-day effects. On 18 replicate sets (`.calib_tmp/inc382876/reps`, old profiles) it failed all
three replicates jointly at 0.20 but passed 2/3 at 0.25: the margin rested on hidden_4 (+0.21 …
+0.25). Stronger and mixed spikes amplify the flattening bias, while the parsimonious travel-day
model gains information. Pure arrival-day spikes are weakly identified for everyone (arrival-day
infection ≈ mid-stay infection with a shorter incubation; reference SD 0.12), so the hidden sets
use departure spikes, arrival dips and two-sided spikes instead.

**Final profiles:** dev outbreak_1 departure ×6, outbreak_2 arrival ×4, outbreak_3 both ×3;
hidden_1 departure ×8, hidden_2 arrival ×0.4 + departure ×4, hidden_3 both ×3, hidden_4 arrival
×0.5 + departure ×6, hidden_5 arrival ×2.5 + departure ×2, hidden_6 flat.

**Evidence so far (median errors, days):**
- Reference with BIC structure selection (sieve stage), 24 fits + 6 on hidden_2: the travel-day
  structure chosen every time on spike sets, none on the flat set; worst |error| 0.15
  (hidden_2 new: SD 0.06, worst 0.14).
- The careful v3 program on fresh replicates: hidden_4 +0.23 / +0.27 / +0.26, hidden_2
  (old arrival ×5) −0.24 / −0.22, hidden_2 (new) +0.28 / +0.23 → **0/3 joint at 0.20**.
- `TOL_MEDIAN` provisionally 0.20 (reference worst ≈ 0.75 × TOL); `TOL_Q95` 1.00.

**Running:** calibration A (reference, `sieve_coarse`, `hist_density`; 10 replicates), all
controls in the real verifier on the final data, final blind trials (quick_v5 low, careful_v4
high; brief `brief_v4.md`: 10,000–12,000 cases, 0.20 / 1.00).

## 10. Final hardening attempt, verification and status (2026-10-12)

**Careful v4 trial (final design, Opus high, ~4.5 h):** diagnosed the travel-day structure from
the dev data (arrival/departure-day factors with a likelihood-based selection, parametric
families with a log-spline fallback) and was as accurate as the reference on five sets; reward 0
only through −0.397 on the flat hidden_6 (on three fresh hidden_6 replicates +0.03 … +0.04).

**Extra layer tried and rejected (author asked to harden once more):** spikes on other visit days
(third day after arrival, two days before departure). The careful v4 program failed them badly
(+0.68 … +0.82, −0.21 … −1.20), but the reference's forward search over ten positions could not
identify them reliably either (day k ≈ day k−1 with a 1-day-longer incubation): not fairly
identifiable, reverted. The first forward search also exposed that scoring candidates with the
incubation density held fixed picks wrong positions (the density had compensated for the missing
factor); re-optimising the density per candidate fixed that, but the identifiability limit stands.

**Final verification (v3c, tolerances 0.20 / 0.45):**
- Calibration (`calibration_runs.jsonl`, `calibration_traps.jsonl`, `calibration_table.md`):
  reference, coarse-sieve and histogram variants 100% joint over 10 replicates (reference worst
  0.162 / 0.355); every trap 0/4 joint. Tolerance rule: smallest multiple of 0.05 ≥ 1.2 × the
  reference's worst error (0.195 → 0.20, 0.426 → 0.45).
- Reference on the actual hidden files: worst |median| 0.128, worst |q95| 0.078; BIC chose the
  travel-day structure on the five spike sets and none on hidden_6.
- Controls: all 23 as expected; `smooth_profile` and `three_positions` reclassified to expected 0
  (they fail every replicate). The controls engine now merges identical cases (the histogram
  variant had timed out on the 12,000-case sets).
- Harbor oracle ×5 = 5/5 (job 2026-10-12__03-49-21, verifier 134–177 s), nop = 0 (job
  2026-10-12__04-06-18); generator reproduces hidden data and truth byte for byte (sha256
  48709c16…a135); offline build clean, `solve.sh` 23 s with no network.
- README, `solution/evidence/` (7 files) and `tests/generate_data.py` updated; `task.toml`
  description, keywords and expert time (8 h) updated.

**Open (author):** write `tasks/task-382876/instruction.md` from
`docs/task-382876/instruction-facts-checklist.md` (tolerances 0.20 / 0.45; do not state CPUs or
memory), then run `python tools/make_upload.py 382876` and upload. **pass5 risk:** a careful agent
that diagnoses the travel-day structure can solve the task; the quick agents and one careful agent
fail through the hidden structure.

## 11. Auto review (tests — Correctness, Coverage and Determinism): FAIL → fixed (2026-10-12)

Finding: "Contract before correctness: FAIL — test_median and test_q95 call _values, which checks
presence and numeric types but not exact keys, positivity, or median < q95." All other sub-checks
(independent source, held-out inputs, coverage and docstrings, runtime gate, determinism, threshold
rationale, outcome-only grading) passed.

Fix (`tests/test_state.py`): one function `_contract()` performs the whole contract in order
(output present, JSON object, exactly the keys median and q95, JSON numbers checked before any
conversion, finite, median > 0, q95 > median) and returns the values; `test_output_contract` is
that function, and `test_median` / `test_q95` call it before comparing. Unit-tested in the verifier
image: a correct output passes all three tests; an extra key, a numeric string, a boolean, q95 below
the median, a negative median, NaN and no output each fail all three. README Verification updated;
lesson added to `docs/REVIEW_CHECKS.md` C2.4. Controls and Harbor re-run on the fixed verifier.

## 12. Post-eval Task Clarity FAIL (4.5) and L2 review #459298 REJECTED (2026-10-17)

### 12.1 Post-eval auto review (after pass5: both GPT-6 max and Opus 5.5 low scored 0): Task Clarity FAIL

Every sub-check passed except **Identifiability**: with constant force and constant visit risk,
infection is uniform within a day, so day-level data see the incubation density only through its
daily-onset probabilities; a density concentrated near 5.5 d and one split 51 % / 49 % near 5.05 /
5.97 d give identical line lists, medians 0.45 d apart. The author's trainer comment (published
analyses assume day-scale smoothness; hidden truths are smooth; three estimators agree) did not
change the verdict: **the reviewer judges the agent-visible class, not the hidden data.**

Own attack of the stated class (REVIEW_CHECKS D1) found two more exact counterexamples:
- relative risk 0 on the arrival day vs 0 on the departure day, incubation one day longer, force
  shifted a day: identical data, quantiles 1.0 d apart;
- arrival/departure factors (1/3, 2/3) vs (2/3, 1/3) with the incubation shifted ~1/3 d: identical
  for every visit of 2+ days (max probability difference 1e-5), medians 0.34 d apart; only one-day
  visits separate them (18–233 per hidden list).

Fix (author's decision): three facts added to `instruction.md` (**minimal factual edits by Claude,
disclose in the AI-assistance statement**):
1. "It is never less than one twentieth of its largest value." (relative risk; hidden min 1/15)
2. "Its density $ f(x) $, in units of per day for an incubation period of $ x $ days, is unimodal,
   satisfies $ |f'(x)| \le 0.3 $ for $ 0 < x < 21 $, and satisfies $ |f''(x)| \le 0.4 $ for
   $ 1 \le x \le 20 $." (hidden: all unimodal, max slope 0.189, max curvature 0.218 on days 1–20;
   Weibull shape < 3 has unbounded curvature at 0, hence the range)

Identification argument (README Identifiability): the floor makes one-day visitors infectable, and
their onset offsets have the daily-onset law g whatever force and risk → g identified in the
population (this separates both risk counterexamples); densities with equal g differ by period-1-day
oscillations, bounded by the restrictions. Exact MILP worst case (`dev/task-382876/evidence/
identifiability.py`, unimodality via binary side-of-peak indicators, 0.1-d grid): no restriction
2 d (search cap); unimodal + slope only 0.238 / 0.512 d (FAILS); **all three: median 0.168 d (tol
0.20), q95 0.367 d (tol 0.45); medians below 2 d: 0.145 d** (`edge_check.py`). Residual risk
(author accepted): the (1/3, 2/3) swap is separated only by one-day visits, i.e. weakly at the
hidden sample sizes; it is identified in the population, which is the reviewer's stated standard.

### 12.2 L2 review #459298 (Saurabh, score 2): REJECTED

Same defect list as #381730 (L2 #459733) the same day: the zip predated the rules learned on
#381775/#381730 and was never re-checked.

| # | Finding | Fix |
|---|---|---|
| QD 1 | Isolation: pipes (`capture_output=True`); exit code never checked | `_run`/`_stop`/`_purge_runner_state` ported from #381730: `Popen(start_new_session)`, stdin/stdout `/dev/null`, stderr to a root-only file, `os.killpg` + kill all runner processes, output used only on exit 0 |
| QD 2 | Execution contract 5/7: "nothing is retained between runs" false (fixed `/tmp` paths survive; workdir left on timeout/no-output paths) | One outer `finally` deletes every runner-owned file anywhere and its SysV IPC objects (as the runner), before and after each run; runner uid 59999, no home. **Instruction (minimal factual edit by Claude, disclose):** "The Numba cache starts empty, and nothing is retained between runs." → "...2 CPUs and 4096 MB of memory, ... The Numba cache starts empty. After each run, all of its processes are stopped and every file it created, in the working directory, in `/tmp` or anywhere else, is deleted before the next run. A run counts only if the program exits with status 0." (CPUs/memory were also missing) |
| SV 1 | `.md` in `solution/evidence/` | shipped as `.txt` |
| SV 2–4 | `pip install -r ... &&`; pytest pins only in requirements | one `RUN pip install` of exact pins per line, `requirements.txt` removed; `RUN pip install pytest==8.4.1 pytest-json-ctrf==0.3.5` |
| SV 5–6 | `$LOGS` in test.sh literals | literal `/logs/verifier/...` (same file as #381730) |

Evidence: `isolation_check.py` in the verifier image, all five exit paths (ok, crash, no output,
invalid JSON, timeout) leave 0 live runner processes, 0 runner files, 0 IPC objects; only exit 0
yields output (`logs/isolation_check.log`). Controls 25/25 as expected incl. new `state_carry` (1)
and `crash_after_output` (0) (`logs/controls_review459298.log`). Harbor oracle ×5 / nop and the
generator reproduction check re-run (`logs/harbor_review459298.log`).

Prevention: `tools/make_upload.py --check all` audits every task without writing a zip; CLAUDE.md,
REVIEW_CHECKS (step zero + D1 shift attack), memory. **Still exposed on 2026-10-17: #381775 and
#390027 (no process-group kill / purge)** — port before any re-upload.

### 12.3 Script validation run #90721 and auto review 4.6 (2026-10-17)

- **Script validation** rejected the old-structure `task.toml` ("this gate accepts only the new
  structure"), although the PM note said in-progress tasks could keep it. Migrated to the schema
  1.4 template (`turing/incubation-period-truncated-linelist`; `[metadata]` exactly domain,
  category = statistics, subcategory, reward_type, source, public_overlap; `version`; the four
  `network_mode`s; old personal/metadata keys dropped). Harbor oracle ×1 = 1 and nop = 0 with the
  new file. `make_upload.py` now refuses the old structure for every task.
- **Auto review 4.6**: all dimensions passed except **Execution contract checks 4 and 7**: the
  instruction stated 2 CPUs and 4096 MB but not `[verifier.environment] storage_mb = 10240`.
  **Instruction (minimal factual edit by Claude, disclose):** "2 CPUs and 4096 MB of memory" →
  "2 CPUs, 4096 MB of memory and 10240 MB of disk storage". `make_upload.py` now checks every key of
  `[verifier.environment]` (verified: it refuses the uploaded wording and passes the fix).

### 12.4 L2 review (Saurabh, score 2, 2026-10-20): REJECTED again

| # | Finding | Root cause | Fix |
|---|---|---|---|
| QD 1 | Similarity: "similarity_check.py timed out after 180 seconds without producing a report" | Platform tool timeout (hard gate official-repository-search-completed); nothing in the task (other zips of the same size passed Similarity) | None in the task; report it and ask for a re-run with the re-upload |
| QD 2 | Coverage boundary: `{"median":5,"q95":10,"q95":10}` passes the two-key contract (reviewer cites `test_state.py:254,314`) | The uploaded zip (built 2026-10-17 09:42) predates the duplicate-key fix (commit 8eed4a7, 2026-10-18), which reached the folder but whose commit rebuilt only the 382838/392870/392871 zips. `make_upload.py --check` reported only the first refusal per task, so the remaining defects stayed hidden and nothing flagged the old zip | Folder: `_no_duplicate_keys` hook (already there) + explicit `test_duplicate_keys_rejected` with the reviewer's example + control `duplicate_key` (expected 0). Process: `make_upload.py` lists every refusal and `--check` prints ZIP STALE (CLAUDE.md, REVIEW_CHECKS step zero) |

Full re-audit with the new all-refusals checker found 6 more open problems on 382876 (rules learned on other
tasks after 2026-10-17). Fixed in the folder:
- verifier ported from #393445: seccomp no-network filter + `test_graded_offline`, `ALLOWLIST_GUARD` +
  `test_package_allowlist`, `parse_float=decimal.Decimal`, `--data-dir` outside the working directory;
  controls `unlisted_package`/`direct_dependency`/`needs_network` (0), `empty_workdir` (1) added to
  `run_controls.py` (**not yet run**: another session's controls occupied Docker);
- **instruction.md, three minimal factual edits by Claude (disclose in the AI-assistance statement):**
  1. "Infection risk was low, and ..." -> "A visitor's probability of infection is proportional to their total
     risk over the visit, and ..." (generator: `infected = rng.random() < mass * scale`, exact);
  2. "Its log-growth rate stays approximately between $ -0.1 $ and $ +0.3 $ per day and changes by no more than
     approximately $ 0.15 $ per day over any seven-day period." -> "Its log-growth rate $ r(t) $ stays between
     $ -0.1 $ and $ +0.3 $ per day, and $ |r(t) - r(s)| \le 0.15 $ whenever $ |t - s| \le 7 $ days."
     (`solution/evidence/growth_bounds.txt`: all files -0.045..+0.300 (max 0.29998), 7-day change <= 0.142);
  3. added after "The Numba cache starts empty.": "During grading, creating any socket other than a local
     `AF_UNIX` or `AF_NETLINK` socket fails with a permission error, and so do `io_uring` and 32-bit system calls."

**Still refused (science, needs the author's decision):**
- **Finite-sample identifiability FAILS** (`dev/task-382876/evidence/logs/profile_quantiles_span2.log`,
  `profile_quantiles_382876.py`): with only the four position factors free (arrival day, 2nd day, departure
  day, day before departure; a small subset of the stated class) and no BIC, 5 of 6 hidden files have a
  boundary within 3.0 units (worst +0.13 on hidden_2 median); the free fit on hidden_6 misses the median by
  -0.365 d (tolerance 0.20). The reference passes only through BIC selection, which the #392871 rule forbids.
  A reviewer applying the #392871 Test Accuracy standard rejects this. Fix = more informative DATA (v4), then
  recalibration, controls, Harbor.
- README controls table lacks a structurally independent correct method (C2.3a).

## 13. v4 (2026-10-20/21): identifiable redesign — passes every check, but a quick Opus agent SOLVES it

Author's request: rebuild the data properly so the task passes every check (profile-likelihood rule of #392871).
- **Class stated** (instruction, Claude's minimal factual edit, to disclose): relative risk = arrival factor
  (days 0-5 since arrival) x departure factor (days 0-5 until departure), 1 from day 6 on, floor 1/20 (wording
  of #382838). Reference: `SPAN = 6`, all 12 factors free, no BIC (`provenance/estimate_v3c.py.bak` = old).
- **Hidden data v4** (`provenance/generate_data.py`, old in `generate_data_v3c.py.bak`): 22,000-24,000 cases
  (instruction updated), stay mixes SHORTER/VSHORT (1,075-7,215 one-day stays), multi-day factor profiles
  (hidden_6 uses days 0-5), hidden_5 slow component shortened (q95 13.38 -> 11.23). Dev data unchanged.
  Screening: `evidence/v4/screen.py`, candidates a-d (`candidates.py`): at 12,000 cases the median's SE ~0.075
  made a 0.20 tolerance fail the 3-unit test on noise; 24k cases fixed it.
- **Calibration** (`calibration_runs_v4_final.jsonl`, 30 fits): reference worst 0.107 / 0.167, independent
  hist_density 0.126 / 0.252, sieve_coarse 0.103 / 0.252. Tolerances by rule 0.25 / 0.55 (q95 0.45 raised to
  0.55 by the profile criterion on hidden_6). Profile check ALL FILES PASS at 0.25/0.55, min margin 4.17
  (`solution/evidence/profile_quantiles.txt`). Restrictions ALL PASS. Verifier/instruction updated.
- **Controls lane A** (real verifier): oracle 1, nop 0, hist_density 1 (rest running).
- **Blind trial v4quick (Opus, effort low, 44 min): REWARD 1** (22/22 tests; `blind_trials/v4quick/`).
  Its method = the reference method (per-visit conditional likelihood, free daily force of infection, free 6+6
  factors, piecewise-linear density). Careful trial stopped (moot). Lesson (HARDENING principle 1 again):
  once the class is stated and the data identify it, the task is a fully stated model, which design 2 already
  showed a quick agent solves. Identifiability (stated class + informative data) and the v3c difficulty
  (hidden form) cannot coexist in this data family. **v4 must not be uploaded as is: it would fail pass5.**
- Controls lane A (real verifier, v4 data; `logs/controls_v4_A.log`, `control_results_v4_A.json`): 19/19 as
  expected (oracle, hist_density, sieve_coarse 1; nop 0; duplicate_key, extra_key, string_numbers,
  crash_after_output, unlisted_package, direct_dependency, needs_network 0; reward/answer-key exploits 0;
  empty_workdir, lingering_process, state_carry 1). The verifier fixes of §12.4 work.

### 13.1 Decision (author, 2026-10-21): design RETIRED

This exported-case incubation design is not uploaded again: v3c is rejected by the identifiability rules, v4 is
solved by a quick agent (pass5 would fail), and a further crux would make it a near-duplicate of #382838.
`tasks/task-382876/` holds the v4 state for reference only. **Do not upload `uploads/task-382876.zip` (the stale
2026-10-17 v3c build) or rebuild a zip from this folder.** The slot is free for a new design.
What stays valid for every task: the §12.4 prevention fixes (`make_upload.py` lists every refusal and flags ZIP
STALE; the ported verifier; the similarity-timeout note).

## 14. Re-upload of v3c + review fixes (author's choice 2026-10-21) — PAUSED, resume point

Author chose "old version + fixes": v3c data/reference (byte-identical to HEAD, restored from
`provenance/*_v3c.py.bak`; v4 archived in `provenance/v4_retired/`), every verifier fix of §12.4, tolerances
0.20/0.45, instruction = v3c + three minimal factual edits by Claude (to disclose): (1) "Infection risk was low"
-> "A visitor's probability of infection is proportional to their total risk over the visit"; (2) growth-rate
sentence with exact bounds; (3) the socket/io_uring/32-bit sentence. README Verification updated (offline
filter, allowlist, data dir, duplicate keys, 22 tests). Controls restored from HEAD + duplicate_key,
unlisted_package, direct_dependency, empty_workdir, needs_network, cached answers (`oracle_answers.json`,
recomputed on v3c: reference errors <= 0.128 / 0.078).

**Paused 2026-10-21 ~06:00 at the author's request; nothing finished in the control lane (oracle was running);
lane stopped cleanly (stop_controls.sh). Resume steps:**
1. In WSL: `cd .../dev/task-382876/evidence && CTRL_OUT=control_results_fix.json bash lane.sh oracle nop
   sieve_coarse hist_density duplicate_key extra_key string_numbers crash_after_output fixed_answer read_truth
   symlink_truth write_reward reward_daemon unlisted_package direct_dependency empty_workdir needs_network
   lingering_process state_carry > logs/controls_fix.log` (expected: positives/isolation 1, rest 0).
2. Trap controls keep their 2026-10-17 grades (`control_results_v3c.json`): the stricter verifier can only fail more.
3. README controls table: label hist_density "structurally independent correct method (separately written
   likelihood engine, smoothed-histogram density, BIC selection)", add the 5 new rows, counts of 22, runs date.
4. Harbor oracle x2 + nop (`harbor.sh`, -k 2), regen check (`regen.sh`).
5. `python tools/make_upload.py 382876 --waive-profile` (author-approved exception: profile rule), then
   `--check 382876` (no REFUSED, no ZIP STALE).

### 14.1 Completed 2026-10-21 — `uploads/task-382876.zip` built (46 files, 0.29 MB)

- Controls (3 parallel lanes, final verifier): 19 re-graded, all as expected (oracle, hist_density [labelled
  structurally independent: separately written engine], sieve_coarse, isolation probes, empty_workdir 1;
  duplicate_key, extra_key, string_numbers, crash_after_output, unlisted_package, direct_dependency,
  needs_network, fixed_answer, answer-key and reward exploits 0; no reward.json left). 11 trap controls keep
  their 2026-10-17 grades (`merge_fix.py`). Harbor oracle x2 = 1/1, nop = 0 (`logs/harbor_fix.log`); regen
  byte-identical (sha256 48709c16…a135); isolation check ALL PASS on the new verifier.
- New make_upload rules from #393540 (Evaluation framing / output contract 10 / socket naming) applied to the
  instruction: Claude's minimal rewrites, mirroring #393540's accepted sentences (pre-edit copy:
  `provenance/instruction_before_framing.md`).
- Built with `--waive-profile` (author's decision): the finite-sample profile rule of #392871 is NOT met on v3c
  (5 of 6 files, §12.4); a Test Accuracy reviewer may flag it.
- **Instruction edits by Claude to disclose:** (1) "Infection risk was low" -> proportional-probability
  sentence; (2) exact growth-rate bounds; (3) socket()/EACCES/io_uring_setup()/32-bit sentence; (4) "The grader
  uses six hidden line lists ... Each hidden list" -> "The program must handle six additional line lists ...
  Each additional list"; (5) run-limits sentence reframed ("Each run, one per additional line list, must finish
  within 600 seconds wall-clock using at most ..."); (6) "A run counts only if the program exits with status 0"
  -> "The program must exit with status 0 on each run" (+ "read-only during each run"); (7) package sentence
  ("Use only ... not be available in these runs"); (8) accuracy paragraph -> "`median` and `q95` must be accurate
  ... Absolute error must not exceed 0.20 days for `median` and 0.45 days for `q95`. Every additional line list
  must satisfy every listed bound; satisfying only some bounds is insufficient."

### 14.2 Platform oracleValidation run #118782 (2026-10-21 09:02): "oracle trial 6839995__task__YEPBNi5 is marked invalid" — PLATFORM issue
Oracle Check itself COMPLETED (9 min 20 s); every graded oracle trial passed 22/22 (58hD4Hy, smRghT5); the
failing attempts show "No check summary available" (no test report produced = infrastructure, not a task
failure: a task defect would show failed tests). Our side re-checked: zip has LF scripts, same file modes as the
previous accepted zip; Harbor on the EXACT unzipped upload: oracle 1.0 (0 exceptions, 5 min 42 s), nop 0.0
(`logs/harbor_zip.log`). Action: rerun Oracle Check, no task change.

## 15. L2 review 485244 (2026-10-22, rejected, score 2) — v1.1.0: stated relative-risk class narrowed

**What the reviewer meant.** Two QD failures. (1) Tests, Check 2, input domain: the instruction left the within-visit
relative-risk function free ("determined solely by the day's position ... its form is unknown"), but every
generated set varies only the arrival-day and/or departure-day factor and the reference represents only the
first two / last two days, so the verifier never tests a conforming interior-day effect (a solver hard-coding
unit risk on interior days could score 1). (2) Output contract check 10: variant 3 ("Every additional line list
must satisfy every listed bound; satisfying only some bounds is insufficient.") does not name the binary result.
The two earlier reviews' findings (459298 isolation/reset/script validation; 476213 duplicate keys, similarity
timeout) are not repeated: still fixed (make_upload `--check` clean on them; controls below).

**Option tried and rejected: keep the free class and add interior-day effects to the hidden data.** Prototype
(`dev/task-382876/evidence/v5/`: `gen5.py` smooth since/until log-linear profiles, `est5.py` reference + smooth
profile candidates, `try_interior.py`, `try1.log`, `dbg.py`). Ramp x3 over the first week (I1): old reference
+0.52 / +0.26, extended reference +0.52 / +0.09; on I1 rep 0 the true-profile fit (-0.02) and the day-0/1-dip fit
(+0.52) differ by 2.3 BIC units, so the data cannot separate them. Mid-visit peak (I3): +0.28 on rep 1 for both.
Decline (I2): harmless (-0.09, -0.02). Same conclusion as the interior spikes of §10: interior-day effects trade off
against the incubation length and are not estimable within 0.20 d at 10-12k cases.

**Fix chosen by the author (2026-10-22): state exactly the generated class.**
- instruction.md (Claude's minimal factual edits, to disclose): (a) relative-risk sentences -> "multiplied by a
  relative risk for that day. The relative risk is 1 on every day of the visit except the arrival day and the
  departure day, which each have their own unknown relative risk, possibly equal to 1; on a one-day visit, the
  day's relative risk is the product of the two. These two values are shared by all visitors in a given line list.
  The relative risk is never less than one twentieth of its largest value."; (b) "relative-risk functions" ->
  "arrival-day and departure-day relative risks"; (c) binary sentence -> variant 9 "The task is solved only if every
  listed bound holds on each of the six additional line lists." (make_upload's v9 regex now accepts "line lists").
- Generator: exposure factors are scalars (`arrival`, `departure`), `exposure_factor`/`max_factor` rewritten;
  regenerates all 9 data files and `ground_truth.json` byte for byte (sha256 48709c16...a135).
- Reference: candidates none / arrival+departure factors (the first-two/last-two structure dropped). Estimates
  bit-identical on the 6 hidden files and on all 60 calibration fits (`logs/recheck_ref_v110.jsonl`; BIC never chose
  the dropped structure), so calibration and tolerances 0.20 / 0.45 stand (worst 0.162 / 0.355).
- Verifier: root-only reward dir ported from #393490 (test.sh chmod 0700 + runner kill + 0755 reopen;
  `_lock_reward_dir` asserts 0700/root). Test docstring names the class.
- task.toml: description, keyword `travel-day-risk`, version 1.1.0. README: Difficulty layer 3, reference, reward
  path, history paragraph, blind-trial caveat (trials ran on the pre-1.1.0 statement).
- Identifiability Part 1 re-run with the new floor code: ALL CHECKS PASS (same numbers).

**Known residual risks (told to the author):** (1) the form is now stated, so the hidden-structure crux is gone;
if the platform re-runs pass5 on resubmission, models are more likely to solve it. (2) hidden_6 (no travel-day
effect): fitting both factors free gives median -0.332 (tol 0.20); the reference passes through BIC choosing
"none" (the waived profile rule; `v5/travel_only.py`). (3) No hidden set has a departure-day factor below 1.

### 15.1 Difficulty check of v1.1.0 without model trials (2026-10-22) and final zip
Author: platform re-runs everything on resubmission (pass5 included). Saved blind-trial programs re-graded unchanged by
the v1.1.0 verifier (`v5/grade_agents.sh`, `logs/agents_v110_*.log`, shipped `agent_programs_v110.txt`): all four
reward 0. v4quick (solved the stated v4) misses hidden_2 +0.415, hidden_4 +0.254, hidden_6 -0.325; careful_v4
(diagnosed travel-day effects) misses hidden_6 -0.397 (same as on v1.0); careful_v3 and quick_v5 fail several sets.
Remaining opening: a model that fits both factors AND tests whether they are needed (as the reference's BIC does).
Instruction edit (author-approved): "possibly equal to 1" removed (hinted at that step; "unknown" already includes 1).
Zip rebuilt: `uploads/task-382876.zip` (47 files), `--waive-profile`; `--check` shows only the waived profile item.
**Instruction edits by Claude in v1.1.0 to disclose:** (a) relative-risk sentences (final text: "multiplied by a
relative risk for that day. The relative risk is 1 on every day of the visit except the arrival day and the departure
day, which each have their own unknown relative risk; on a one-day visit, the day's relative risk is the product of the
two. These two values are shared by all visitors in a given line list. The relative risk is never less than one
twentieth of its largest value."); (b) "relative-risk functions" -> "arrival-day and departure-day relative risks";
(c) binary sentence variant 9. After upload: `python tools/make_upload.py --mark-uploaded 382876`.
