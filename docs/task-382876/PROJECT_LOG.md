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
