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
