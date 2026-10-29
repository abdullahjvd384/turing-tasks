# traced-outbreak-reproduction-number

Line lists of detected cases of an outbreak in three age groups (onset time to the hour, age group), with the
published daily travel volume. Infections form a three-type branching process with a known gamma serial interval;
infections acquired abroad arrive at a rate proportional to the travel volume times a hidden factor of unknown form and
time scale, and the line list does not say which cases were infected abroad; contact tracing finds the infections
caused by detected cases far more often than other infections; undetected infections still transmit. The program must
estimate the reproduction number, the spectral radius of the age-structured transmission matrix, on five hidden
outbreaks. Version 2: version 1 (importations flagged, no travel data) was solved by both roster models.

## Difficulty

Two features of real surveillance data interact.

1. **Detection depends on the infection tree.** The infections caused by a detected case are found with probability
   `pi_trace + (1 - pi_trace) pi_symptom` (0.68 to 0.88 here), every other infection with `pi_symptom` (0.20 to 0.35).
   The complete process is a six-type linear Hawkes process over (age group, detected) with matrix `B = kron(D, A)`;
   the detected cases are one block of it. Fits that ignore this read tracing clusters as transmission.
2. **Importations are unrecorded and bursty.** They arrive at rate `mu_i V(t) eta(t)`: `V` is published, `mu` is unknown,
   and `eta` (mean 1, shared by the age groups, independent of everything else) is hidden, with no form and no time
   scale given; in the data it moves within days (groups of infected travellers arriving together). The natural
   estimator, a conditional intensity in the observed history, is then **endogenous**: past cases carry `eta`, `eta`
   drives the next importations, so importation bursts are read as transmission. A flexible importation factor
   (spline, kernel smoother) cannot help, because a factor that moves within days cannot be separated in time from
   transmission that acts within days; only the cross-group structure separates them (one `eta` for three groups).

Version 1 had flagged importations: the exact first-moment conditional intensity of the thinned six-type process,
fitted by Poisson quasi-likelihood, solved it (both roster models, errors at most 0.044). In version 2 that method is a
failing control, and so is every generic attack measured (hidden sets, table below):

- **The version-1 winning method** with the travel volume (`conditional_intensity`): errors +0.045, +0.087, +0.089, +0.039, +0.189 on the five hidden outbreaks (three outside the tolerance).
- **The same with a flexible importation factor** (`conditional_spline_7`, `conditional_spline_30`): not measured on the shipped files (runs did not finish before the build).
- **Pooled smoother**, a Hawkes fit with a Gaussian-smoothed importation factor at five bandwidths
  (`smoother_<w>d`, 3 to 60 days): 1 day: -0.012, -0.133, +0.045, -0.152, -0.129; 3 days: +0.044, +0.005, +0.112, +0.009, +0.041; 7 days: +0.059, +0.026, +0.116, +0.027, +0.058; 15 days: +0.090 on hidden_1 (other widths and files not finished before the build).
- **Plain Hawkes fits** without tracing (`naive_hawkes`, `travel_hawkes`): `naive_hawkes` +0.121 to +0.376, `travel_hawkes` +0.093 to +0.215 on every hidden outbreak.
- **The reference with tracing ignored** (`tracing_ignored`): +0.085, +0.094, +0.162 on hidden_1 to hidden_3 (hidden_4 and hidden_5 not finished before the build).
- **The reference with the importation noise ignored** (`eta_ignored`): not measured on the shipped files (runs did not finish before the build).

The correct treatment uses only what is exact for every `eta` in the stated class: the response of the detected counts
to the travel series and the second-order structure of the six-type process, with the importation noise integrated out
as a free, rank-one spectral term. An agent's own simulation encodes its own guess of `eta` (usually a slow level), and
under a slow level the history-conditioned and smoothed fits look correct, so its checks do not reveal the error. An
expert needs one to two days. Difficulty against the roster models is unverified for version 2 (no trials were run).

## Reference solution

`solution/estimate.py` (numpy, scipy): complex-Gaussian Whittle likelihood of the daily detected counts by age group
given the travel series. Mean: `E d_Y(w) = T(w) mu d_V(w)`, `T` the detected response of the six-type process to one
importation (with tracing); covariance: the six-type cluster spectrum `H diag(lambda) H^*` (detected rows) plus the
importation noise `T mu mu^T T^* S_e(w)`, `S_e` free on ten log-spaced frequency bands (no form or time scale of `eta`);
the lagged parts are corrected for daily binning. A Poisson-scale penalty ties the model's mean detected rates to the
observed ones. Four L-BFGS starts in two processes; the best likelihood wins. 613 to 1453 s per hidden outbreak on a 4-core laptop with two fits running at once.

## Verification

The verifier runs `/root/estimator/estimate.py` on five hidden outbreaks (root-only; 17,826 to 26,582 detected cases, R 0.45 to 0.75) as an unprivileged
user (uid 59999) with the limits stated in the instruction (1800 s, 2 CPUs, 4096 MB, 10240 MB of disk). Isolation is
the repository's current verifier: seccomp no-network filter (`test_graded_offline`), package allowlist
(`test_package_allowlist`), no pipes, output used only on exit status 0, every runner process, runner-owned file and IPC
object removed before and after each run, a root-only reward directory while submitted code can run. `_contract`
checks exactly the key `reproduction_number` (once), a finite, strictly positive JSON number on the exact written literal
(`decimal.Decimal`: strings, booleans, `-0.0` rejected). Then `|estimate - truth| <= 0.080` (`TOL_R`) on each
outbreak. The reward is 1 only if all checks pass.

**Source of the expected values.** `tests/generate_data.py` (seeded, shipped) simulates every outbreak generation by
generation from its specification; the truth is the spectral radius of the matrix the outbreak was simulated from,
known by construction (nothing is estimated). The verifier image regenerates every dataset and the truth byte for byte
(the image check was not re-run for version 2).

**Tolerances.** `TOL_R = 0.080` (absolute). Rule: 1.25 times the largest absolute error of the reference over 20 fits on fresh realisations (four per hidden specification), 0.0631 (hidden_3, realisation k = 2), rounded up to a multiple of 0.005: 1.25 x 0.0631 = 0.0789 -> 0.080; the comparator's errors on the shipped files are at most 0.040 (`solution/evidence/calibration_table.txt`).

**Identifiability.** The stated class: three age groups; transmission `A[i][j] g(s)` with `g` the gamma density
(shape 3, mean 6 days) and R between 0.4 and 0.8; importations `mu_i V(t) eta(t)` with `V` given, `mu_i > 0` unknown and
`eta` positive, shared by the groups, mean 1, standard deviation at most 0.9, independent of `V`, transmission and
detection (generated: law standard deviation 0.66 to 0.80, realised standard deviation 0.58 to 0.85, `solution/evidence/facts.txt`); detection by tracing (`pi_trace`) and by symptoms
(`pi_symptom`), both given. Argument: because `eta` has mean 1 and is independent of `V` and of the epidemic, the
expected detected counts given `V` are `T_A * (mu V)` for every member of the class, and `V` varies at weekly, holiday
and seasonal frequencies, where `T_A` takes different values (the importation itself at lag 0, its traced and untraced
descendants at lags of one or more serial intervals), so the shape of the response determines `A` up to the scale of
`mu`, and the level of the response fixes that scale; the second-order structure adds the cluster spectrum, which the
importation noise cannot imitate because it is rank one across the three groups. R is a continuous function of `A`.
Attainability on every hidden outbreak: the two correct methods, which share no estimation code (frequency-domain
likelihood with a free importation-noise spectrum vs time-domain Kalman quasi-likelihood with the serial interval as
three exponential stages and the importation factor as a latent AR(1) state), land
within the tolerance on all five, and the calibration over fresh realisations of every hidden specification bounds the
sampling spread (`calibration_table.txt`).

**Controls** (science controls computed once outside the verifier by `solution/evidence/science_controls.py` and
`comparator.py` through `run_method.py`, see the note under the table):

Measured outside the verifier image with `run_method.py` (errors against the truth on hidden_1 to hidden_5; Reward is the test's rule, every `|estimate - truth| <= 0.080`, applied to the stored outputs outside the image):

| Method | hidden_1 | hidden_2 | hidden_3 | hidden_4 | hidden_5 | Expected | Reward |
|---|---|---|---|---|---|---|---|
| reference (k = 0 calibration) | -0.022 | -0.000 | +0.021 | +0.007 | +0.021 | 1 | 1 |
| `comparator` (structurally independent correct method) | -0.024 | +0.035 | +0.030 | -0.031 | +0.040 | 1 | 1 |
| `conditional_intensity` | +0.045 | +0.087 | +0.089 | +0.039 | +0.189 | 0 | 0 |
| `naive_hawkes` | +0.376 | +0.159 | +0.256 | +0.121 | +0.372 | 0 | 0 |
| `travel_hawkes` | +0.141 | +0.111 | +0.178 | +0.093 | +0.215 | 0 | 0 |
| `smoother_1d` | -0.012 | -0.133 | +0.045 | -0.152 | -0.129 | 0 | 0 |
| `smoother_3d` | +0.044 | +0.005 | +0.112 | +0.009 | +0.041 | 0 | 0 |
| `smoother_7d` | +0.059 | +0.026 | +0.116 | +0.027 | +0.058 | 0 | 0 |
| `tracing_ignored` | +0.085 | +0.094 | +0.162 | not run | not run | 0 | 0 |

Not run before this build: the verifier-image replay of these controls, the exploit and isolation probes for version 2, the regeneration check in the image, `conditional_spline_*`, `eta_ignored`, `smoother_2d`, `smoother_15d`/`30d`/`60d` on all files.

Not run: trials (author's decision: no blind or model trials; difficulty against the roster models is unproven).
Not run (time, `docs/EVIDENCE_BUDGET.md`): local Harbor runs, profile scans.
