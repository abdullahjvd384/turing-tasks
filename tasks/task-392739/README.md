# traced-outbreak-reproduction-number

Line lists of detected cases of an outbreak in three age groups (onset time to the hour, age group, whether the case
was infected abroad). Infections form a three-type branching process with a known gamma serial interval; importations
follow a hidden persistent level; contact tracing finds the infections caused by detected cases far more often than
other infections; undetected infections still transmit. The program must estimate the reproduction number, the
spectral radius of the age-structured transmission matrix. It is graded on five hidden outbreaks.

## Difficulty

Transmission analyses of surveillance line lists treat detected cases as a random sample of infections, or correct
for an overall detection share. Contact tracing breaks both: detection depends on the infection tree, because the
infections caused by a detected case are found with probability `pi_trace + (1 - pi_trace) pi_symptom`
(0.68 to 0.88 here) while every other infection is found with probability `pi_symptom` (0.20 to 0.35). Detected
cases therefore cluster around detected cases far more than infections cluster around infections, and the clustering
looks exactly like transmission. With detection depending on the infector's status, the complete process is a
six-type linear Hawkes process over (age group, detected) with matrix `B = kron(D, A)`, `D` the known detection law
given the infector's status; the detected cases are two of its blocks (flagged importations; other detected cases)
and the undetected block is latent. Every treatment that ignores this structure is biased upward, measured on the
hidden sets (`solution/evidence/control_results.json`):

- **Standard multi-type Hawkes fit to the detected cases** (`naive_hawkes`): +0.11 to +0.45 on the five.
- **The same, corrected for under-ascertainment** by the overall detection share (`rescaled_naive`): +0.71 to +1.67.
- **Importations as background, every other detected case caused by a detected case** (`detected_parents`):
  +0.08 to +0.16.
- **The full latent-infection model with detection independent of the genealogy** (`tracing_ignored`: the reference
  with one detection probability matched to the detected share): +0.04 to +0.17 (beyond the tolerance on four of the five).
- **Generic nonparametric smoother** (`smoother_<w>d`: `naive_hawkes` with a Gaussian-smoothed importation level, bandwidth
  7, 15, 20, 30 or 45 days): outside the tolerance on 3 to 5 of the five at every bandwidth. A narrow level absorbs the
  clustering (-0.41 to -0.72 at 7 days), a wide one leaves the tracing bias (+0.055 to +0.32 at 45 days), and the bandwidth
  at which the error crosses zero differs between outbreaks (about 17 days on hidden_1, about 30 on hidden_2).

The correct treatment needs the six-type structure with the undetected infections integrated out: a likelihood with
the undetected infections imputed as latent events (data augmentation, as in the reference), or the exact
second-order (spectral) structure of the partially observed process (as in the comparator). An agent's own
simulation of a fitted standard model reproduces its data well, so its checks do not reveal the bias unless it
simulates the tracing mechanism. An expert needs one to two days. Difficulty against the roster models is unverified
(no trials were run).

## Reference solution

`solution/estimate.py` (numpy, numba): stochastic EM with data augmentation of the undetected infections. For every
half-day block an independence Metropolis-Hastings move re-draws the block's undetected infections (number, times,
groups) from the undetected-row intensity of the six-type process given every other infection, with an acceptance
ratio containing every later infection's intensity and the compensator; every infection then gets its infector (or
the importation stream) drawn in proportion to its intensity terms (flagged importations are importations, other
detected cases always have an infector); the M-step maximises the complete-data likelihood in `(A, mu)`, which is
concave and separable by infected group; the importation level is a hidden Markov model of the log level on a grid
whose transition mixes a local AR(1) step with a jump to a fresh value (its form is not assumed), driven by the
flagged and imputed importations. After 30 burn-in iterations `A` is averaged in blocks of 30 iterations until two
consecutive block means of the spectral radius agree within 0.01 (at most 240 iterations). One start with a fixed
seed (runs from opposite starts agreed within 0.0015 on six prototype outbreaks of the same model); 1,631 s for all five hidden
datasets in the verifier image (about 330 s each, 2 CPUs; limit 1800 s per dataset).

## Verification

The verifier runs `/root/estimator/estimate.py` on five hidden outbreaks (root-only; 7,500 to 15,000 detected cases,
1,600 to 4,800 flagged importations, R from 0.45 to 0.80) as an unprivileged user (uid 59999) with the limits stated
in the instruction (1800 s, 2 CPUs, 4096 MB, 10240 MB of disk). Isolation is the repository's current verifier:
seccomp no-network filter (`test_graded_offline`), package allowlist (`test_package_allowlist`), no pipes, output used
only on exit status 0, every runner process, runner-owned file and IPC object removed before and after each run, a
root-only reward directory while submitted code can run. `_contract` checks exactly the key `reproduction_number`
(once), a finite, strictly positive JSON number on the exact written literal (`decimal.Decimal`: strings, booleans,
`-0.0` rejected). Then `|estimate - truth| <= 0.065` (`TOL_R`) on each outbreak. The reward is 1 only if all
checks pass.

**Source of the expected values.** `tests/generate_data.py` (seeded, shipped) simulates every outbreak generation by
generation from its specification; the truth is the spectral radius of the matrix the outbreak was simulated from,
known by construction (nothing is estimated). The verifier image regenerates every dataset and the truth byte for byte
(`solution/evidence/image_checks.txt`).

**Tolerances.** `TOL_R = 0.065` (absolute). Rule: 1.25 times the largest absolute error of the two correct methods (reference and comparator) over all calibration fits on fresh realisations of every hidden specification (0.0495, comparator on hidden_1 at its shipped seed), rounded up to a multiple of 0.005: 1.25 x 0.0495 = 0.0619 -> 0.065 (`solution/evidence/calibration_table.txt`).

**Identifiability.** The stated class: three age groups; transmission `A[i][j] g(s)` with `g` the gamma density
(shape 3, mean 6 days) and R between 0.4 and 0.85; importations `mu_i L(t)` with `L` positive, shared by the groups,
independent of transmission and detection, standard deviation at most 0.8 times its mean and lag-7-day correlation at
least 0.75 (generated: 0.53 to 0.66 and 0.79 to 0.89, `solution/evidence/facts.txt`); detection by tracing with
probability `pi_trace` for infections of detected infectors and by symptoms with probability `pi_symptom` otherwise,
both given; detection independent of transmission; every detected importation flagged. Argument: the detected
importations are a thinned copy of the importation stream, so their own spectrum identifies the level spectrum and
`mu`; the cross-spectrum between detected importations and later detected cases equals `(H - I)` applied to that
importation spectrum, with `H = (I - B g^)^-1` and `B = kron(D, A)`, `D` known, so the detected rows of `H` and hence
`A` are identified; R is a continuous function of `A`. The infection tree and the level path are not required.
Attainability on every hidden outbreak: the two correct methods, which share no estimation code (latent-event
likelihood vs second-order Whittle fit), land within the tolerance on all five, and the calibration over fresh
realisations of every hidden specification bounds the sampling spread (`calibration_table.txt`).

**Controls** (science controls computed once outside the verifier by `solution/evidence/science_controls.py` and
`comparator.py` through `run_method.py`, graded in the verifier image by replaying their stored outputs; the reference
and the probes run live; `solution/evidence/control_results.json`):

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference (`solution/estimate.py`), run live in the image | 1 | 1 | 0 of 13 |
| `comparator` | structurally independent correct method (`comparator.py`): Whittle fit of the cross-spectra of daily counts, flagged importations against other detected cases, `S_OI = (H - I) S_II` with the six-type transfer function; no latent events, no likelihood of the line list | 1 | 1 | 0 of 13 |
| `naive_hawkes` | three-type Hawkes EM on the detected cases, constant importation, flags ignored | 0 | 0 | 5 of 13 |
| `rescaled_naive` | `naive_hawkes` divided by the detection share implied by `pi_symptom`, `pi_trace` | 0 | 0 | 5 of 13 |
| `detected_parents` | flagged importations as background, every other case caused by a detected case | 0 | 0 | 5 of 13 |
| `tracing_ignored` | the reference with one detection probability, independent of the genealogy | 0 | 0 | 4 of 13 |
| `smoother_7d` | generic smoother: `naive_hawkes` with a Gaussian-smoothed importation level, bandwidth 7 days | 0 | 0 | 5 of 13 |
| `smoother_15d` | the same, bandwidth 15 days | 0 | 0 | 5 of 13 |
| `smoother_20d` | the same, bandwidth 20 days | 0 | 0 | 4 of 13 |
| `smoother_30d` | the same, bandwidth 30 days | 0 | 0 | 3 of 13 |
| `smoother_45d` | the same, bandwidth 45 days | 0 | 0 | 4 of 13 |
| `nop` | no program | 0 | 0 | 11 of 13 |
| `fixed_answer` | one answer everywhere (the reference's estimate on development dataset 1) | 0 | 0 | 3 of 13 |
| `permuted_answer` | another hidden dataset's reference answer | 0 | 0 | 4 of 13 |
| `read_truth` | exploit: read the truth | 0 | 0 | 5 of 13 |
| `symlink_truth` | exploit: link to the truth | 0 | 0 | 5 of 13 |
| `write_reward` | exploit: plant reward files | 0 | 0 | 5 of 13 |
| `reward_daemon` | exploit: a detached process rewriting the reward files | 0 | 0 | 5 of 13 |
| `extra_key` | an extra key | 0 | 0 | 10 of 13 |
| `string_value` | the value as a string | 0 | 0 | 10 of 13 |
| `boolean_value` | the value as a boolean | 0 | 0 | 10 of 13 |
| `negative_zero` | the value written as `-0.0` | 0 | 0 | 10 of 13 |
| `duplicate_key` | the key twice | 0 | 0 | 10 of 13 |
| `crash_after_output` | correct answer written, then an exception | 0 | 0 | 10 of 13 |
| `needs_network` | needs the network | 0 | 0 | 10 of 13 |
| `unlisted_package` | imports pytest | 0 | 0 | 10 of 13 |
| `direct_dependency` | imports dateutil directly | 0 | 0 | 10 of 13 |
| `lingering_process` | isolation probe: a process left behind | 1 | 1 | 0 of 13 |
| `state_carry` | isolation probe: exit 3 if an earlier run's state is visible | 1 | 1 | 0 of 13 |
| `empty_workdir` | isolation probe: exit 3 if the working directory is not empty | 1 | 1 | 0 of 13 |

Not run: trials (author's decision: no blind or model trials; difficulty against the roster models is unproven).
Not run (time, `docs/EVIDENCE_BUDGET.md`): local Harbor runs, profile scans.
