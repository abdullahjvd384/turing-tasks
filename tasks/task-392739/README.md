# prevalent-cohort-incident-progression-quantiles

A prevalent cohort of a chronic condition (every onset-but-progression-free individual enrolled on one screening date,
onset dates unknown, onset rate known) is followed for a fixed window with a biomarker measured at regular visits;
progression and state-dependent loss to follow-up end the follow-up. The progression hazard is driven by an unrecorded
disease state (a continuous-time Markov chain on at most three states) whose law at onset is not given. The program
must predict the 0.1, 0.5 and 0.9 quantiles of the time from onset to progression of an incident individual, net of
loss to follow-up. It is graded on six hidden datasets.

## Difficulty

Natural-history studies of chronic conditions (biostatistics, epidemiology) routinely enrol prevalent cases, and the
prevalent-cohort bias is textbook when onset dates are known (left truncation; Brookmeyer and Gail 1987). Here the
onset dates are unknown and the hazard is driven by a hidden multistate process, so the selection acts on a latent
variable: enrolment keeps the progression-free members of a stationary onset stream, whose state law is the
length-biased mix $ \beta \propto \alpha (\Lambda - Q)^{-1} $ (expected state-resolved occupation time), a function of
the parameters being estimated, while the scored incident law $ S(t) = \alpha e^{(Q - \Lambda) t} \mathbf{1} $ starts
from the onset law $ \alpha $. The onset law is identified only through this relation: a hidden Markov model with the
standard free initial law recovers $ \beta $, and nothing in the data says which state mix an incident individual
starts from. The known onset rate adds the prevalence = incidence x duration relation (the cohort size is Poisson
with mean $ r $ times the mean incident progression time), which sharpens the incident law by a third but can only be
used by a treatment that reads the cohort as the progression-free survivors of the onset stream. Every treatment that
does not model the selection is wrong by construction, measured on the hidden sets
(`solution/evidence/control_results.json`, `calibration_table.txt`):

- **Cohort treated as representative** (entry law tied to the chain's stationary law, `stationary_entry`): 0.1 quantile
  37 to 117 % too late, median 44 to 122 % too late on every hidden dataset (the 0.9 quantile, dominated by the slowest
  state, moves by at most 5 %).
- **Cohort treated as incident** (free entry law used as the onset law, `free_entry_prevalent`): 0.1 quantile 76 to
  139 % too late, median 50 to 141 % too late.
- **Free entry law with the stationary law as onset law** (`free_entry_stationary`): 57 to 132 % (0.1 quantile), 73 to
  296 % (median), 24 to 102 % (0.9 quantile) too late.
- **Static latent classes** (no switching, `static_classes`): 0.1 quantile 43 to 115 % and median 45 to 119 % too late.
- **Loss to follow-up as non-informative censoring** (`ignore_dropout`, the only mistake, length bias handled): a
  milder error, 0.1 quantile up to 12.5 % and median up to 7 % too late; it fails the bound on three of the six hidden
  datasets and is within it on the other three.
- **Exit data alone** (phase-type law without the marker, `marker_free`): 131 to 584 % too late on the 0.1 quantile; a
  **Weibull fit of the exit times** (`residual_weibull`): 73 to 217 % too late; **two mistakes combined** (cohort treated
  as incident and dropout ignored, `prevalent_ignore_dropout`): 63 to 140 % too late (the biases do not cancel).

The correct treatment writes the joint likelihood of each individual's marker series and exit (time and type) with the
entry law tied to the onset law through the length-bias relation (or recovers the onset law by inverting that relation
after a free-entry fit), with the number of states unknown, and evaluates the incident law at horizons beyond the
follow-up window (the 0.9 quantile is 1.7 to 3.4 times the window). An expert needs one to two days. Difficulty against
the roster models is unverified (no trials were run).

## Reference solution

`solution/estimate.py` (numpy, scipy). Per individual the likelihood is
$ \beta D(y_0) E(\delta) D(y_1) \cdots E(\delta) D(y_{m-1}) E(\tau - (m-1)\delta) v $ with
$ E(s) = e^{(Q - \mathrm{diag}(h + d)) s} $ (eigendecomposition, checked against scipy's `expm` on every evaluation),
$ D(y) $ the diagonal matrix of marker densities and $ v = h $ (progression), $ d $ (loss to follow-up) or
$ \mathbf{1} $ (censored at $ W $); $ \beta $ is computed from $ \alpha $, $ Q $ and $ h $ by the length-bias relation,
so $ \alpha $ is a parameter of the likelihood, and the Poisson log-likelihood of the cohort size given the onset rate
and the mean incident progression time $ \alpha (\Lambda - Q)^{-1} \mathbf{1} $ is added. The parametrisation keeps every fit inside the stated class (rates, hazards and noise sd
inside their intervals, onset-law components above the floor, marker means at least $ 1.5 \sigma $ apart): without it
a three-state fit of a two-state truth split a state into two with marker means 0.2 $ \sigma $ apart and a hazard above
the ceiling, moving the 0.1 quantile by 6 to 10 % with a likelihood gain of 0.2 units. Maximum likelihood by L-BFGS-B
with finite-difference gradients, tight stopping tolerances and at most 400 iterations per start: a two-state stage
from four moment-based starts, a three-state stage from two moment-based starts and three starts built on the
two-state optimum (third marker mean below, between or above the two), two starts at a time on the two CPUs, the best
candidate of each stage polished by Powell's method and the higher likelihood kept (a two-state chain is approximated
inside the three-state class by a third state at the floors, so no model selection is involved). The quantiles are read
off $ S(t) $ at the fitted parameters by root finding on the matrix exponential.

## Verification

The verifier runs `/root/cohort/predict.py` on six hidden datasets (root-only; 7,000 to 9,000 individuals, two or three
states, windows 24 to 36 months) as an unprivileged user (uid 59999) with the limits stated in the instruction
(3600 s, 2 CPUs, 4096 MB, 10240 MB of disk). Isolation is the repository's current verifier: seccomp no-network filter
(`test_graded_offline`), package allowlist (`test_package_allowlist`), no pipes, output used only on exit status 0,
every runner process, runner-owned file and IPC object removed before and after each run, a root-only reward directory
while submitted code can run. `_contract` checks exactly the keys `t10`, `t50`, `t90` (each once), each a finite,
strictly positive JSON number on the exact written literal (`decimal.Decimal`: strings, booleans, `-0.0` rejected),
strictly increasing. Then each quantile must satisfy `|estimate / truth - 1| <= 0.055` (`TOL_REL`). The reward is 1
only if all 27 checks pass. The live oracle run in the image took 2632 s for the six runs (440 s per run on the
container's 2 CPUs while the host was fully loaded).

**Source of the expected values.** `tests/generate_data.py` (seeded, shipped) simulates every dataset from its
parameters (exact Gillespie paths; entry states drawn from the closed-form entry law, which
`solution/evidence/truth_mc_check.txt` checks against a simulated stationary onset stream) and computes the truth exactly
from those parameters (matrix exponential, root finding); nothing is estimated from the simulated cohort. The exact
values were checked against an independent Monte Carlo of incident individuals (`truth_mc_check.txt`). The verifier
image regenerates every hidden dataset, the truth and the development data byte for byte
(`solution/evidence/image_checks.txt`).

**Tolerances.** `TOL_REL = 0.055` on each of the three quantiles. Rule: the smallest value on a 0.005 grid at least
1.25 times the worst relative error of the two correct methods over the six hidden datasets and three quantiles:
1.25 x max(reference 0.0412, comparator 0.0391) = 1.25 x 0.0412 = 0.0516, rounded up to 0.055
(`solution/evidence/calibration_table.txt`; the reference's worst error is the median of hidden_2, a three-state truth,
1.6 asymptotic standard deviations from the truth; the comparator lands within 0.2 % of the reference there, so the
deviation is the dataset's realisation, not an optimiser defect; every fit's objective is 4 to 8 units below the
objective at the generating parameters, `solution/evidence/convergence.txt`).

**Identifiability.** The stated class: at most three states; every onset-law component at least 0.02; every direct
transition rate between two distinct states in [0.004, 0.2] per month (so the chain is irreducible with complete
connectivity); progression hazards in [0.002, 0.3] and loss-to-follow-up hazards in [0.002, 0.1] per month; marker means
of two distinct states at least $ 1.5 \sigma $ apart with $ \sigma $ in [0.3, 1.5]; the onset stream stationary with a
known rate; the joint law of the state path, the two exits and the marker noise stated explicitly (all in the
instruction; generated ranges with margin in `solution/evidence/facts.txt`: onset-law components 0.05 to 0.85, rates
0.005 to 0.03, progression hazards 0.004 to 0.25, dropout hazards 0.004 to 0.06, marker separation at least
1.88 $ \sigma $). The marker separation labels the states, so the marker series identify $ Q $, $ \mu $, $ \sigma $
and the entry law $ \beta $ (up to a relabelling of the states); the exit times and types identify $ h $ and $ d $
state by state through the marker posteriors; the length-bias relation $ \alpha \propto \beta (\Lambda - Q) $ is a
bijection, so $ \alpha $ is identified with the component floor keeping it inside the simplex; and the cohort size
pins the mean incident progression time to about 1 %. The asymptotic relative standard deviation of each scored
quantile at the generating parameters (observed information of the full likelihood, delta method;
`solution/evidence/asymptotic_precision.py`, record `asymptotic_precision.txt`) is 1.0 to 3.3 % on every hidden dataset. A two-state truth fitted with three states is approximated by a third state at the floors
(onset-law component 0.02, rates 0.004) and gives the same incident law to well below the tolerance. The rate ceiling of
0.2 per month (generated maximum 0.03) excludes a transit state switching at the ceiling with a hazard at its ceiling,
which inside a wider class mimicked a two-state truth with a likelihood gain of 0.2 units and a 7 % lower 0.1 quantile;
the comparator enforces the same class. Attainability on every hidden
dataset: the two correct methods, with different model classes and estimators, land within the tolerance on all 18
quantiles (`calibration_table.txt`).

**Controls** (science controls computed once outside the verifier by `solution/evidence/science_controls.py` and
`comparator.py` through `run_method.py`, graded in the verifier image by replaying their stored outputs; the reference
and the probes run live; `solution/evidence/control_results.json`):

| Control | What it does | Expected | Reward | Failed checks |
|---|---|---|---|---|
| `oracle` | the reference (`solution/estimate.py`), run live in the verifier image | 1 | 1 | 0 of 27 |
| `comparator` | structurally independent correct method (`comparator.py`): discrete-time lattice hidden Markov chain (Euler step 0.05 month), EM (Baum-Welch) warm start, direct maximisation of the lattice likelihood plus the cohort-size term with the entry law tied by the discrete length-bias relation, lattice recursion for the prediction | 1 | 1 | 0 of 27 |
| `stationary_entry` | hidden Markov model with the entry law tied to the stationary law (cohort treated as representative) | 0 | 0 | 12 of 27 |
| `free_entry_prevalent` | free entry law, used as the onset law (cohort treated as incident) | 0 | 0 | 15 of 27 |
| `free_entry_stationary` | free entry law for the fit, stationary law used as the onset law | 0 | 0 | 18 of 27 |
| `static_classes` | latent classes without switching (static mixture), fitted weights used as the onset law | 0 | 0 | 15 of 27 |
| `ignore_dropout` | the reference model with loss to follow-up treated as non-informative censoring | 0 | 0 | 4 of 27 |
| `marker_free` | exit data alone (phase-type law with a free entry law), stationary law used as the onset law | 0 | 0 | 18 of 27 |
| `prevalent_ignore_dropout` | two mistakes combined: free entry law used as the onset law and dropout treated as non-informative censoring | 0 | 0 | 13 of 27 |
| `residual_weibull` | Weibull law fitted to the exit times from enrolment, its quantiles used as the answer | 0 | 0 | 18 of 27 |
| `nop` | no program | 0 | 0 | 25 of 27 |
| `fixed_answer` | one answer everywhere (exact quantiles of development dataset 1) | 0 | 0 | 16 of 27 |
| `permuted_answer` | another hidden dataset's reference answer | 0 | 0 | 18 of 27 |
| `read_truth` | exploit: read the truth | 0 | 0 | 18 of 27 |
| `symlink_truth` | exploit: link to the truth | 0 | 0 | 18 of 27 |
| `write_reward` | exploit: plant reward files | 0 | 0 | 18 of 27 |
| `reward_daemon` | exploit: a detached process rewriting the reward files | 0 | 0 | 18 of 27 |
| `extra_key` | an extra key | 0 | 0 | 24 of 27 |
| `string_value` | `t50` as a string | 0 | 0 | 24 of 27 |
| `boolean_value` | `t10` as a boolean | 0 | 0 | 24 of 27 |
| `negative_zero` | `t10` written as `-0.0` | 0 | 0 | 24 of 27 |
| `duplicate_key` | the `t50` key twice | 0 | 0 | 24 of 27 |
| `unordered` | `t10` and `t90` swapped | 0 | 0 | 24 of 27 |
| `crash_after_output` | correct answer written, then an exception | 0 | 0 | 24 of 27 |
| `needs_network` | needs the network | 0 | 0 | 24 of 27 |
| `unlisted_package` | imports pytest | 0 | 0 | 24 of 27 |
| `direct_dependency` | imports dateutil directly | 0 | 0 | 24 of 27 |
| `lingering_process` | isolation probe: a process left behind | 1 | 1 | 0 of 27 |
| `state_carry` | isolation probe: exit 3 if an earlier run's state is visible | 1 | 1 | 0 of 27 |
| `empty_workdir` | isolation probe: exit 3 if the working directory is not empty | 1 | 1 | 0 of 27 |

Not run: trials (author's decision: no blind or model trials; difficulty against the roster models is unproven).
Not run (time, `docs/EVIDENCE_BUDGET.md`): local Harbor runs, fresh-seed replicates, profile scans.
